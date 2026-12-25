import asyncio
from datetime import datetime
import json
import time
from zoneinfo import ZoneInfo

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.main import create_app
from app.config import Config, Preferences
from app.providers.manager import Providers, Unavailable, Refused
from app.core.engine import Engine
from app.core.identity import identity, language
from app.core.database import Database
from app.hardware.devices import SensorBridge
from app.tools.commands import calculate, command, sensitive, alarm_time
from app.tools.research import resolve, extract, needs_research
from app.voice.recognition import wake_command


@pytest.fixture
def cfg(tmp_path):
    return Config(_env_file=None,data_dir=tmp_path,gemini_api_key="",groq_api_key="",
                  microphone_enabled=False, mqtt_host="",serial_port="")


@pytest.fixture
async def engine(cfg):
    e = Engine(cfg,sound=False)
    await e.start()
    await asyncio.sleep(0)
    try:
        yield e
    finally:
        await e.close()


def sse(*chunks):
    return httpx.Response(200, text="".join("data: "+json.dumps({"choices":[{"delta":chunk}]})+"\n\n"
        for chunk in chunks)+"data: [DONE]\n\n")


def configured(cfg,handler):
    cfg.gemini_api_key = cfg.groq_api_key = type(cfg.gemini_api_key)("mock")
    return Providers(cfg,httpx.MockTransport(handler))


async def collect(provider, **kwargs):
    return "".join([chunk async for chunk in provider.stream([{"role":"user","content":"Hey"}],**kwargs)])


@pytest.mark.parametrize("failure",[429,503,"timeout","network","missing"])
async def test_provider_recovery(cfg,failure):
    hosts = []
    def handler(req):
        hosts.append(req.url.host)
        if req.url.host.startswith("generative"):
            if failure=="timeout":
                raise httpx.ReadTimeout("timeout")
            if failure=="network":
                raise httpx.ConnectError("offline")
            return httpx.Response(failure)
        return sse({"content":"Hel"},{"content":"lo"})
    p = configured(cfg,handler)
    if failure=="missing":
        cfg.gemini_api_key=type(cfg.gemini_api_key)("")
    assert await collect(p)=="Hello"
    assert hosts.count("api.groq.com")==1 and len(hosts)<=4
    assert p.status()["groq"]=="online"


async def test_no_fallback_on_safety(cfg):
    def handler(req):
        assert "groq" not in req.url.host
        return httpx.Response(403,json={"error":"safety"})
    with pytest.raises(Refused):
        await collect(configured(cfg,handler))


async def test_partial_response_not_repeated(cfg):
    def handler(req):
        assert "groq" not in req.url.host
        return httpx.Response(200,text='data: {"choices":[{"delta":{"content":"half"}}]}\n')
    with pytest.raises(Unavailable):
        await collect(configured(cfg,handler))


async def test_function_call(cfg):
    def handler(req):
        assert json.loads(req.content)["tools"][0]["function"]["name"]=="calculate"
        return sse({"tool_calls":[{"index":0,"function":{"name":"calculate","arguments":'{"expression":"2+4"}'}}]})
    assert await collect(configured(cfg,handler),calculator=calculate)=="6"


async def test_no_key(engine):
    with pytest.raises(Unavailable):
        await collect(engine.providers)
    engine.submit("Tell me a story.")
    await engine.current
    assert "unavailable" in engine.answer
    assert "UniVerse" in identity("Who are you?",engine.cfg,"en")


def test_wake_and_identity(cfg):
    assert wake_command("Hello UniVerse.")==""
    assert wake_command("Hello, Universe, who are you?")=="who are you?"
    assert wake_command("Tell me about the universe") is None
    assert wake_command("Hello university") is None
    assert "Aryan" not in identity("Who am I?",cfg,"en")
    assert "Aryan" in identity("Who am I?",cfg,"en",True)
    assert "Mera naam" in identity("Tumhara naam kya hai?",cfg,"hinglish")
    assert "आर्यन" in identity("तुला कोणी तयार केले?",cfg,"mr")
    assert language("Explain AI in Hindi.")=="hi"
    assert language("Now explain it in Marathi.")=="mr"


@pytest.mark.parametrize("expr",["__import__('os')","2**1000","a.b","[1]","True","1/0","9"*200])
def test_invalid_tool_inputs(expr):
    with pytest.raises((ValueError,ArithmeticError)):
        calculate(expr)
    assert sensitive("My password is abc")
    with pytest.raises(ValueError):
        Preferences(volume=99)


async def test_memory_and_timer(engine,cfg):
    e=engine
    assert "Unlock" in await command(e,"Remember that my project is called SkillSetu.",False)
    await command(e,"Remember that my project is called SkillSetu.",True)
    assert "SkillSetu" in await command(e,"What is my project name?",True)
    await command(e,"Set a timer for two minutes.",False)
    await command(e,"Remind me to submit my assignment at 5 PM.",True)
    await command(e,"Wake me up tomorrow at 7 AM.",False)
    await command(e,"Create a note called test part", True)
    assert "test part" in await command(e,"Read my notes",True)
    assert "1000" in await command(e,"Convert 1 km to m",False)
    assert "12" == await command(e,"calculate 3 times 4",False)
    db2=Database(cfg)
    await db2.start()
    try:
        tasks=await db2.tasks()
        assert len(tasks)==3
        assert any(abs(t["due"]-time.time()-120)<2 for t in tasks)
        assert await db2.rows("SELECT * FROM memories")
    finally:
        await db2.close()
    await e.db.schedule("reminders", time.time()-90, "private")
    await asyncio.sleep(1.2)
    assert e.notices and "private" not in e.notices[0]
    assert not await e.db.tasks(True)
    now=datetime.now(ZoneInfo("Asia/Kolkata"))
    assert alarm_time("kal subah 7 baje alarm lagao",now).hour==7


@pytest.mark.parametrize("url",["file:///etc/hosts","http://127.0.0.1","https://[::1]","http://169.254.169.254",
                                "http://10.0.0.1","http://[::ffff:127.0.0.1]","http://user@localhost"])
async def test_public_urls(url):
    with pytest.raises((ValueError,OSError)):
        await resolve(url)
    assert extract("<script>no</script><main>Yes</main>")[0]=="Yes"


async def test_dialogue(engine):
    e=engine
    e.verified_until=time.monotonic()+60
    requests=[]
    def handler(req):
        messages=json.loads(req.content)["messages"]
        requests.append(messages)
        if "Marathi" in messages[0]["content"]:
            return sse({"content":"चाचणी उत्तर"})
        return sse({"content":"परीक्षण उत्तर"})
    e.providers=configured(e.cfg,handler)
    async def fake_search(*args):
        return [dict(title="Testing",date="2026",url="https://example.org/",body="A sample.")]
    e.research.search=fake_search
    for question,expected in [("","Sir"),("Who are you?","UniVerse"),("Who created you?","Aryan Ashok Bhoge"),
                              ("Explain artificial intelligence in Hindi.","परीक्षण"),("Now explain it in Marathi.","चाचणी"),
                              ("Search the internet for today's technology news.","परीक्षण")]:
        e.submit(question)
        await e.current
        assert expected in e.answer
    assert "artificial intelligence" in str(requests[1])
    assert e.sources and "Untrusted source data" in requests[2][-1]["content"]
    e.submit("Stop speaking.")
    assert not e.busy
    e.submit("Go to sleep.")
    assert not e.awake() and not e.verified and not e.history
    assert needs_research("compare products")


async def test_stop_during_stream(engine):
    async def slow(*args,**kwargs):
        yield "Start"
        await asyncio.sleep(20)
        yield "End"
    engine.providers.stream=slow
    engine.submit("Tell me something")
    await asyncio.sleep(.05)
    old=engine.current
    engine.submit("Stop speaking")
    await asyncio.gather(old,return_exceptions=True)
    assert old.cancelled() and engine.answer=="Start"


def test_device_telemetry():
    b=SensorBridge()
    b.accept(b'{"sensor":"INA226","voltage":4.0,"battery":81}')
    assert "battery" not in b.latest["INA226"]["values"]


def test_websocket(cfg):
    app=create_app(cfg,sound=False)
    with TestClient(app) as client:
        assert client.get("/health").status_code==200
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/assistant",headers={"origin":"https://invalid.example"}):
                pass
        headers={"origin":"http://127.0.0.1:5173"}
        for i in range(2):
            with client.websocket_connect("/ws/assistant",headers=headers) as ws:
                def wait(kind):
                    for _ in range(40):
                        event=ws.receive_json()
                        assert "requestId" in event and "conversationId" in event and "timestamp" in event
                        if event["type"]==kind:
                            return event["payload"]
                    raise AssertionError(kind)
                view=wait("assistant.ready")
                assert not view["verified"]
                assert "api_key" not in str(view)
                ws.send_json(dict(type="ping",id="a"))
                wait("pong")
                ws.send_json(dict(type="unlock",id="b",text=app.state.engine.db.code))
                assert wait("assistant.ready")["verified"]
                ws.send_json(dict(type="command",id="c",text="Who are you?"))
                assert "UniVerse" in wait("response.complete")["text"]
                ws.send_json(dict(type="delete",id="d",text="all"))
                wait("assistant.error")


async def test_personal_and_settings_persistence(engine):
    await engine.change({"language":"mr","sensitivity":1.45})
    other=Database(engine.cfg)
    prefs=await other.start()
    try:
        assert prefs.language=="mr" and prefs.sensitivity==1.45
        await command(engine,"Remember that my project name is SkillSetu.",True)
        assert "confirm" in await command(engine,"Delete all saved memories",True)
        assert len(await other.rows("SELECT * FROM memories"))==1
        await engine.db.forget("memories")
        assert not await other.rows("SELECT * FROM memories")
    finally:
        await other.close()


async def test_safety_stop_and_recovery(cfg):
    count=0
    def handler(req):
        nonlocal count
        count+=1
        if count==1:
            return httpx.Response(429)
        if count==2:
            assert "groq" in req.url.host
        if count==3:
            assert "googleapis" in req.url.host
        return sse({"content":"ok"})
    p=configured(cfg,handler)
    assert await collect(p)=="ok"
    p.retry_at["gemini"]=time.monotonic()-1
    assert await collect(p)=="ok"
    assert p.health["gemini"]=="online"


async def test_vision_is_gemini_only(cfg):
    def handler(req):
        assert "googleapis" in req.url.host
        return httpx.Response(429)
    with pytest.raises(Unavailable):
        await collect(configured(cfg,handler),image=True)


async def test_missed_and_duplicate(engine):
    await engine.db.schedule("alarms",time.time()-100,"test")
    old=(await engine.db.tasks(True))[0]
    await engine.db.acknowledge(old)
    assert not (await engine.db.tasks(True))


def test_closed_origin_and_frame():
    from PIL import Image
    from app.main import validate_frame
    import io
    import base64
    f=io.BytesIO()
    Image.new("RGB",(50,50)).save(f,"JPEG")
    assert validate_frame(base64.b64encode(f.getvalue()))
    with pytest.raises(ValueError):
        validate_frame("not a frame")
