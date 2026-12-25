import asyncio
import time

import numpy as np
import pytest

from app.config import Config, Preferences, ROOT
from app.core.engine import Engine
from app.voice.recognition import BLOCK, RATE, Recognition, meter
from app.voice.speech import Speech, spoken


def test_output_text():
    result=spoken("**Hello** ₹100 10kg https://example.org")
    assert "hundred rupees" in result and "kilograms" in result and "https" not in result


def test_echo():
    r=Recognition(Config())
    frame=np.random.default_rng(1).uniform(-.5,.5,512).astype("float32")
    r.playback(frame,16000)
    assert r.echo(frame)
    assert not r.echo(np.roll(frame,200))
    assert meter(frame,16000)["energy"] > 0.5
    assert meter(np.zeros(512),16000)["energy"]==0


@pytest.mark.skipif(not (ROOT/"models/whisper-base/model.bin").exists(), reason="Install local model files")
async def test_local_voice(tmp_path):
    cfg=Config(_env_file=None,data_dir=tmp_path,gemini_api_key="",groq_api_key="",microphone_enabled=False)
    e=Engine(cfg,sound=False)
    await e.start()
    await asyncio.sleep(0.01)
    e.prefs.mic=True
    rec=e.recognition
    speech=Speech(rec)
    try:
        await asyncio.to_thread(speech.load)
        await asyncio.to_thread(rec.load)
        for lang,sentence in [("hi","नमस्कार, मैं आपकी क्या सहायता कर सकता हूँ?"),("mr","तुम्ही कसे आहात?")]:
            x,sr=await asyncio.to_thread(speech.render,sentence,lang,Preferences())
            assert np.max(np.abs(x))>0.01 and sr>8000
        start=time.perf_counter()
        pcm,sr=await asyncio.to_thread(speech.render,"Hello Universe. What time is it?", "en", Preferences())
        print("TTS seconds", time.perf_counter()-start)
        x=np.interp(np.arange(0,len(pcm),sr/RATE),np.arange(len(pcm)),pcm).astype("float32")
        data=np.pad(x,(BLOCK*14, BLOCK*38-len(x)%BLOCK))
        async def frames(_):
            for frame in data.reshape(-1,BLOCK):
                yield frame
        rec.frames=frames
        queue=asyncio.Queue(200)
        e.clients.add(queue)
        start=time.perf_counter()
        await rec.run(e)
        if e.current:
            await e.current
        events=[queue.get_nowait()["type"] for _ in range(queue.qsize())]
        print("command",e.transcript,"answer",e.answer,"pipeline seconds",time.perf_counter()-start)
        assert "wake.detected" in events and "time" in e.transcript.lower()
        assert "IST" in e.answer
    finally:
        await e.close()


async def test_real_pcm_interruption(tmp_path,monkeypatch):
    import sounddevice as sd
    cfg=Config(_env_file=None,data_dir=tmp_path,gemini_api_key="",groq_api_key="",microphone_enabled=False)
    e=Engine(cfg,sound=False)
    output=[]
    class Sink:
        def __init__(self,**kwargs):
            pass
        def start(self):
            output.append("start")
        def abort(self):
            output.append("abort")
        def close(self):
            output.append("close")
        def write(self,x):
            output.append(float(np.max(x)))
            time.sleep(.01)
        def stop(self):
            output.append("complete")
    monkeypatch.setattr(sd,"OutputStream",Sink)
    await e.start()
    await asyncio.sleep(.01)
    try:
        e.sound=True
        e.speech.render=lambda *_:(np.sin(np.arange(16000)*.12).astype("float32"),16000)
        queue=asyncio.Queue(64)
        e.clients.add(queue)
        e.submit("Who are you?")
        async with asyncio.timeout(3):
            while True:
                msg=await queue.get()
                if msg["type"]=="audio.level":
                    assert msg["payload"]["source"]=="speaking"
                    assert max(msg["payload"]["bands"])>.5
                    break
        await asyncio.sleep(.02)
        old=e.current
        e.submit("Stop speaking")
        await asyncio.gather(old,return_exceptions=True)
        assert "complete" not in output and output[-2:]==["abort","close"]
        assert len(output)<20
    finally:
        await e.close()


async def test_notice_does_not_authorize_cloud_input(tmp_path):
    cfg=Config(_env_file=None,data_dir=tmp_path,gemini_api_key="",groq_api_key="",microphone_enabled=False)
    e=Engine(cfg,sound=False)
    await e.start()
    await asyncio.sleep(0.01)
    e.prefs.mic=True
    rec=e.recognition
    rec.load=lambda:None
    rec.vad=lambda block: float(block.max()>.01)
    rec.decode=lambda *_: ("Describe the room", "en", .9)
    async def frames(_):
        yield np.zeros(BLOCK,np.float32)
        e.set_state("speaking")
        for i in range(40):
            yield np.full(BLOCK, .2 if i<10 else 0, np.float32)
    rec.frames=frames
    try:
        await rec.run(e)
        assert not e.awake() and not e.transcript and not e.busy
        assert e.state=="speaking"
    finally:
        await e.close()


def test_interruption_commands_require_explicit_words():
    from app.voice.recognition import INTERRUPT
    for phrase in ['Stop.', 'Hold on, tell me more', 'थांब, मला मराठीत सांग', 'रुको']:
        assert INTERRUPT.match(phrase)
    for phrase in ['people talking nearby', 'fan noise', 'unstoppable', 'please keep going']:
        assert not INTERRUPT.match(phrase)

@pytest.mark.parametrize('phrase,should_cancel', [('background conversation',False), ('Stop',True), ('थांब, मला मराठीत सांग',True)])
async def test_speaking_requires_recognized_interruption(tmp_path, phrase, should_cancel):
    cfg=Config(_env_file=None,data_dir=tmp_path,gemini_api_key='',groq_api_key='',microphone_enabled=False)
    e=Engine(cfg,sound=False)
    await e.start()
    await asyncio.sleep(.01)
    e.prefs.mic=True
    e.extend()
    rec=e.recognition
    rec.load=lambda:None
    rec.vad=lambda block: float(block.max()>.01)
    rec.decode=lambda *_:(phrase, 'mr' if phrase.startswith('थांब') else 'en', .9)
    async def frames(_):
        yield np.zeros(BLOCK,np.float32)
        e.set_state('speaking')
        tone=(0.2*np.sin(2*np.pi*300*np.arange(BLOCK)/RATE)).astype(np.float32)
        for i in range(55):
            yield tone if i<20 else np.zeros(BLOCK,np.float32)
    rec.frames=frames
    try:
        e.current=e.spawn(asyncio.sleep(30))
        original=e.current
        await rec.run(e)
        await asyncio.sleep(0)
        assert original.cancelled() is should_cancel
    finally:
        await e.close()
