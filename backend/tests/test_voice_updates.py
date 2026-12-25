import asyncio
import json
import time

import httpx
import numpy as np
import pytest

from app.agent.conversation import intent
from app.agent.self_improve import CodeManagementAgent
from app.config import Config
from app.core.engine import Engine
from app.providers.manager import Providers
from app.voice.dsp import AcousticEchoCanceller, BLOCK, RATE
from app.voice.recognition import Utterance
from scripts.supervise import recover


@pytest.fixture
async def assistant(tmp_path):
    cfg = Config(_env_file=None, data_dir=tmp_path / "private", gemini_api_key="", groq_api_key="",
                 microphone_enabled=False, serial_port="", mqtt_host="")
    e = Engine(cfg, sound=False)
    await e.start()
    await asyncio.sleep(0.01)
    e.prefs.mic = True
    e.extend()
    e.agent = CodeManagementAgent(tmp_path / "repo", cfg.data_dir)
    voice = e.agent.repo_root / "backend/app/voice"
    voice.mkdir(parents=True)
    (voice / "helper.py").write_text("VALUE = 1\n")
    try:
        yield e
    finally:
        await e.close()


async def test_partial_stop_retains_full_correction(assistant):
    e = assistant
    e.current = e.spawn(asyncio.sleep(30))
    old = e.current
    e._inflight = "Tell me about India"
    e.answer = "India is in South Asia"
    rec = e.recognition
    turn = Utterance(e.conversation, e.request, time.monotonic(), True, True)
    replies = iter(["Wait", "Wait, what time is it?"])
    rec.decode = lambda *_: (next(replies), "en", 0.94)
    await rec._interpret(e, turn, np.zeros(RATE), 15, False)
    await asyncio.sleep(0)
    assert old.cancelled() and e.current is None
    assert e.history[-1]["content"].endswith("[interrupted]")
    await rec._interpret(e, turn, np.zeros(RATE), 30, True)
    assert e.transcript == "what time is it?"
    await e.current
    assert "IST" in e.answer


@pytest.mark.parametrize("query", ["No, Monday.", "नहीं, कल बताओ", "नाही, उद्या सांग"])
async def test_natural_interruption(assistant, query):
    e = assistant
    e.current = e.spawn(asyncio.sleep(30))
    original = e.current
    turn = Utterance(e.conversation, e.request, time.monotonic(), True, True)
    e.recognition.decode = lambda *_: (query, "en", 0.80)
    await e.recognition._interpret(e, turn, np.zeros(RATE), 19, True)
    await asyncio.sleep(0)
    assert original.cancelled() and e.transcript == query


async def test_missing_owner_profile_blocks_interrupt_and_commands(assistant):
    e = assistant
    e.prefs.speaker_mode = "owner"
    e.current = e.spawn(asyncio.sleep(30))
    e.verified_until = time.monotonic() + 120
    turn = Utterance(e.conversation, e.request, time.monotonic(), True, True)
    e.recognition.decode = lambda *_: pytest.fail("unverified speaker reached decoder")
    await e.recognition._interpret(e, turn, np.zeros(RATE), 27, False)
    assert e.busy and not e.transcript and not e.code_jobs.running


async def test_capture_during_slow_decode_and_ack_resume(assistant):
    e = assistant
    rec = e.recognition
    rec.load = lambda: None
    rec.vad = lambda x: float(np.max(np.abs(x)) > 0.02)
    tone = (0.2 * np.sin(2 * np.pi * 300 * np.arange(BLOCK) / RATE)).astype("float32")
    e.current = e.spawn(asyncio.sleep(30))
    e.speech.player.playing = True
    processed = []
    def decode(*_):
        before = len(processed)
        time.sleep(0.10)
        if before < 40:
            assert len(processed) > before
        return "okay", "en", 0.93
    rec.decode = decode
    async def frames(_):
        for i in range(58):
            processed.append(i)
            yield tone if i < 20 else np.zeros(BLOCK, dtype=np.float32)
            await asyncio.sleep(0.001)
    rec.frames = frames
    await rec.run(e)
    assert e.busy and e.speech.player._resume.is_set()
    assert rec.duplex.backchannels_ignored and rec.dropped_frames == 0


def test_double_talk_retains_quieter_near_end():
    rng = np.random.default_rng(87)
    aec = AcousticEchoCanceller()
    reference = rng.normal(0, 0.13, RATE // 5).astype("float32")
    aec.feed_reference(reference, RATE)
    near = rng.normal(0, 0.035, BLOCK).astype("float32")
    mixed = 0.6 * reference[-BLOCK-123:-123] + near
    clean, echo = aec.process(mixed)
    assert not echo and aec.double_talk
    assert np.corrcoef(clean, near)[0, 1] > 0.95


async def test_agent_owner_and_fallback_function(assistant):
    e = assistant
    assert "Unlock" in e.code_jobs.request("propose", "change your sphere colour")
    assert e.snapshot()["agent"] is None
    e.verified_until = time.monotonic() + 60
    calls = []
    def handler(req):
        body = json.loads(req.content)
        calls.append(req.url.host)
        assert "code_request" in [tool["function"]["name"] for tool in body["tools"]]
        if "googleapis" in req.url.host:
            return httpx.Response(429)
        event = {"choices":[{"delta":{"tool_calls":[{"function":{
            "name":"code_request", "arguments":json.dumps({"operation":"inspect"})}}]}}]}
        return httpx.Response(200, text="data: "+json.dumps(event)+"\n\ndata: [DONE]\n\n")
    e.cfg.gemini_api_key = e.cfg.groq_api_key = type(e.cfg.gemini_api_key)("fake")
    e.providers = Providers(e.cfg, httpx.MockTransport(handler))
    e.submit("What modules make up the software you run?")
    await e.current
    assert "background" in e.answer and "backend modules" in e.code_jobs.message
    assert len(calls) == 2 and "groq" in calls[-1]
    with pytest.raises(ValueError):
        e.code_jobs.request("apply", "fake")


async def test_coding_does_not_block_other_turns(assistant, monkeypatch):
    e = assistant
    e.verified_until = time.monotonic() + 60
    release = asyncio.Event()
    async def propose(goal, *args, **kwargs):
        await release.wait()
        return e.agent.create_proposal(goal, "adjust", "test", [
            {"file": "backend/app/voice/helper.py", "content": "VALUE=2\n"}])
    monkeypatch.setattr(e.agent, "propose", propose)
    # No generated executable is run by this fixture. Actual runner tested separately.
    verify = e.agent.stage_and_verify
    monkeypatch.setattr(e.agent, "stage_and_verify", lambda pid: verify(pid, run_tests=False))
    e.submit("Improve your Marathi speech recognition.")
    await e.current
    task = e.code_jobs.task
    assert task and not task.done()
    e.submit("What time is it?")
    await e.current
    assert "IST" in e.answer and not task.done()
    release.set()
    await task
    p = e.agent.status()["proposals"][0]
    assert p["status"] == "pending_approval"
    assert (e.agent.repo_root / p["files"][0]).read_text() == "VALUE = 1\n"


@pytest.mark.parametrize("path", ["backend/app/voice/speaker.py", "backend/app/agent/releases.py",
                                  "backend/app/voice/recognition.py", "backend/scripts/supervise.py",
                                  "src/screens/SettingsScreen.tsx", "src/services/connection.ts",
                                  "backend/app/tools/commands.py", "backend/app/providers/manager.py"])
async def test_no_control_plane_edits(assistant, path):
    a = assistant.agent
    p = a.create_proposal("goal", "summary", "why", [{"file": path, "content": "pass"}])
    assert p["status"] == "blocked_security"
    with pytest.raises(ValueError):
        a.stage_and_verify(p["id"])


async def test_edit_conflicts_tamper_and_automatic_recovery(assistant):
    a = assistant.agent
    f = "backend/app/voice/helper.py"
    path = a.repo_root / f
    original = path.read_bytes()
    pid = a.create_proposal("remove", "test", "why", [{"file": f, "action": "delete"}])["id"]
    a.stage_and_verify(pid, run_tests=False)
    path.write_text("manual edit")
    with pytest.raises(ValueError):
        a.approve_and_apply(pid, True)
    path.write_bytes(original)
    change = a.proposals[pid]["changes"][0]
    change["content"] = "pass"
    with pytest.raises(ValueError):
        a.approve_and_apply(pid, True)
    change["content"] = ""
    result = a.approve_and_apply(pid, True)
    assert not path.exists()
    recover(a, result["backupId"])
    assert path.read_bytes() == original and a.history[-1]["status"] == "auto_reverted"


async def test_symlink_traversal_and_protected_sources(assistant):
    a = assistant.agent
    link = a.repo_root / "backend/app/voice/link.py"
    link.symlink_to(a.data_dir / "owner-code.txt")
    for path in ["../src/utils/foo.ts", "/src/utils/foo.ts", "backend/app/voice/link.py"]:
        with pytest.raises(ValueError):
            a.validate_path(path)
    assert not a.read_context_files(["backend/app/main.py", "backend/data/owner-code.txt"])


def test_direct_routing():
    for phrase in ("UniVerse, change your particle sphere colour.", "Optimize your memory consumption.",
                   "Inspect your architecture and fix the problem.", "Migrate your audio-processing module to Rust."):
        assert intent(phrase) == "propose"
    assert intent("Restore your previous version.") == "restore"
    assert intent("Explain the universe") is None


async def test_five_sample_enrollment_refreshes_ui(assistant, monkeypatch):
    e = assistant
    e.mic_live = True
    e.verified_until = time.monotonic() + 90
    e.prefs.speaker_mode = "owner"
    async def capture(seconds):
        return np.full(3 * RATE, 0.1, np.float32)
    monkeypatch.setattr(e.recognition, "capture_sample", capture)
    monkeypatch.setattr(e.recognition.speaker, "embed", lambda _: np.ones(8, np.float32))
    events = asyncio.Queue(64)
    e.clients.add(events)
    for _ in range(5):
        await e.enroll_owner_step()
    assert e.recognition.speaker.enrolled
    assert any(event["type"] == "assistant.ready" and event["payload"]["speaker"]["enrolled"]
               for event in [events.get_nowait() for _ in range(events.qsize())])


async def test_locked_dependency_and_migration_rules(assistant):
    a = assistant.agent
    (a.repo_root / "backend/requirements.in").write_text("numpy>=2\n")
    (a.repo_root / "backend/requirements.txt").write_text("numpy==2.2.1\n")
    def pin(version):
        return a.create_proposal("Deps", "Pin numpy", "test",
                                 [dict(file="backend/requirements.in", content=f"numpy=={version}\n")])
    assert pin("2.2.1")["status"] == "draft"
    with pytest.raises(ValueError):
        pin("3.1.2")
    with pytest.raises(ValueError):
        a.create_proposal("Rust", "Migration", "test", [dict(file="backend/app/voice/new.rs", content="fn run() {}")])
