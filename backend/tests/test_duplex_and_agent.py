import asyncio
import json
import os
import stat
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.agent.self_improve import CodeManagementAgent
from app.config import Config
from app.core.engine import Engine
from app.main import create_app
from app.providers.manager import Providers
from app.voice.dsp import BLOCK, RATE
from app.voice.duplex import DuplexTurnManager


def test_duplex_intent_classification_and_hesitation():
    dm = DuplexTurnManager()
    assert dm.classify("Stop speaking.", assistant_speaking=True)[0] == "interrupt_stop"
    assert dm.classify("रुको, पहले सुनो", assistant_speaking=True) == ("interrupt_stop", "पहले सुनो")
    assert dm.classify("थांब, मला मराठीत सांग", assistant_speaking=True)[0] == "interrupt_stop"
    assert dm.classify("Wait a second", assistant_speaking=True)[0] == "interrupt_pause"
    assert dm.classify("जरा थांब", assistant_speaking=True)[0] == "interrupt_pause"
    assert dm.classify("Continue", assistant_speaking=False)[0] == "resume_continue"
    assert dm.classify("पुढे सांग", assistant_speaking=False)[0] == "resume_continue"
    assert dm.classify("आगे बताओ", assistant_speaking=False)[0] == "resume_continue"
    assert dm.classify("Explain again", assistant_speaking=False)[0] == "repeat_explain"
    assert dm.classify("पुन्हा सांग", assistant_speaking=False)[0] == "repeat_explain"

    # Backchannels ignored while speaking
    for ack in ("yeah", "okay", "mm-hmm", "हो", "बरोबर", "अच्छा"):
        assert dm.classify(ack, assistant_speaking=True)[0] == "backchannel"
    assert dm.backchannels_ignored == 6

    # Hesitations extend end-of-speech silence timeout
    assert dm.adaptive_silence_ms("um let me think", 20, 850, 1200) >= 1600
    assert dm.adaptive_silence_ms("What time is it", 20, 850, 1200) == 850
    assert dm.adaptive_silence_ms("Long explanation here", 140, 850, 1200) == 1200


def test_duplex_echo_history_allows_stop():
    dm = DuplexTurnManager()
    dm.record_spoken("All available systems are online today.")
    assert dm.is_self_echo("systems are online")
    assert not dm.is_self_echo("Stop")
    assert not dm.is_self_echo("Wait")
    assert not dm.is_self_echo("What is the weather in Pune?")


async def test_backchannel_does_not_cancel_active_speech(tmp_path):
    cfg = Config(_env_file=None, data_dir=tmp_path, gemini_api_key="", groq_api_key="", microphone_enabled=False)
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        e.prefs.mic = True
        e.extend()
        rec = e.recognition
        rec.load = lambda: None
        rec.vad = lambda block: float(np.max(np.abs(block)) > 0.01)
        rec.decode = lambda *_: ("okay", "en", 0.92)
        tone = (0.2 * np.sin(2 * np.pi * 300 * np.arange(BLOCK) / RATE)).astype(np.float32)

        async def frames(_):
            yield np.zeros(BLOCK, np.float32)
            e.set_state("speaking")
            for i in range(55):
                yield tone if i < 20 else np.zeros(BLOCK, np.float32)

        rec.frames = frames
        e.current = e.spawn(asyncio.sleep(30))
        original = e.current
        await rec.run(e)
        await asyncio.sleep(0)
        assert not original.cancelled()
        assert rec.duplex.backchannels_ignored >= 1
    finally:
        await e.close()


async def test_pause_resume_and_repeat_continuity(tmp_path):
    cfg = Config(_env_file=None, data_dir=tmp_path, gemini_api_key="", groq_api_key="", microphone_enabled=False)
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        # Simulate paused multi-sentence reply
        e._queued_phrases = ["First sentence.", "Second sentence.", "Third sentence."]
        e._spoken_lang = "en"
        e.recognition.spoken = "First sentence."
        e.pause_speech()
        assert list(e.recognition.duplex.paused_phrases) == ["Second sentence.", "Third sentence."]

        e.submit("continue")
        await e.current
        assert "Second sentence." in e.answer and "Third sentence." in e.answer

        e.submit("explain again")
        await e.current
        assert "Second sentence." in e.answer
    finally:
        await e.close()


def _make_fake_repo(root: Path) -> None:
    (root / "backend/app/voice").mkdir(parents=True)
    (root / "backend/app/main.py").write_text(
        "TrustedHostMiddleware = 1\ncompare_digest = 1\nORIGINS = set()\n", encoding="utf-8"
    )
    (root / "backend/app/voice/helper.py").write_text(
        "def greet(name):\n    return f'Hello {name}'\n", encoding="utf-8"
    )
    (root / "backend/.env").write_text("SECRET_KEY=topsecret\n", encoding="utf-8")
    (root / "backend/data").mkdir(parents=True)
    (root / "backend/data/owner-code.txt").write_text("12345678\n", encoding="utf-8")


def test_agent_inspect_blocks_secrets_and_traversal(tmp_path):
    repo = tmp_path / "repo"
    data = tmp_path / "agent_data"
    _make_fake_repo(repo)
    agent = CodeManagementAgent(repo_root=repo, data_dir=data)
    info = agent.inspect_repo()
    paths = [m["path"] for m in info["backendModules"]]
    assert "backend/app/voice/helper.py" in paths
    assert all(".env" not in p and "owner-code" not in p for p in paths)

    for bad in ("../etc/passwd", "backend/.env", "backend/data/owner-code.txt", "backend/models/x.onnx"):
        with pytest.raises(ValueError):
            agent.validate_path(bad)


def test_agent_security_guardrails_and_core_flag(tmp_path):
    repo = tmp_path / "repo"
    data = tmp_path / "agent_data"
    _make_fake_repo(repo)
    agent = CodeManagementAgent(repo_root=repo, data_dir=data)

    # Blocked unsafe code addition
    p_bad = agent.create_proposal(
        goal="Run shell",
        summary="Unsafe change",
        rationale="test",
        changes=[{"file": "backend/app/voice/helper.py", "content": "import subprocess\nsubprocess.run('ls', shell=True)\n"}],
    )
    assert p_bad["status"] == "blocked_security"
    assert any("shell=True" in v for v in p_bad["securityViolations"])

    # Blocked disabling TrustedHostMiddleware in core file
    p_core = agent.create_proposal(
        goal="Remove guard",
        summary="Strip middleware",
        rationale="test",
        changes=[{"file": "backend/app/main.py", "content": "ORIGINS = set()\n"}],
    )
    assert p_core["coreRuntime"] is True
    assert p_core["status"] == "blocked_security"
    with pytest.raises(ValueError):
        agent.stage_and_verify(p_core["id"], run_tests=False)


def test_agent_sandbox_apply_backup_and_one_click_rollback(tmp_path):
    repo = tmp_path / "repo"
    data = tmp_path / "agent_data"
    _make_fake_repo(repo)
    target = repo / "backend/app/voice/helper.py"
    original = target.read_text(encoding="utf-8")
    agent = CodeManagementAgent(repo_root=repo, data_dir=data)

    # 1. Invalid syntax proposal must fail verification and block apply
    p_syntax = agent.create_proposal(
        goal="Break syntax",
        summary="Bad edit",
        rationale="test",
        changes=[{"file": "backend/app/voice/helper.py", "content": "def broken(:\n    pass\n"}],
    )
    verified_bad = agent.stage_and_verify(p_syntax["id"], run_tests=False)
    assert verified_bad["status"] == "failed_checks"
    with pytest.raises(ValueError):
        agent.approve_and_apply(p_syntax["id"], owner_verified=True)

    # 2. Valid proposal (modify + create new file) passes sandbox checks
    p_ok = agent.create_proposal(
        goal="Add warm greeting",
        summary="Improve greet helper",
        rationale="Clearer phrasing",
        changes=[
            {"file": "backend/app/voice/helper.py", "edits": [{"target": "Hello {name}", "replacement": "Good day, {name}"}]},
            {"file": "backend/app/voice/new_mod.py", "action": "create", "content": "VALUE = 42\n"},
        ],
    )
    verified_ok = agent.stage_and_verify(p_ok["id"], run_tests=False)
    assert verified_ok["status"] == "pending_approval"

    # Unverified owner cannot apply
    with pytest.raises(PermissionError):
        agent.approve_and_apply(p_ok["id"], owner_verified=False)

    # Owner approves & applies -> automatic SHA-256 backup created
    applied = agent.approve_and_apply(p_ok["id"], owner_verified=True)
    assert applied["status"] == "applied"
    assert "Good day" in target.read_text(encoding="utf-8")
    new_file = repo / "backend/app/voice/new_mod.py"
    assert new_file.exists()
    bdir = Path(agent.history[-1]["backupDir"])
    assert stat.S_IMODE(os.stat(bdir / "manifest.json").st_mode) == 0o600

    # Reload agent from disk to verify persistence
    reloaded = CodeManagementAgent(repo_root=repo, data_dir=data)
    assert reloaded.status()["history"][0]["status"] == "applied"

    # One-click rollback restores original byte-for-byte and removes newly created file
    rb = reloaded.rollback(p_ok["id"], owner_verified=True)
    assert rb["status"] == "rolled_back"
    assert target.read_text(encoding="utf-8") == original
    assert not new_file.exists()


async def test_agent_propose_with_mock_provider(tmp_path):
    repo = tmp_path / "repo"
    data = tmp_path / "agent_data"
    _make_fake_repo(repo)
    agent = CodeManagementAgent(repo_root=repo, data_dir=data)

    reply = json.dumps({
        "summary": "Optimize greeting",
        "rationale": "More natural tone",
        "migrationNote": "Rust not justified for a string helper.",
        "changes": [{"file": "backend/app/voice/helper.py", "action": "modify", "edits": [{"target": "Hello {name}", "replacement": "Welcome, {name}"}]}],
    })

    def handler(req):
        return httpx.Response(200, text=f'data: {json.dumps({"choices":[{"delta":{"content":reply}}]})}\n\ndata: [DONE]\n\n')

    cfg = Config(_env_file=None, data_dir=data, gemini_api_key="mock", groq_api_key="")
    providers = Providers(cfg, transport=httpx.MockTransport(handler))
    try:
        prop = await agent.propose("Improve voice helper greeting", providers, include_migration=True)
        assert prop["status"] == "draft"
        assert "Rust not justified" in prop["migrationNote"]
        assert prop["files"] == ["backend/app/voice/helper.py"]
    finally:
        await providers.close()


def test_agent_ws_requires_owner_unlock(tmp_path):
    cfg = Config(_env_file=None, data_dir=tmp_path, gemini_api_key="", groq_api_key="", microphone_enabled=False)
    app = create_app(cfg, sound=False)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/assistant", headers={"origin": "http://127.0.0.1:5173"}) as ws:
            ws.receive_json()  # assistant.ready
            ws.receive_json()  # timer.updated
            ws.send_json({"type": "agent.inspect", "id": "a1"})
            err = ws.receive_json()
            assert err["type"] == "assistant.error"
            ws.send_json({"type": "agent.apply", "id": "a2", "text": "fake", "confirm": True})
            err2 = ws.receive_json()
            assert err2["type"] == "assistant.error"

