"""Tests for ElevenLabs multilingual streaming TTS, routing, fallback, and Pi 5 profile."""
from __future__ import annotations

import asyncio
import json
import time

import httpx
import numpy as np
import pytest

from app.config import Config, Preferences
from app.core.engine import Engine
from app.intelligence.languages import language
from app.voice.duplex import DuplexTurnManager
from app.voice.elevenlabs_config import (
    DEFAULT_ELEVENLABS_MODEL,
    DEFAULT_VOICE_IDS,
    ElevenLabsClient,
    ElevenLabsError,
    build_voice_settings,
    model_supports_language,
    parse_pcm_sample_rate,
    resolve_voice_id,
)
from app.voice.speech import Speech


class _MockSpeaker:
    def __init__(self, **opts):
        self.rate = opts["samplerate"]
        self.samples = np.zeros(0, np.float32)
        self.active = False
        self.opens = 1

    def start(self):
        self.active = True

    def abort(self):
        self.active = False

    def close(self):
        self.abort()

    def write(self, pcm):
        self.samples = np.concatenate((self.samples, np.asarray(pcm, dtype=np.float32)))


class _ChunkedByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk


def _tone_pcm16_bytes(seconds: float = 0.5, rate: int = 24000, freq: float = 300.0) -> bytes:
    t = np.arange(int(rate * seconds), dtype=np.float32) / rate
    arr = (0.3 * np.sin(2 * np.pi * freq * t) * 32767.0).astype("<i2")
    return arr.tobytes()


def test_voice_ids_and_model_language_support():
    assert DEFAULT_VOICE_IDS == {
        "en": "DXFkLCBUTmvXpp2QwZjA",
        "hi": "puSx6jKmsrGQMNOlBw1X",
        "mr": "oIhZlnorjQiJ5jF7X73a",
        "kn": "K9wMnqOxfnDmtKBIH8oT",
    }
    assert DEFAULT_ELEVENLABS_MODEL == "eleven_v3"
    for lang in ("en", "hi", "mr", "kn"):
        assert model_supports_language("eleven_v3", lang) is True
        assert resolve_voice_id(lang) == DEFAULT_VOICE_IDS[lang]

    # Documented limitation: older v2/flash models do not support Marathi or Kannada
    assert model_supports_language("eleven_multilingual_v2", "en") is True
    assert model_supports_language("eleven_multilingual_v2", "hi") is True
    assert model_supports_language("eleven_multilingual_v2", "mr") is False
    assert model_supports_language("eleven_multilingual_v2", "kn") is False
    assert model_supports_language("eleven_flash_v2_5", "kn") is False
    assert parse_pcm_sample_rate("pcm_24000") == 24000
    assert build_voice_settings("en", speed_override=1.5)["speed"] == 1.2
    assert build_voice_settings("en", speed_override=0.3)["speed"] == 0.7


@pytest.mark.parametrize("text,default,detected,expected", [
    ("Hello UniVerse, how are you?", "en", None, "en"),
    ("युनिव्हर्स, तू काय करत आहेस?", "en", "hi", "mr"),
    ("यूनिवर्स, आज का मौसम बताओ।", "en", None, "hi"),
    ("ಯುನಿವರ್ಸ್, ನೀನು ಹೇಗಿದ್ದೀಯ?", "en", None, "kn"),
    ("Neenu hegiddiya?", "en", None, "kn"),
    ("Mala Python programming shikaychi aahe.", "en", None, "mr"),
    ("मला Python programming आणि API समजून घ्यायचा आहे.", "en", "hi", "mr"),
    ("मुझे machine learning के बारे में बताओ।", "en", None, "hi"),
    ("Reply in Kannada please.", "en", None, "kn"),
    ("मराठीत उत्तर दे.", "hi", None, "mr"),
    ("ಕನ್ನಡದಲ್ಲಿ ಹೇಳು.", "en", None, "kn"),
    # Follow-up continuity on ambiguous Devanagari
    ("अजून एक सांग", "mr", None, "mr"),
])
def test_multilingual_routing_en_hi_mr_kn(text, default, detected, expected):
    assert language(text, default=default, detected=detected) == expected


def test_duplex_kannada_intents():
    dm = DuplexTurnManager()
    assert dm.classify("ನಿಲ್ಲಿಸು", assistant_speaking=True)[0] == "interrupt_stop"
    assert dm.classify("ಸ್ವಲ್ಪ ತಡಿ", assistant_speaking=True)[0] == "interrupt_pause"
    assert dm.classify("ಮುಂದುವರಿಸು", assistant_speaking=False)[0] == "resume_continue"
    assert dm.classify("ಮತ್ತೆ ಹೇಳು", assistant_speaking=False)[0] == "repeat_explain"
    assert dm.classify("ಹೌದು", assistant_speaking=True)[0] == "backchannel"


async def test_streaming_pcm_odd_byte_boundaries_and_voice_routing():
    raw = _tone_pcm16_bytes(0.45, 24000)
    # Split deliberately on odd byte sizes to verify 16-bit alignment safety
    chunks = [raw[:1001], raw[1001:4334], raw[4334:]]
    seen_requests = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_requests.append((str(req.url), req.headers.get("xi-api-key"), json.loads(req.content)))
        return httpx.Response(200, stream=_ChunkedByteStream(chunks), headers={"content-type": "audio/pcm"})

    cfg = Config(_env_file=None, elevenlabs_api_key="test-key-not-real", tts_provider="elevenlabs")
    client = ElevenLabsClient(cfg, transport=httpx.MockTransport(handler))
    try:
        for lang, sample in [
            ("en", "Hello there."),
            ("hi", "नमस्ते।"),
            ("mr", "नमस्कार."),
            ("kn", "ನಮಸ್ಕಾರ."),
        ]:
            out = []
            async for pcm, sr in client.stream_pcm(sample, lang):
                assert sr == 24000
                assert pcm.dtype == np.float32
                out.append(pcm)
            total = np.concatenate(out)
            assert abs(len(total) - len(raw) // 2) == 0
            url, key, body = seen_requests[-1]
            assert DEFAULT_VOICE_IDS[lang] in url
            assert "output_format=pcm_24000" in url
            assert key == "test-key-not-real"
            assert body["model_id"] == "eleven_v3"
            assert body["language_code"] == lang
            assert 0.7 <= body["voice_settings"]["speed"] <= 1.2
    finally:
        await client.close()


@pytest.mark.parametrize("status_code", [401, 402, 403, 404, 429, 503])
async def test_elevenlabs_failure_cooldown_and_local_fallback(tmp_path, monkeypatch, status_code):
    import sounddevice as sd

    monkeypatch.setattr(sd, "OutputStream", _MockSpeaker)
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, text="error")

    cfg = Config(
        _env_file=None,
        data_dir=tmp_path,
        elevenlabs_api_key="test-key-not-real",
        tts_provider="elevenlabs",
        tts_fallback_provider="local",
        gemini_api_key="",
        groq_api_key="",
        microphone_enabled=False,
    )
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        e.sound = True
        e.speech.elevenlabs = ElevenLabsClient(cfg, transport=httpx.MockTransport(handler))
        fallback_calls = []
        e.speech.local_loaded = True
        e.speech.render_mixed = lambda text, lang, prefs, ov=None: (
            fallback_calls.append((lang, text.strip())) or (np.full(4800, 0.2, np.float32), 24000)
        )
        e.submit("", notice="First sentence. Second sentence.")
        await e.current
        # Only one HTTP call before cooldown engages (no retry storm / fallback loop!)
        assert calls == 1
        assert len(fallback_calls) == 2
        assert e.speech.elevenlabs.status()["state"] == "cooldown"
        assert "First sentence." in e.answer
    finally:
        await e.close()


async def test_elevenlabs_model_mismatch_rejects_kannada():
    cfg = Config(
        _env_file=None,
        elevenlabs_api_key="test-key-not-real",
        elevenlabs_model="eleven_multilingual_v2",
        tts_provider="elevenlabs",
    )
    client = ElevenLabsClient(cfg)
    try:
        with pytest.raises(ElevenLabsError, match="does not document support"):
            async for _ in client.stream_pcm("ನಮಸ್ಕಾರ", "kn"):
                pass
    finally:
        await client.close()


async def test_60s_streaming_answer_and_consecutive_languages(tmp_path, monkeypatch):
    import sounddevice as sd

    created = []

    def make_speaker(**opts):
        s = _MockSpeaker(**opts)
        created.append(s)
        return s

    monkeypatch.setattr(sd, "OutputStream", make_speaker)
    one_sec = _tone_pcm16_bytes(1.0, 24000)
    used_voices = []

    def handler(req: httpx.Request) -> httpx.Response:
        used_voices.append(str(req.url))
        # 5s per sentence chunk
        return httpx.Response(200, stream=_ChunkedByteStream([one_sec] * 5), headers={"content-type": "audio/pcm"})

    cfg = Config(
        _env_file=None,
        data_dir=tmp_path,
        elevenlabs_api_key="test-key-not-real",
        tts_provider="elevenlabs",
        gemini_api_key="",
        groq_api_key="",
        microphone_enabled=False,
    )
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        e.sound = True
        e.speech.elevenlabs = ElevenLabsClient(cfg, transport=httpx.MockTransport(handler))
        spoken_events = []
        orig_record = e.recognition.duplex.record_spoken
        e.recognition.duplex.record_spoken = lambda t: (spoken_events.append(t), orig_record(t))

        # 12 sentences x 5s = 60 seconds continuous streaming playback
        long_text = " ".join(f"Sentence number {i + 1}." for i in range(12))
        e.submit("", notice=long_text)
        await e.current
        assert len(created) == 1
        assert len(spoken_events) == 12
        assert len(created[0].samples) / 24000.0 >= 60.0
        assert e.speech.player.underruns == 0

        # Consecutive EN -> MR -> HI -> KN responses without restart
        for lang, text in [
            ("en", "All systems are operational."),
            ("mr", "युनिव्हर्स, तू काय करत आहेस?"),
            ("hi", "यूनिवर्स, आज का मौसम बताओ।"),
            ("kn", "ಯುನಿವರ್ಸ್, ನೀನು ಹೇಗಿದ್ದೀಯ?"),
        ]:
            e.language_override = lang
            e.submit("", notice=text)
            await e.current
            assert DEFAULT_VOICE_IDS[lang] in used_voices[-1]
    finally:
        await e.close()


def test_raspberry_pi_defers_local_onnx_when_elevenlabs_active():
    cfg = Config(
        _env_file=None,
        device_profile="raspberry_pi",
        tts_provider="elevenlabs",
        elevenlabs_api_key="test-key-not-real",
    )
    fake_rec = type("R", (), {"playback": lambda *a: None, "spoken": ""})()
    speech = Speech(fake_rec, cfg=cfg)
    speech.load()
    assert speech.local_loaded is False
    assert speech.synth is None
    assert speech.piper_session is None
    assert set(speech.voices.keys()) == {"elevenlabs:en", "elevenlabs:hi", "elevenlabs:mr", "elevenlabs:kn"}

