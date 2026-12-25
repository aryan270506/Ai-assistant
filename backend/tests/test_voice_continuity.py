"""Automated tests for continuous TTS playback, echo immunity, and full-duplex barge-in."""
from __future__ import annotations

import asyncio
import time
from unittest.mock import patch

import numpy as np
import pytest

from app.config import Config, Preferences, ROOT
from app.core.engine import Engine
from app.voice.dsp import AcousticEchoCanceller, BLOCK, RATE, resample_audio
from app.voice.duplex import DuplexTurnManager
from app.voice.player import AudioPlayer, HOLD_TIMEOUT_S
from app.voice.recognition import Utterance, wake_command
from app.voice.speech import Speech


class _TimedSpeaker:
    def __init__(self, **opts):
        self.rate = opts["samplerate"]
        self.samples = np.zeros(0, np.float32)
        self.active = False
        self.writes = 0
        self.aborted = False
        self.closed = False
        self.max_gap_ms = 0.0
        self.large_gaps = []
        self._last_write_end: float | None = None

    def start(self):
        self.active = True

    def abort(self):
        self.active = False
        self.aborted = True

    def close(self):
        self.abort()
        self.closed = True

    def write(self, pcm):
        now = time.monotonic()
        if self._last_write_end is not None:
            gap_ms = (now - self._last_write_end) * 1000.0
            if gap_ms > self.max_gap_ms:
                self.max_gap_ms = gap_ms
            if gap_ms > 200.0:
                self.large_gaps.append(round(gap_ms, 1))
        self.writes += 1
        self.samples = np.concatenate((self.samples, np.asarray(pcm, dtype=np.float32)))
        # Scale sleep slightly fast for unit tests when mocked, or real-time when needed
        self._last_write_end = time.monotonic()


def test_aec_cancels_multipath_room_reverb_echo():
    rng = np.random.default_rng(123)
    aec = AcousticEchoCanceller(rate=RATE, block_size=BLOCK)
    spk = rng.normal(0, 0.14, RATE).astype(np.float32)
    aec.feed_reference(spk, RATE)

    # Multi-reflection room echo spanning 40–66 ms
    echo = (
        0.35 * spk[-BLOCK - 640 : -640]
        + 0.20 * spk[-BLOCK - 820 : -820]
        + 0.12 * spk[-BLOCK - 1060 : -1060]
    ) * 2.55
    echo = np.clip(echo, -1.0, 1.0).astype(np.float32)
    out, pure_echo = aec.process(echo, enabled=True)
    in_rms = float(np.sqrt(np.mean(echo ** 2)))
    out_rms = float(np.sqrt(np.mean(out ** 2)))
    assert pure_echo is True
    assert aec.double_talk is False
    assert out_rms < in_rms * 0.20


def test_aec_reverb_plus_near_end_preserves_near_end():
    rng = np.random.default_rng(321)
    aec = AcousticEchoCanceller(rate=RATE, block_size=BLOCK)
    spk = rng.normal(0, 0.14, RATE).astype(np.float32)
    aec.feed_reference(spk, RATE)
    near = rng.normal(0, 0.08, BLOCK).astype(np.float32)
    mixed = (
        0.35 * spk[-BLOCK - 640 : -640]
        + 0.20 * spk[-BLOCK - 820 : -820]
        + near
    ).astype(np.float32)
    out, pure_echo = aec.process(mixed, enabled=True)
    assert pure_echo is False
    assert aec.double_talk is True
    assert np.corrcoef(out, near)[0, 1] > 0.85


def test_duplex_rejects_garbled_self_echo_but_allows_user_leads():
    dm = DuplexTurnManager()
    dm.record_spoken(
        "In the morning there was a light breeze moving slowly across the green hills."
    )
    assert dm.is_self_echo("light breeze by the morning")
    assert not dm.is_self_echo("Stop speaking")
    assert not dm.is_self_echo("Wait a second")
    assert not dm.is_self_echo("What about the breeze tomorrow?")
    assert not dm.is_self_echo("No, tell me about the afternoon instead")


async def test_60_second_continuous_playback_ordered_single_stream(monkeypatch):
    import sounddevice as sd

    created = []

    def make_speaker(**opts):
        s = _TimedSpeaker(**opts)
        created.append(s)
        return s

    monkeypatch.setattr(sd, "OutputStream", make_speaker)
    played_texts = []
    finished = []
    player = AudioPlayer()
    pcm_queue: asyncio.Queue = asyncio.Queue(maxsize=4)

    async def producer():
        # 12 chunks x 5.0 seconds = 60 seconds of continuous audio
        for idx in range(12):
            t = np.arange(24000 * 5, dtype=np.float32) / 24000
            freq = 220 + idx * 15
            tone = (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
            await pcm_queue.put((tone, 24000, f"Sentence {idx + 1}."))
        await pcm_queue.put(None)

    prod = asyncio.create_task(producer())
    await player.play_stream(
        pcm_queue,
        volume=0.8,
        device=None,
        on_text=played_texts.append,
        on_finished=lambda: finished.append(True),
    )
    await prod
    assert len(created) == 1, "Output stream should open once for the whole reply"
    assert played_texts == [f"Sentence {i + 1}." for i in range(12)]
    assert finished == [True]
    assert player.max_gap_ms < 200.0
    assert player.underruns == 0
    assert created[0].large_gaps == []
    # ~60s of speech + 11 * 55ms inter-phrase gaps (minus trimmed silence padding)
    assert len(created[0].samples) / 24000.0 > 59.0
    player.close()


async def test_reverb_self_echo_never_stalls_active_playback(tmp_path):
    cfg = Config(_env_file=None, data_dir=tmp_path, gemini_api_key="", groq_api_key="", microphone_enabled=False)
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        rec = e.recognition
        rec.load = lambda: None
        e.prefs = Preferences(
            mic=True, sensitivity=2.55, wake=0.25, speed=1.48, speed_en=1.48,
            volume=0.72, echo_cancellation=True, noise_suppression=True,
            speaker_mode="active", allow_natural_interrupt=True, interrupt_sensitivity=0.8,
        )
        e.sound = True
        e.extend()

        # Simulate slow whisper-small CPU decode returning garbled self-echo
        def slow_echo_decode(samples, lang=None):
            time.sleep(0.25)
            return ("light breeze by the morning", "en", 0.65)

        rec.vad = lambda x: 0.92 if float(np.sqrt(np.mean(x ** 2))) > 0.02 else 0.05
        rec.decode = slow_echo_decode
        rec.speaker.verify = lambda *a, **k: (True, 0.72, "matched")

        def synth(text, lang, prefs, override_voice=None):
            t = np.arange(24000 * 3, dtype=np.float32) / 24000
            rng = np.random.default_rng(abs(hash(text)) % 10000)
            wave = (0.2 * np.sin(2 * np.pi * 240 * t) + 0.08 * rng.normal(0, 1, len(t))).astype(np.float32)
            return wave, 24000

        e.speech.render_mixed = synth

        class RealTimeSpeaker(_TimedSpeaker):
            def __init__(self, **opts):
                super().__init__(**opts)
                self.pcm16 = np.zeros(0, np.float32)

            def write(self, pcm):
                super().write(pcm)
                self.pcm16 = np.concatenate((self.pcm16, resample_audio(pcm, self.rate, RATE)))
                time.sleep(len(pcm) / self.rate)

        hold_events = []
        orig_hold = e.speech.player.hold

        def spy_hold(turn):
            res = orig_hold(turn)
            if res:
                hold_events.append(time.monotonic())
            return res

        e.speech.player.hold = spy_hold

        text = (
            "In the morning there was a light breeze moving slowly across the green hills. "
            "By the evening the sky became completely clear and bright stars appeared."
        )
        with patch("sounddevice.OutputStream", RealTimeSpeaker):
            e.submit("", notice=text)
            prev_task = e.current
            async with asyncio.timeout(5):
                while not e.speech.player.playing:
                    await asyncio.sleep(0.01)
            speaker = e.speech.player.stream
            rng = np.random.default_rng(7)
            cursor = 0

            async def reverb_mic(_):
                nonlocal cursor
                start = time.monotonic()
                for n in range(0, 7 * RATE, BLOCK):
                    if not e.busy and not e.speech.player.playing:
                        break
                    await asyncio.sleep(max(0, start + n / RATE - time.monotonic()))
                    frame = rng.normal(0, 0.001, BLOCK).astype(np.float32)
                    pcm16 = speaker.pcm16
                    for d_smp, g in ((640, 0.35), (820, 0.20), (1060, 0.12)):
                        if len(pcm16) > cursor and len(pcm16) >= BLOCK + d_smp:
                            frame += g * pcm16[len(pcm16) - BLOCK - d_smp : len(pcm16) - d_smp]
                    cursor = len(pcm16)
                    yield frame

            rec.frames = reverb_mic
            await asyncio.wait_for(rec.run(e), timeout=15)
            await asyncio.wait_for(prev_task, timeout=10)
            assert hold_events == [], f"Unexpected hold triggered during echo: {hold_events}"
            assert not prev_task.cancelled(), "Assistant cancelled its own speech on echo!"
            assert speaker.large_gaps == [], f"Unexpected playback stalls: {speaker.large_gaps}"
            assert e.speech.player.max_gap_ms < 200.0
    finally:
        await e.close()


async def test_hold_release_on_rejected_partial_and_capped_timeout(tmp_path):
    cfg = Config(_env_file=None, data_dir=tmp_path, gemini_api_key="", groq_api_key="", microphone_enabled=False)
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        e.prefs.mic = True
        e.extend()
        e.current = e.spawn(asyncio.sleep(30))
        e.speech.player.playing = True
        turn = Utterance(e.conversation, e.request, time.monotonic(), True, True)
        assert e.speech.player.hold(turn)
        assert not e.speech.player._resume.is_set()
        e.recognition.decode = lambda *_: ("random background chatter", "en", 0.30)
        await e.recognition._interpret(e, turn, np.zeros(RATE, np.float32), 10, False)
        assert e.speech.player._resume.is_set(), "Rejected partial must release any active hold"
        assert HOLD_TIMEOUT_S <= 3.0
    finally:
        await e.close()


async def test_delayed_stream_chunk_and_consecutive_questions(tmp_path, monkeypatch):
    import sounddevice as sd

    monkeypatch.setattr(sd, "OutputStream", _TimedSpeaker)
    cfg = Config(_env_file=None, data_dir=tmp_path, gemini_api_key="", groq_api_key="", microphone_enabled=False)
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        e.sound = True
        e.verified_until = time.monotonic() + 60
        played = []

        def fake_render(text, lang, prefs, override_voice=None):
            played.append(text.strip())
            return np.full(6000, 0.2, np.float32), 24000

        e.speech.render_mixed = fake_render

        async def slow_gen(text, lang, image, owner):
            yield "First part of the answer. "
            await asyncio.sleep(0.15)
            yield "Second part after a brief model delay."

        e.generate = slow_gen
        e.submit("Explain something complex.")
        await e.current
        assert played == ["First part of the answer.", "Second part after a brief model delay."]

        # Consecutive question without restart
        e.generate = Engine.generate.__get__(e, Engine)
        e.submit("Who are you?")
        await e.current
        assert "UniVerse" in e.answer
        assert len(played) >= 3
        assert wake_command("Hello UniVerse, what time is it?") == "what time is it?"
    finally:
        await e.close()


@pytest.mark.skipif(
    not (ROOT / "models/kokoro-v1.0.int8.onnx").exists() or not (ROOT / "models/piper/mr_IN-google-medium.onnx").exists(),
    reason="Local multilingual TTS models missing",
)
async def test_multilingual_pipelined_playback_en_hi_mr(tmp_path, monkeypatch):
    import sounddevice as sd

    class RealTimeSpeaker(_TimedSpeaker):
        def write(self, pcm):
            super().write(pcm)
            time.sleep(len(pcm) / self.rate)

    speakers = []

    def make_speaker(**opts):
        s = RealTimeSpeaker(**opts)
        speakers.append(s)
        return s

    monkeypatch.setattr(sd, "OutputStream", make_speaker)
    cfg = Config(_env_file=None, data_dir=tmp_path, gemini_api_key="", groq_api_key="", microphone_enabled=False)
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        await asyncio.to_thread(e.speech.load)
        e.sound = True
        samples = [
            ("en", "All available systems are online. Ready to continue in English."),
            ("hi", "सभी सिस्टम ऑनलाइन हैं। मैं हिंदी में बोल सकता हूँ।"),
            ("mr", "सर्व सिस्टम ऑनलाइन आहेत. मी मराठीत स्पष्ट बोलू शकतो."),
        ]
        for lang, text in samples:
            e.language_override = lang
            e.submit("", notice=text)
            await e.current
            assert e.speech.player.underruns == 0
            assert e.speech.player.max_gap_ms < 200.0
    finally:
        await e.close()


async def test_repeated_allows_normal_speech_after_playback_ends(tmp_path):
    cfg = Config(_env_file=None, data_dir=tmp_path, gemini_api_key="", groq_api_key="", microphone_enabled=False)
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        rec = e.recognition
        rec.duplex.record_spoken("Good evening, Aryan. All available systems are online. How may I assist you today?")
        # Simulate playback ended > 3.5s ago
        rec.aec.last_played = time.monotonic() - 5.0
        assert rec.repeated("how are you today") is False
        assert rec.repeated("systems are online") is False
    finally:
        await e.close()


async def test_listening_skips_partial_decode_and_extends_active_mode(tmp_path):
    cfg = Config(_env_file=None, data_dir=tmp_path, gemini_api_key="", groq_api_key="", microphone_enabled=False)
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        e.prefs.mic = True
        e.prefs.speaker_mode = "active"
        e.deadline = time.monotonic() + 5.0
        before_deadline = e.deadline
        rec = e.recognition
        rec.load = lambda: None
        rec.vad = lambda block: 0.95 if float(np.max(np.abs(block))) > 0.02 else 0.0
        seen_finals = []
        rec.decode = lambda *_: ("What time is it?", "en", 0.92)
        orig_interpret = rec._interpret

        async def spy_interpret(eng, turn, samples, voiced, final):
            seen_finals.append(final)
            return await orig_interpret(eng, turn, samples, voiced, final)

        rec._interpret = spy_interpret
        tone = (0.2 * np.sin(2 * np.pi * 300 * np.arange(BLOCK) / RATE)).astype(np.float32)

        async def frames(_):
            # 35 voiced blocks (> 30 partial threshold) followed by 32 quiet blocks (> 850ms silence)
            for _ in range(35):
                yield tone
            for _ in range(32):
                yield np.zeros(BLOCK, dtype=np.float32)

        rec.frames = frames
        await rec.run(e)
        if e.current:
            await e.current
        assert seen_finals == [True], f"Expected only final decode during normal listening, got {seen_finals}"
        assert e.deadline > before_deadline
        assert "IST" in e.answer
    finally:
        await e.close()


async def test_player_falls_back_to_native_sample_rate_on_stream_error(monkeypatch):
    import sounddevice as sd

    attempts = []

    class Only48kSpeaker(_TimedSpeaker):
        def __init__(self, **opts):
            attempts.append((opts["samplerate"], opts.get("latency")))
            if opts["samplerate"] != 48000:
                raise RuntimeError("AUHAL -10851")
            super().__init__(**opts)

    monkeypatch.setattr(sd, "OutputStream", Only48kSpeaker)
    monkeypatch.setattr(sd, "query_devices", lambda *a, **k: {"default_samplerate": 48000.0})
    player = AudioPlayer()
    pcm_queue: asyncio.Queue = asyncio.Queue(maxsize=4)
    await pcm_queue.put((np.full(24000, 0.2, np.float32), 24000, "Testing native sample rate."))
    await pcm_queue.put(None)
    await player.play_stream(pcm_queue, volume=0.8, device=None)
    assert player.stream_rate == 48000
    assert player.stream_opens == 1
    assert attempts[0][0] == 48000
    assert len(player.stream.samples) > 40000
    player.close()



