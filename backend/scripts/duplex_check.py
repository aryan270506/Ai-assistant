"""Paced virtual acoustic test with real local voices, VAD, AEC, STT and command routing.

No physical microphone or speaker. Only temporary agent and database state.
"""
import asyncio
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psutil

from app.config import Config, Preferences
from app.core.engine import Engine
from app.voice.dsp import RATE, BLOCK, resample_audio


class Speaker:
    def __init__(self, **options):
        self.rate = options["samplerate"]
        self.samples = np.zeros(0, np.float32)

    def start(self):
        self.active = True

    def abort(self):
        self.active = False

    def close(self):
        self.abort()

    def write(self, pcm):
        self.samples = np.concatenate((self.samples, resample_audio(pcm, self.rate, RATE)))
        time.sleep(len(pcm) / self.rate)


async def exercise(folder):
    cfg = Config(_env_file=None, data_dir=folder, gemini_api_key="", groq_api_key="",
                 microphone_enabled=False, mqtt_host="", serial_port="")
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        rec = e.recognition
        await asyncio.to_thread(e.speech.load)
        await asyncio.to_thread(rec.load)
        e.prefs = Preferences(mic=True, detect=False, allow_natural_interrupt=True)
        e.sound = True
        rng = np.random.default_rng(2026)
        process = psutil.Process()
        for lang, phrase in [("hi", "मुझे हिंदी में बताओ।"), ("mr", "मला मराठीत सांग.")]:
            pcm, sr = await asyncio.to_thread(e.speech.render, phrase, lang, e.prefs)
            print(lang, await asyncio.to_thread(rec.decode, resample_audio(pcm, sr, RATE), lang), flush=True)

        pcm, sr = await asyncio.to_thread(e.speech.render, "Change your particle sphere color to blue.",
                                          "en", e.prefs, "bm_daniel")
        user = resample_audio(pcm, sr, RATE)
        e.verified_until = time.monotonic() + 120
        e.extend()
        phrase = ("The weather has been changing throughout the afternoon. "
                  "In the morning there was a light breeze, but by the evening the sky was clear. "
                  "Tomorrow we can take a walk and see the sunrise together.")
        process.cpu_percent()
        with patch("sounddevice.OutputStream", Speaker):
            e.submit("", notice=phrase)
            previous = e.current
            async with asyncio.timeout(25):
                while not e.speech.player.playing:
                    await asyncio.sleep(0.01)
            speaker = e.speech.player.stream

            async def frames(_):
                start = time.monotonic()
                for n in range(0, len(user) + 3 * RATE, BLOCK):
                    await asyncio.sleep(max(0, start + n / RATE - time.monotonic()))
                    frame = rng.normal(0, 0.0012, BLOCK).astype(np.float32)
                    offset = n - 3 * BLOCK
                    if 0 <= offset <= len(speaker.samples) - BLOCK:
                        frame += 0.28 * speaker.samples[offset:offset + BLOCK]
                    offset = n - 32 * BLOCK
                    if 0 <= offset < len(user):
                        part = user[offset:offset + BLOCK]
                        frame[:len(part)] += 0.8 * part
                    yield frame

            rec.frames = frames
            await rec.run(e)
            await asyncio.wait({previous}, timeout=1)
            print("Recognized", e.transcript, "cancelled", previous.cancelled(), "hold ms", rec.hold_ms, "decision ms", rec.interrupt_ms,
                  "CPU % (one core = 100)", process.cpu_percent(),
                  "RSS MiB", round(process.memory_info().rss / 2**20), flush=True)
            assert previous.cancelled() and "blue" in e.transcript.lower()
            if e.code_jobs.task:
                await e.code_jobs.task
            print(e.code_jobs.message, flush=True)
            assert e.agent.status()["proposals"][0]["status"] == "pending_approval"
    finally:
        await e.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(exercise(Path(directory)))
