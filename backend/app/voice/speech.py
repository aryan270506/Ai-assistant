"""Multilingual neural TTS engine with concurrent phrase pipelining.

Voice backends supported (all free, zero paid API keys):
1. Kokoro v1.0 ONNX (local, offline): British male (bm_george, bm_daniel, bm_lewis, bm_fable)
   and Hindi male (hm_omega, hm_psi).
2. Piper ONNX mr_IN-google-medium (local, offline): Genuine neural Marathi with 9 speakers.
3. Edge TTS (optional free online neural voices, clearly tagged):
   en-GB-RyanNeural, en-GB-ThomasNeural, hi-IN-MadhurNeural, mr-IN-ManoharNeural.
   Only synthesized assistant text is sent when an Edge voice is selected; mic audio is never uploaded.
4. macOS system voices (say): Daniel (en-GB), Lekha (hi-IN), Rishi (en-IN), etc.
5. eSpeak-ng: explicit last-resort fallback only, never silent.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

from app.config import LANGS, ROOT
from app.voice.elevenlabs_config import (
    DEFAULT_VOICE_IDS,
    ElevenLabsClient,
    ElevenLabsError,
    get_voice_map,
    resolve_language,
    resolve_voice_id,
)
from app.voice.normalizer import PREVIEW_SENTENCES, segment_by_script, spoken
from app.voice.player import AudioPlayer
from app.voice.recognition import meter

log = logging.getLogger("universe.voice.speech")

EDGE_VOICES = {
    "edge:en-GB-RyanNeural": ("en", "Ryan · British Male (online neural)"),
    "edge:en-GB-ThomasNeural": ("en", "Thomas · British Male Deep (online neural)"),
    "edge:hi-IN-MadhurNeural": ("hi", "Madhur · Hindi Male (online neural)"),
    "edge:mr-IN-ManoharNeural": ("mr", "Manohar · Marathi Male (online neural)"),
}

KOKORO_LABELS = {
    "bm_george": "George · British Male (local)",
    "bm_daniel": "Daniel · British Male (local)",
    "bm_lewis": "Lewis · British Male (local)",
    "bm_fable": "Fable · British Male (local)",
    "hm_omega": "Omega · Hindi Male (local)",
    "hm_psi": "Psi · Hindi Male (local)",
}

PIPER_MR_DIR = ROOT / "models" / "piper"
PIPER_MR_MODEL = PIPER_MR_DIR / "mr_IN-google-medium.onnx"
PIPER_MR_CONFIG = PIPER_MR_DIR / "mr_IN-google-medium.onnx.json"

SPEED_PRESETS = {
    "relaxed": 0.95,
    "normal": 1.15,
    "fast": 1.30,
    "very_fast": 1.48,
}


def _decode_mp3_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode MP3 bytes to mono float32 PCM using PyAV (no external ffmpeg binary needed)."""
    import av

    with av.open(io.BytesIO(raw), format="mp3") as container:
        stream = container.streams.audio[0]
        rate = int(stream.rate or 24000)
        chunks = []
        for frame in container.decode(stream):
            arr = frame.to_ndarray()
            if arr.ndim == 2:
                arr = arr.mean(axis=0)
            if arr.dtype != np.float32:
                if np.issubdtype(arr.dtype, np.integer):
                    info = np.iinfo(arr.dtype)
                    arr = arr.astype(np.float32) / max(abs(info.min), info.max)
                else:
                    arr = arr.astype(np.float32)
            chunks.append(arr)
    if not chunks:
        return np.zeros(0, dtype=np.float32), rate
    return np.concatenate(chunks).astype(np.float32), rate


class Speech:
    def __init__(self, recognition, cfg=None):
        self.recognition = recognition
        self.cfg = cfg
        self.elevenlabs = ElevenLabsClient(cfg) if cfg is not None else None
        self.synth = None
        self.piper_session = None
        self.piper_cfg = None
        self.lock = threading.Lock()
        self.voices: dict[str, str] = {}
        self.voice_labels: dict[str, str] = {}
        self.system: dict[str, str] = {}
        self.failures: set[str] = set()
        self.edge_available = False
        self.local_loaded = False
        self.latency: int | None = None
        self.tts_ms: int | None = None
        self.selected = ""
        self.selected_by_lang: dict[str, str] = {}
        self.warning = ""
        self.player = AudioPlayer(
            on_reference=self.recognition.playback,
        )

    def elevenlabs_status(self) -> dict:
        if self.elevenlabs is None:
            return {"state": "unconfigured", "voices": dict(DEFAULT_VOICE_IDS)}
        return self.elevenlabs.status()

    async def aclose(self) -> None:
        if self.elevenlabs is not None:
            await self.elevenlabs.close()

    def _register_elevenlabs_voices(self) -> None:
        if self.elevenlabs is None or not self.elevenlabs.configured:
            return
        names = {
            "en": "ElevenLabs · English",
            "hi": "ElevenLabs · Hindi",
            "mr": "ElevenLabs · Marathi",
            "kn": "ElevenLabs · Kannada",
        }
        for lang, vid in get_voice_map(self.cfg).items():
            key = f"elevenlabs:{lang}"
            self.voices[key] = lang
            self.voice_labels[key] = f"{names.get(lang, lang)} ({vid[:6]}…)"

    def _should_skip_eager_local(self) -> bool:
        """On Raspberry Pi 5 (4 GB), skip loading heavy local ONNX TTS when ElevenLabs is active."""
        return (
            self.cfg is not None
            and getattr(self.cfg, "device_profile", "macos") == "raspberry_pi"
            and self.elevenlabs is not None
            and self.elevenlabs.available
        )

    def load(self) -> None:
        self.voices.clear()
        self.voice_labels.clear()
        self.system.clear()
        self._register_elevenlabs_voices()

        if self._should_skip_eager_local():
            log.info("Raspberry Pi profile with ElevenLabs active: deferring local TTS model loading.")
            return

        self._load_local_models()

    def _load_local_models(self) -> None:
        if self.local_loaded:
            return
        self.local_loaded = True

        # 1. Kokoro local neural British English & Hindi male voices
        try:
            from kokoro_onnx import Kokoro
            model_path = ROOT / "models" / "kokoro-v1.0.int8.onnx"
            voices_path = ROOT / "models" / "voices-v1.0.bin"
            if model_path.exists() and voices_path.exists():
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
                self.synth = Kokoro.from_session(session, str(voices_path))
                for voice in self.synth.get_voices():
                    if voice in KOKORO_LABELS:
                        lang = "hi" if voice.startswith("h") else "en"
                        self.voices[voice] = lang
                        self.voice_labels[voice] = KOKORO_LABELS[voice]
        except Exception as exc:
            logging.warning("Kokoro load failed (%s)", type(exc).__name__)
            self.synth = None

        # 2. Piper local neural Marathi ONNX model (9 speakers, sid=1 is lowest-pitch)
        if PIPER_MR_MODEL.exists() and PIPER_MR_CONFIG.exists():
            try:
                import onnxruntime as ort
                self.piper_cfg = json.loads(PIPER_MR_CONFIG.read_text(encoding="utf-8"))
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                self.piper_session = ort.InferenceSession(
                    str(PIPER_MR_MODEL), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                for sid, spk_name in [
                    (1, "Marathi Neural 1 · lowest pitch (local)"),
                    (0, "Marathi Neural 2 · clear (local)"),
                    (4, "Marathi Neural 3 · balanced (local)"),
                ]:
                    vid = f"piper:mr_IN-{sid}"
                    self.voices[vid] = "mr"
                    self.voice_labels[vid] = spk_name
            except Exception as exc:
                logging.warning("Piper Marathi load failed (%s)", type(exc).__name__)
                self.piper_session = None

        # 3. Optional free Edge neural voices (British male, Hindi male, Marathi male)
        try:
            import edge_tts  # noqa: F401
            self.edge_available = True
            for vid, (lang, label) in EDGE_VOICES.items():
                self.voices[vid] = lang
                self.voice_labels[vid] = label
        except ImportError:
            self.edge_available = False

        # 4. macOS system voices (Daniel, Lekha, Rishi, etc.)
        if shutil.which("say"):
            try:
                raw = subprocess.check_output(["say", "-v", "?"], text=True, timeout=8)
                for line in raw.splitlines():
                    match = re.match(r"(.+?)\s+([a-z]{2})_[A-Z]{2}\s+#", line)
                    if match and match[2] in LANGS:
                        name, lang = match[1].strip(), match[2]
                        self.system.setdefault(lang, name)
                        self.voices[name] = lang
                        self.voice_labels[name] = f"{name} · system ({lang})"
            except Exception:
                pass

        # 5. eSpeak-ng last-resort fallback (register without claiming natural quality)
        for lang in ("en", "hi", "mr"):
            vid = f"espeak-{lang}"
            if vid not in self.voices:
                try:
                    self.espeak("test", lang, 1.0)
                    self.voices[vid] = lang
                    self.voice_labels[vid] = f"eSpeak fallback ({lang}, robotic)"
                except Exception:
                    continue

    def catalog(self) -> list[dict]:
        """Return structured voice catalog for Settings & voice comparison."""
        items = []
        for vid, lang in self.voices.items():
            if vid in self.failures:
                continue
            items.append({
                "id": vid,
                "lang": lang,
                "label": self.voice_labels.get(vid, vid),
                "online": vid.startswith(("edge:", "elevenlabs:")),
                "fallback": vid.startswith("espeak-"),
            })
        return items

    @staticmethod
    def espeak(text: str, lang: str, speed: float) -> tuple[np.ndarray, int]:
        wpm = max(100, min(320, int(175 * speed)))
        data = subprocess.run(
            [sys.executable, str(ROOT / "app/voice/espeak.py"), lang, str(wpm)],
            input=text.encode("utf-8"),
            capture_output=True,
            check=True,
            timeout=10,
        )
        return sf.read(io.BytesIO(data.stdout), dtype="float32")

    def _piper_mr(self, text: str, sid: int, speed: float) -> tuple[np.ndarray, int]:
        if self.piper_session is None or self.piper_cfg is None:
            raise RuntimeError("Piper Marathi model not loaded")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "app/voice/piper_phonemize.py"), "mr"],
            input=text.encode("utf-8"),
            capture_output=True,
            check=True,
            timeout=10,
        )
        ipa = unicodedata.normalize("NFD", proc.stdout.decode("utf-8", errors="ignore"))
        pmap = self.piper_cfg["phoneme_id_map"]
        ids = [1, 0]
        for ch in ipa:
            if ch in pmap:
                ids.extend(pmap[ch])
                ids.append(0)
        ids.append(2)
        length_scale = float(np.clip(1.0 / max(0.7, speed), 0.55, 1.45))
        scales = np.array([
            float(self.piper_cfg["inference"].get("noise_scale", 0.5)),
            length_scale,
            float(self.piper_cfg["inference"].get("noise_w", 0.333)),
        ], dtype=np.float32)
        arr = np.array([ids], dtype=np.int64)
        lens = np.array([len(ids)], dtype=np.int64)
        spk = np.array([int(sid)], dtype=np.int64)
        wav = self.piper_session.run(
            None, {"input": arr, "input_lengths": lens, "scales": scales, "sid": spk}
        )[0].squeeze()
        return np.asarray(wav, dtype=np.float32), int(self.piper_cfg["audio"]["sample_rate"])

    @staticmethod
    def _edge_sync(text: str, voice_name: str, speed: float) -> tuple[np.ndarray, int]:
        import edge_tts

        pct = int(round((speed - 1.0) * 100))
        rate_str = f"{pct:+d}%"

        async def _fetch() -> bytes:
            comm = edge_tts.Communicate(text, voice_name, rate=rate_str)
            buf = bytearray()
            async for chunk in comm.stream():
                if chunk.get("type") == "audio":
                    buf.extend(chunk["data"])
            return bytes(buf)

        # Run inside an isolated loop in the worker thread with bounded timeout
        raw = asyncio.run(asyncio.wait_for(_fetch(), timeout=12.0))
        if not raw:
            raise RuntimeError("Empty Edge TTS response")
        return _decode_mp3_bytes(raw)

    def _preferred_speed(self, lang: str, prefs) -> float:
        if lang == "mr":
            return float(getattr(prefs, "speed_mr", prefs.speed))
        if lang == "hi":
            return float(getattr(prefs, "speed_hi", prefs.speed))
        if lang == "kn":
            return float(getattr(prefs, "speed_kn", prefs.speed))
        return float(getattr(prefs, "speed_en", prefs.speed))

    def _candidate_voices(self, lang: str, prefs, override_voice: str | None = None) -> list[str]:
        if override_voice and override_voice != "auto":
            return [override_voice, *self._default_chain(lang)]
        lang_pref = (
            getattr(prefs, "voice_mr", "auto") if lang == "mr"
            else getattr(prefs, "voice_hi", "auto") if lang == "hi"
            else getattr(prefs, "voice_kn", "auto") if lang == "kn"
            else getattr(prefs, "voice_en", "auto") if lang == "en"
            else "auto"
        )
        legacy = getattr(prefs, "voice", "auto")
        chosen = lang_pref if lang_pref != "auto" else (legacy if self.voices.get(legacy) == lang else "auto")
        chain = []
        if chosen and chosen != "auto":
            chain.append(chosen)
        chain.extend(self._default_chain(lang))
        # Deduplicate preserving priority order
        seen = set()
        return [v for v in chain if v and not (v in seen or seen.add(v))]

    def _default_chain(self, lang: str) -> list[str]:
        if lang == "mr":
            return [
                "piper:mr_IN-1",
                "piper:mr_IN-0",
                "piper:mr_IN-4",
                self.system.get("mr", ""),
                "espeak-mr",
            ]
        if lang == "hi":
            return [
                "hm_omega",
                "hm_psi",
                self.system.get("hi", ""),
                "espeak-hi",
            ]
        return [
            "bm_george",
            "bm_daniel",
            "bm_lewis",
            "bm_fable",
            "Daniel",
            self.system.get(lang, ""),
            f"espeak-{lang}",
        ]

    def _synth_single(self, text: str, lang: str, voice: str, speed: float) -> tuple[np.ndarray, int]:
        if voice.startswith("espeak-"):
            return self.espeak(text, lang, speed)
        if voice.startswith("edge:"):
            return self._edge_sync(text, voice.split(":", 1)[1], speed)
        if voice.startswith("piper:mr_IN-"):
            sid = int(voice.rsplit("-", 1)[1])
            return self._piper_mr(text, sid, speed)
        if voice.startswith(("bm_", "hm_")):
            if self.synth is None:
                raise RuntimeError("Kokoro unavailable")
            return self.synth.create(
                text, voice=voice, speed=speed, lang="hi" if lang == "hi" else "en-gb"
            )
        # macOS system voice
        with tempfile.TemporaryDirectory() as folder:
            path = folder + "/voice.aiff"
            wpm = max(110, min(320, int(175 * speed)))
            subprocess.run(
                ["say", "-v", voice, "-r", str(wpm), "-o", path],
                input=text.encode("utf-8"),
                check=True,
                timeout=20,
                capture_output=True,
            )
            return sf.read(path, dtype="float32")

    def render(self, text: str, lang: str, prefs, override_voice: str | None = None, raw: bool = False) -> tuple[np.ndarray, int]:
        norm_lang = "en" if lang == "hinglish" else lang
        cleaned = text if raw else spoken(text, norm_lang)
        if not cleaned:
            return np.zeros(0, dtype=np.float32), 24000
        speed = self._preferred_speed(norm_lang, prefs)
        if not raw:
            # Give dense numerical phrases slightly more space than short replies.
            if len(re.findall(r"\d+", text)) >= 3:
                speed = max(0.8, speed * 0.95)
            elif len(text) < 38 and text.endswith(("!", "?", "।")):
                speed = min(1.6, speed * 1.025)
        options = self._candidate_voices(norm_lang, prefs, override_voice=override_voice)
        requested = override_voice if (override_voice and override_voice != "auto") else options[0] if options else ""

        with self.lock:
            for voice in options:
                if not voice or voice not in self.voices or voice in self.failures:
                    continue
                if self.voices.get(voice) != norm_lang:
                    continue
                try:
                    t0 = time.perf_counter()
                    pcm, rate = self._synth_single(cleaned, norm_lang, voice, speed)
                    self.tts_ms = round((time.perf_counter() - t0) * 1000)
                    self.selected = voice
                    self.selected_by_lang[norm_lang] = voice
                    if requested and voice != requested and not (
                        requested.startswith("edge:") and norm_lang == "mr" and voice.startswith("piper:")
                    ):
                        self.warning = f"{self.voice_labels.get(requested, requested)} failed. Using {self.voice_labels.get(voice, voice)}."
                    elif voice.startswith("espeak-"):
                        self.warning = f"Using eSpeak fallback for {LANGS.get(norm_lang, norm_lang)}. Install a neural voice for natural speech."
                    return np.asarray(pcm, dtype=np.float32), int(rate)
                except Exception as exc:
                    logging.warning("TTS voice %s failed (%s)", voice, type(exc).__name__)
                    # Do not permanently blacklist Edge TTS on transient offline errors
                    if not voice.startswith("edge:"):
                        self.failures.add(voice)
        raise RuntimeError(f"No compatible voice available for {norm_lang}")

    def render_mixed(self, text: str, default_lang: str, prefs, override_voice: str | None = None) -> tuple[np.ndarray, int]:
        """Route mixed-language phrases to native voices per script segment."""
        if override_voice and override_voice != "auto":
            return self.render(text, default_lang, prefs, override_voice=override_voice)
        norm_lang = "en" if default_lang == "hinglish" else default_lang
        segments = segment_by_script(text, norm_lang)
        if len(segments) <= 1:
            seg_lang = segments[0][1] if segments else norm_lang
            return self.render(text, seg_lang, prefs)

        target_rate = 24000
        pieces = []
        from app.voice.dsp import resample_audio

        for seg_text, seg_lang in segments:
            pcm, sr = self.render(seg_text, seg_lang, prefs)
            if len(pcm) == 0:
                continue
            if sr != target_rate:
                pcm = resample_audio(pcm, sr, target_rate)
            pieces.append(pcm)
            pieces.append(np.zeros(int(target_rate * 0.04), dtype=np.float32))
        if not pieces:
            return np.zeros(0, dtype=np.float32), target_rate
        return np.concatenate(pieces).astype(np.float32), target_rate

    def _use_elevenlabs(self, lang: str, prefs, override_voice: str | None = None) -> bool:
        if self.elevenlabs is None or not self.elevenlabs.available:
            return False
        norm_lang = resolve_language(lang)
        if override_voice and override_voice != "auto":
            return override_voice.startswith("elevenlabs:")
        pref_map = {
            "en": getattr(prefs, "voice_en", "auto"),
            "hi": getattr(prefs, "voice_hi", "auto"),
            "mr": getattr(prefs, "voice_mr", "auto"),
            "kn": getattr(prefs, "voice_kn", "auto"),
        }
        chosen = pref_map.get(norm_lang, "auto")
        return chosen == "auto" or chosen.startswith("elevenlabs:")

    async def speak(self, text_queue: asyncio.Queue, engine, lang: str, override_voice: str | None = None) -> None:
        """Pipelined speech synthesis + continuous playback.

        When ElevenLabs is configured and active, streams raw PCM chunks straight into the
        bounded playback queue for low time-to-first-audio. Falls back cleanly to local
        synthesis on API/network/quota failures without retry loops.
        """
        prefs = engine.prefs
        buf_size = int(getattr(self.cfg, "elevenlabs_buffer_size", 8)) if self.cfg is not None else 4
        pcm_queue: asyncio.Queue = asyncio.Queue(maxsize=max(2, buf_size))
        self.player.on_meter = lambda frame, rate: engine.audio(meter(frame, rate))
        fallback_allowed = getattr(self.cfg, "tts_fallback_provider", "local") != "none"

        async def fallback_local(text: str, seq: int) -> None:
            if not fallback_allowed:
                engine.send(
                    "assistant.error",
                    message=f"ElevenLabs speech unavailable for {LANGS.get(lang, lang)}. Answer is on screen.",
                )
                return
            if not self.local_loaded:
                await asyncio.to_thread(self._load_local_models)
            t0 = time.perf_counter()
            pcm, rate = await asyncio.to_thread(self.render_mixed, text, lang, prefs, override_voice)
            synth_ms = round((time.perf_counter() - t0) * 1000)
            if self.warning:
                engine.send("assistant.error", message=self.warning)
                self.warning = ""
            if len(pcm) > 0:
                dur_ms = round(len(pcm) * 1000.0 / max(1, rate))
                log.debug(
                    "tts_chunk_done seq=%d synth_ms=%d dur_ms=%d voice=%s qdepth=%d",
                    seq, synth_ms, dur_ms, self.selected, pcm_queue.qsize(),
                )
                await pcm_queue.put((pcm, rate, text, False))

        async def producer() -> None:
            seq = 0
            try:
                while (text := await text_queue.get()) is not None:
                    if not text.strip():
                        continue
                    seq += 1
                    t0 = time.perf_counter()
                    log.debug("tts_chunk_start seq=%d chars=%d lang=%s", seq, len(text), lang)
                    used_eleven = False
                    if self._use_elevenlabs(lang, prefs, override_voice=override_voice):
                        norm_lang = resolve_language(lang)
                        cleaned = spoken(text, norm_lang)
                        if not cleaned:
                            continue
                        speed = self._preferred_speed(norm_lang, prefs)
                        # Map UniVerse speed prefs (0.8..1.6) conservatively into ElevenLabs range (0.7..1.2)
                        el_speed = round(max(0.7, min(1.2, 1.0 + (speed - 1.0) * 0.45)), 2)
                        voice_override = (
                            resolve_voice_id(override_voice.split(":", 1)[1], self.cfg)
                            if (override_voice and override_voice.startswith("elevenlabs:"))
                            else None
                        )
                        emitted_any = False
                        try:
                            async for pcm, rate in self.elevenlabs.stream_pcm(
                                cleaned, norm_lang, speed=el_speed, voice_id_override=voice_override
                            ):
                                if not emitted_any:
                                    self.tts_ms = round((time.perf_counter() - t0) * 1000)
                                    self.selected = f"elevenlabs:{norm_lang}"
                                    self.selected_by_lang[norm_lang] = self.selected
                                    await pcm_queue.put((pcm, rate, text, False))
                                    emitted_any = True
                                else:
                                    await pcm_queue.put((pcm, rate, "", True))
                            used_eleven = emitted_any
                        except ElevenLabsError as exc:
                            log.warning("elevenlabs_fallback seq=%d lang=%s reason=%s", seq, norm_lang, exc)
                            if not emitted_any:
                                try:
                                    await fallback_local(text, seq)
                                    continue
                                except Exception:
                                    engine.send(
                                        "assistant.error",
                                        message=f"No working voice available for {LANGS.get(lang, lang)}. Answer is on screen.",
                                    )
                            else:
                                engine.send(
                                    "assistant.error",
                                    message="ElevenLabs stream interrupted; continuing with local fallback next.",
                                )
                        if used_eleven:
                            continue
                    try:
                        await fallback_local(text, seq)
                    except Exception:
                        log.warning("tts_chunk_failed seq=%d lang=%s", seq, lang)
                        engine.send(
                            "assistant.error",
                            message=f"No working voice available for {LANGS.get(lang, lang)}. Answer is on screen.",
                        )
            finally:
                # Cancellation can leave a full queue without a consumer.
                if not asyncio.current_task().cancelling():
                    await pcm_queue.put(None)

        def on_first_audio() -> None:
            self.latency = round((time.monotonic() - engine.started) * 1000)
            engine.set_state("speaking")
            engine.send(
                "speech.started",
                latencyMs=self.latency,
                ttsMs=self.tts_ms,
                voice=self.selected,
            )

        def on_text(spoken_text: str) -> None:
            self.recognition.spoken = spoken_text
            if hasattr(self.recognition, "duplex"):
                self.recognition.duplex.record_spoken(spoken_text)

        def on_finished() -> None:
            engine.send("speech.finished")

        prod_task = asyncio.create_task(producer())
        try:
            await self.player.play_stream(
                pcm_queue,
                volume=prefs.volume,
                device=prefs.output,
                on_first_audio=on_first_audio,
                on_finished=on_finished,
                on_text=on_text,
            )
        except asyncio.CancelledError:
            prod_task.cancel()
            await asyncio.gather(prod_task, return_exceptions=True)
            raise
        except Exception:
            engine.send("assistant.error", message="Speech output unavailable. The answer is on screen.")
            prod_task.cancel()
            await asyncio.gather(prod_task, return_exceptions=True)
            while await text_queue.get() is not None:
                pass
        finally:
            if not prod_task.done():
                prod_task.cancel()
                await asyncio.gather(prod_task, return_exceptions=True)

    async def preview_voice(self, voice_id: str, lang: str, engine) -> None:
        """Synthesize and play the standard comparison sentence for a specific voice."""
        sample = PREVIEW_SENTENCES.get(lang, PREVIEW_SENTENCES["en"])
        q: asyncio.Queue = asyncio.Queue(2)
        await q.put(sample)
        await q.put(None)
        await self.speak(q, engine, lang, override_voice=voice_id)
