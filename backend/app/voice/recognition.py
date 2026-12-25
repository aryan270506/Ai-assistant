"""16 kHz capture, DSP pipeline (HPF -> AEC -> NS -> Silero VAD -> SNR -> Speaker ID),
and multilingual Whisper transcription. No raw input audio leaves this device.
"""
from __future__ import annotations

import asyncio
from collections import deque
from difflib import SequenceMatcher
import logging
import math
import re
import threading
import time

import numpy as np

from app.config import ROOT
from app.voice.dsp import (
    BLOCK,
    RATE,
    AcousticEchoCanceller,
    HighPassFilter,
    NoiseSuppressor,
)
from app.voice.duplex import DuplexTurnManager
from app.voice.speaker import SpeakerVerifier

INTERRUPT = re.compile(
    r"^(?:stop(?: speaking)?|wait|enough|cancel|hold on|be quiet|"
    r"रुको|बस करो|चुप हो जाओ|रुक जाओ|"
    r"थांब|बस कर|बोलणं थांबव|राहू दे|जरा थांब)(?:[\s,।.!?]+|$)",
    re.I,
)

# Domain/language prompt gently guides Whisper on proper nouns and Devanagari script
_PROMPTS = {
    "mr": "नमस्कार, मी युनिव्हर्स आहे. आर्यन अशोक भोगे. पुणे, कोल्हापूर, वर्धा, मराठी.",
    "hi": "नमस्ते, मैं यूनिवर्स हूँ। आर्यन अशोक भोगे। हिंदी।",
    "en": "Hello UniVerse. Aryan Ashok Bhoge, Sanjay Ghodawat University, SkillSetu, Raspberry Pi, Gemini, Groq.",
}


def meter(samples: np.ndarray, rate: int, gain: float = 1.0) -> dict:
    signal = np.asarray(samples, dtype=np.float32) * gain
    rms = float(np.sqrt(np.mean(signal ** 2))) if signal.size else 0.0
    if signal.size < 4:
        return {"energy": 0.0, "bands": [0.0] * 8}
    bins = np.abs(np.fft.rfft(signal * np.hanning(len(signal)))) / len(signal)
    edges = np.round(np.geomspace(65, min(rate / 2, 7900), 9) * len(signal) / rate).astype(int)
    levels = [
        round(float(1 - math.exp(-30 * bins[a:b].max(initial=0))), 3)
        for a, b in zip(edges, edges[1:])
    ]
    return {"energy": round(1 - math.exp(-max(0, rms - 0.007) * 12), 3), "bands": levels}


def wake_command(text: str, phrase: str = "hello universe") -> str | None:
    words = r"[\s,!.?।-]*".join(map(re.escape, phrase.split()))
    if phrase.lower() == "hello universe":
        words = r"(?:hello+|hey|hellow|हेलो|हॅलो|हैलो)[\s,!.?।-]*(?:uni[\s-]*verse|yuni[\s-]*verse|यूनिवर्स|युनिव्हर्स|युनिवर्स)"
    match = re.match(r"^\W*(?:" + words + r")(?!\w)[\s,!.?।:-]*", text, re.I)
    return text[match.end():].strip() if match else None


class Detector:
    """Stateful interface for the Silero v6 ONNX asset shipped in faster-whisper."""

    def __init__(self):
        from faster_whisper.vad import get_vad_model
        self.session = get_vad_model().session
        self.h = self.c = np.zeros((1, 1, 128), np.float32)
        self.previous = np.zeros(64, np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        window = np.concatenate((self.previous, frame))[None, :]
        self.previous = frame[-64:]
        out, self.h, self.c = self.session.run(None, {"input": window, "h": self.h, "c": self.c})
        return float(out.flat[0])


class Recognition:
    def __init__(self, config):
        self.cfg = config
        self.model = self.custom = None
        self.model_name = ""
        self.lock = threading.Lock()
        self.hpf = HighPassFilter(cutoff_hz=80.0, rate=RATE)
        self.aec = AcousticEchoCanceller(rate=RATE, block_size=BLOCK)
        self.ns = NoiseSuppressor(block_size=BLOCK, rate=RATE)
        self.speaker = SpeakerVerifier(
            data_dir=config.data_dir,
            model_path=ROOT / config.speaker_model_path if config.speaker_model_path else None,
        )
        self.duplex = DuplexTurnManager()
        self.spoken = ""
        self.stream = None
        self.vad = None
        # Enrolment capture hook (when owner is registering voice samples in Settings)
        self._enroll_buffer: list[np.ndarray] | None = None
        self._enroll_event: asyncio.Event | None = None
        # Telemetry / diagnostics
        self.stt_ms: int | None = None
        self.wake_ms: int | None = None
        self.interrupt_ms: int | None = None
        self.last_vad = 0.0
        self.last_lang = config.default_language
        self.last_wake_score = 0.0
        self.last_interrupt_decision = "none"
        self.last_interrupt_reason = ""
        self.last_stt_conf = 0.0

    def load(self) -> None:
        from faster_whisper import WhisperModel
        model_path = self.cfg.resolved_whisper_path()
        threads = 2 if self.cfg.device_profile == "raspberry_pi" else 4
        with self.lock:
            if self.model is None:
                self.model = WhisperModel(
                    str(model_path),
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=threads,
                    local_files_only=True,
                )
                self.model_name = model_path.name
            if self.cfg.wake_word_model_path and self.custom is None:
                from openwakeword.model import Model
                self.custom = Model(
                    wakeword_models=[str(ROOT / self.cfg.wake_word_model_path)],
                    inference_framework="onnx",
                    melspec_model_path=str(ROOT / "models/melspectrogram.onnx"),
                    embedding_model_path=str(ROOT / "models/embedding_model.onnx"),
                )
            self.vad = Detector()

    def calibrate_noise(self) -> None:
        self.ns.start_calibration()

    def diagnostics(self) -> dict:
        return {
            "rawRms": round(self.ns.last_raw_rms, 4),
            "cleanRms": round(self.ns.last_clean_rms, 4),
            "noiseDb": self.ns.noise_db,
            "snrDb": self.ns.snr_db,
            "calibrated": self.ns.calibrated,
            "vad": round(self.last_vad, 3),
            "aecActive": self.aec.echo_active,
            "doubleTalk": self.aec.double_talk,
            "echoCorr": self.aec.last_corr,
            "echoDelayMs": self.aec.estimated_delay_ms,
            "speakerScore": self.speaker.last_score,
            "speakerStatus": self.speaker.last_status,
            "speakerEnrolled": self.speaker.enrolled,
            "activeSpeakerLocked": self.speaker.active_embedding is not None,
            "wakeScore": round(self.last_wake_score, 3),
            "detectedLang": self.last_lang,
            "sttModel": self.model_name or "unloaded",
            "sttMs": self.stt_ms,
            "sttConf": round(self.last_stt_conf, 3),
            "sampleRate": RATE,
            "interruptDecision": self.last_interrupt_decision,
            "interruptReason": self.last_interrupt_reason,
            "interruptMs": self.interrupt_ms,
            **self.duplex.status(),
        }

    def decode(self, samples: np.ndarray, language: str | None = None) -> tuple[str, str, float]:
        t0 = time.perf_counter()
        peak = float(np.max(np.abs(samples)))
        samples = samples * min(6.0, 0.85 / max(0.001, peak))
        prompt = _PROMPTS.get(language or "", _PROMPTS["mr"] + " " + _PROMPTS["en"])
        with self.lock:
            segments, info = self.model.transcribe(
                samples,
                task="transcribe",  # Never translate Marathi/Hindi to English
                beam_size=1,
                language=language,
                initial_prompt=prompt,
                condition_on_previous_text=False,
                temperature=0.0,
                without_timestamps=True,
                repetition_penalty=1.08,
                no_speech_threshold=0.55,
            )
            parts = [s for s in segments if s.no_speech_prob < 0.75 and s.avg_logprob > -1.35]
        self.stt_ms = round((time.perf_counter() - t0) * 1000)
        text = " ".join(s.text.strip() for s in parts).strip()
        conf = min((math.exp(s.avg_logprob) for s in parts), default=0.0)
        self.last_lang = info.language or (language or "en")
        self.last_stt_conf = conf
        return text, self.last_lang, conf

    def playback(self, frame: np.ndarray, rate: int) -> None:
        self.aec.feed_reference(frame, rate)

    def echo(self, frame: np.ndarray) -> bool:
        """Backwards-compatible check whether frame is strongly correlated with playback."""
        _, is_pure_echo = self.aec.process(frame, enabled=True)
        return is_pure_echo

    def repeated(self, text: str) -> bool:
        if not self.aec.is_playing_recent(window_s=3.5) and not self.duplex.spoken_history:
            return False
        if self.duplex.is_self_echo(text):
            return True
        if not self.aec.is_playing_recent(window_s=3.0) or not self.spoken:
            return False
        phrase = re.sub(r"\W+", " ", text.lower()).strip()
        if not phrase:
            return False
        if INTERRUPT.match(phrase):
            return False
        spoken_norm = re.sub(r"\W+", " ", self.spoken.lower()).strip()
        return phrase in spoken_norm or SequenceMatcher(None, phrase, spoken_norm).ratio() > 0.65

    async def capture_sample(self, seconds: float = 3.0) -> np.ndarray:
        """Record a short in-memory voice sample for owner enrollment/testing (never persisted raw)."""
        target_blocks = max(12, int((seconds * RATE) / BLOCK))
        self._enroll_buffer = []
        self._enroll_event = asyncio.Event()
        try:
            await asyncio.wait_for(self._enroll_event.wait(), timeout=seconds + 5.0)
            if not self._enroll_buffer:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self._enroll_buffer[:target_blocks]).astype(np.float32)
        finally:
            self._enroll_buffer = None
            self._enroll_event = None

    async def frames(self, device):
        import sounddevice as sd
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue(maxsize=64)

        def push(block):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait(block)

        def callback(data, *_):
            loop.call_soon_threadsafe(push, data[:, 0].copy())

        stream = await asyncio.to_thread(
            sd.InputStream,
            samplerate=RATE,
            blocksize=BLOCK,
            channels=1,
            dtype="float32",
            device=device,
            callback=callback,
        )
        self.stream = stream
        try:
            await asyncio.to_thread(stream.start)
            while True:
                yield await asyncio.wait_for(queue.get(), timeout=3)
        finally:
            self.stream = None
            await asyncio.to_thread(stream.close)

    async def run(self, engine) -> None:
        await asyncio.to_thread(self.load)
        cfg = self.cfg
        pre_len = max(8, int(cfg.pre_buffer_ms / 32))
        min_voiced_blocks = max(4, int(cfg.min_speech_ms / 32))
        pre: deque[np.ndarray] = deque(maxlen=pre_len)
        utterance: list[np.ndarray] = []
        custom_frames: list[float] = []
        quiet = voiced = blocks = 0
        busy_voiced = 0
        zero_blocks = 0
        next_partial = 44
        last_wake = -100.0
        last_result, result_time = "", 0.0
        custom_woke = False
        last_partial = ""
        self.hpf.reset()
        self.ns.start_calibration()

        async for raw_frame in self.frames(engine.prefs.input):
            prefs = engine.prefs
            if not prefs.mic:
                return
            blocks += 1
            if blocks == 1:
                engine.mic_live = True
                engine.mic_error = ""
                engine.ready()
                engine.send("assistant.ready", **engine.snapshot())

            # Detect macOS TCC / muted microphone returning exact digital zeros
            if float(np.max(np.abs(raw_frame))) == 0.0:
                zero_blocks += 1
                if zero_blocks == 94 and not engine.mic_error:  # ~3s of pure zeros
                    engine.mic_error = (
                        "Microphone is returning digital silence. Check macOS Privacy & Security → "
                        "Microphone permission for the terminal/app running UniVerse."
                    )
                    engine.send("assistant.ready", **engine.snapshot())
            else:
                if zero_blocks >= 94 and engine.mic_error:
                    engine.mic_error = ""
                    engine.send("assistant.ready", **engine.snapshot())
                zero_blocks = 0

            # Step 1: High-pass filter + sensitivity gain
            hp = self.hpf.process(raw_frame)
            gained = np.clip(hp * prefs.sensitivity, -1.0, 1.0)

            # Capture hook for owner enrollment/testing (uses clean HPF-filtered voice)
            if self._enroll_buffer is not None and self._enroll_event is not None:
                self._enroll_buffer.append(gained.copy())
                if len(self._enroll_buffer) >= 94:  # ~3s
                    self._enroll_event.set()
                continue

            # Step 2: Acoustic Echo Cancellation (synchronized with AudioPlayer reference)
            aec_frame, pure_echo = self.aec.process(gained, enabled=prefs.echo_cancellation)

            # Step 3: Adaptive Noise Suppression + SNR estimation (freeze noise floor during speech)
            clean = self.ns.process(
                aec_frame,
                enabled=prefs.noise_suppression,
                is_speech=(voiced > 0 or self.last_vad > 0.35),
            )

            # Step 4: Silero VAD v6
            confidence = await asyncio.to_thread(self.vad, clean)
            self.last_vad = confidence

            # Live sphere level uses CLEANED audio only (ignores steady fan/background hum!)
            if blocks % 2 == 0 and engine.state == "listening":
                engine.audio(meter(clean, RATE, 1.0))

            # Push live diagnostics when developer panel diagnostics enabled
            if prefs.diagnostics and blocks % 6 == 0:
                engine.send("audio.diagnostics", **engine.diagnostics_snapshot())

            if engine.paused:
                pre.clear()
                utterance.clear()
                quiet = voiced = busy_voiced = 0
                custom_frames.clear()
                custom_woke = False
                next_partial = 44
                continue

            pre.append(clean)
            awake = engine.awake()

            if self.custom and not awake:
                custom_frames.extend(clean)
                if len(custom_frames) >= 1280:
                    chunk = (np.asarray(custom_frames[:1280]) * 32767).astype(np.int16)
                    del custom_frames[:1280]
                    scores = await asyncio.to_thread(self.custom.predict, chunk)
                    top_score = float(max(scores.values(), default=0.0))
                    self.last_wake_score = top_score
                    if top_score >= prefs.wake and time.monotonic() - last_wake > cfg.wake_cooldown:
                        last_wake = time.monotonic()
                        engine.wake()
                        custom_woke = True
                    else:
                        continue
                else:
                    continue

            # Adaptive VAD + SNR speech gate (blocks steady fan/AC/keyboard noise)
            rms_sq = float(np.mean(clean ** 2))
            min_snr = 10.0 if engine.busy else 4.0
            vad_thresh = prefs.interrupt_sensitivity if engine.busy else 0.42
            floor_cap = min(self.ns.noise_floor_rms, 0.020)
            talking = (
                not pure_echo
                and confidence >= vad_thresh
                and rms_sq > max(0.000012, (floor_cap * 1.4) ** 2)
                and self.ns.snr_db >= min_snr
            )

            if engine.busy:
                busy_voiced = busy_voiced + 1 if talking else max(0, busy_voiced - 1)
                if not utterance:
                    if not talking:
                        if pure_echo:
                            self.last_interrupt_decision = "rejected"
                            self.last_interrupt_reason = "echo"
                        continue
                    utterance.extend(pre)
                else:
                    utterance.append(clean)
            else:
                busy_voiced = 0
                if not utterance:
                    if not talking:
                        continue
                    utterance.extend(pre)
                else:
                    utterance.append(clean)

            quiet = 0 if talking else quiet + 1
            voiced += int(talking)

            if voiced == 8 and talking and awake and not engine.busy:
                engine.extend()
                engine.set_state("listening")

            silence_limit = self.duplex.adaptive_silence_ms(
                last_partial, voiced, cfg.silence_ms, cfg.long_silence_ms
            )
            done = quiet * 32 >= silence_limit or len(utterance) >= 625
            # Faster streaming barge-in check (~450ms) while UniVerse is speaking
            partial_step = 18 if engine.busy else 65
            partial = len(utterance) >= next_partial and not done and voiced >= min_voiced_blocks
            if partial and quiet > 3 and (awake or voiced < 20):
                partial = False
            if not done and not partial:
                continue
            next_partial += partial_step

            if voiced >= min_voiced_blocks:
                samples = np.concatenate(utterance)
                # Step 5: Speaker Verification (owner-only or active-speaker mode)
                spk_ok, spk_score, spk_status = True, 0.0, "disabled"
                if prefs.speaker_mode != "off" and done:
                    spk_ok, spk_score, spk_status = await asyncio.to_thread(
                        self.speaker.verify, samples, prefs.speaker_mode, prefs.speaker_threshold
                    )
                    if not spk_ok:
                        if engine.busy:
                            self.last_interrupt_decision = "rejected"
                            self.last_interrupt_reason = f"speaker_{spk_status} ({spk_score:.2f})"
                        utterance.clear()
                        pre.clear()
                        quiet = voiced = busy_voiced = 0
                        next_partial = 44
                        continue

                if done and awake and not engine.busy:
                    engine.set_state("transcribing")

                # Prioritize user's explicit Marathi/Hindi preference instead of blind auto-detect
                if not prefs.detect:
                    lang_hint = "hi" if prefs.language == "hinglish" else prefs.language
                elif engine.language_override in ("mr", "hi"):
                    lang_hint = engine.language_override
                elif prefs.language in ("mr", "hi") and awake:
                    lang_hint = prefs.language
                else:
                    lang_hint = None

                text, detected, score = await asyncio.to_thread(self.decode, samples, lang_hint)
                now = time.monotonic()

                # Reject self-echo transcriptions
                if self.repeated(text):
                    if engine.busy:
                        self.last_interrupt_decision = "rejected"
                        self.last_interrupt_reason = "self_transcript"
                    text = ""

                # Step 6: Full-duplex intelligent interruption & backchannel handling while speaking
                if engine.busy:
                    t_int = time.perf_counter()
                    intent, remainder = self.duplex.classify(text, assistant_speaking=True) if text else ("none", "")
                    wake = wake_command(text, cfg.wake_phrase) if text else None
                    sustained_ms = busy_voiced * 32
                    enough_sustained = sustained_ms >= 480

                    # Ignore natural backchannels ("yeah", "okay", "mm-hmm", "हो", "अच्छा") while speaking
                    if intent == "backchannel":
                        self.last_interrupt_decision = "ignored"
                        self.last_interrupt_reason = "backchannel"
                        if done:
                            utterance.clear()
                            pre.clear()
                            quiet = voiced = busy_voiced = 0
                            next_partial = 44
                        continue

                    if score >= 0.55 and (intent in ("interrupt_stop", "interrupt_pause") or wake is not None) and (not pure_echo):
                        self.last_interrupt_decision = "accepted"
                        self.last_interrupt_reason = intent if intent in ("interrupt_stop", "interrupt_pause") else "wake_phrase"
                        self.duplex.interrupts_confirmed += 1
                        follow = wake if wake is not None else remainder
                        if intent == "interrupt_pause":
                            engine.pause_speech()
                        else:
                            engine.interrupt()
                        self.interrupt_ms = round((time.perf_counter() - t_int) * 1000)
                        self.duplex.last_barge_in_ms = self.interrupt_ms
                        if follow and awake:
                            engine.submit(follow, detected=detected)
                        else:
                            engine.ready()
                        utterance.clear()
                        pre.clear()
                        quiet = voiced = busy_voiced = 0
                        next_partial = 44
                    elif prefs.allow_natural_interrupt and enough_sustained and score >= 0.72 and spk_ok and text and not pure_echo:
                        self.last_interrupt_decision = "accepted"
                        self.last_interrupt_reason = "natural_barge_in"
                        self.duplex.interrupts_confirmed += 1
                        engine.interrupt()
                        self.interrupt_ms = round((time.perf_counter() - t_int) * 1000)
                        self.duplex.last_barge_in_ms = self.interrupt_ms
                        engine.submit(text, detected=detected)
                        utterance.clear()
                        pre.clear()
                        quiet = voiced = busy_voiced = 0
                        next_partial = 44
                    elif done:
                        self.last_interrupt_decision = "rejected"
                        self.last_interrupt_reason = "not_confirmed_interrupt"
                        utterance.clear()
                        pre.clear()
                        quiet = voiced = busy_voiced = 0
                        next_partial = 44
                    continue

                command = wake_command(text, cfg.wake_phrase)
                if not awake and command is None and detected != "en" and text:
                    en_text, _, en_score = await asyncio.to_thread(self.decode, samples, "en")
                    en_cmd = wake_command(en_text, cfg.wake_phrase)
                    if en_cmd is not None:
                        command, score = en_cmd, en_score

                # Allow literal wake phrase match even on modest laptop-mic Whisper confidence
                wake_thresh = min(prefs.wake, 0.40) if command is not None else prefs.wake
                if not awake and text:
                    logging.getLogger("universe.voice").info(
                        "wake_check text=%r lang=%s conf=%.2f snr=%.1f floor=%.4f matched=%s",
                        text, detected, score, self.ns.snr_db, self.ns.noise_floor_rms, command is not None,
                    )
                if not awake and command is not None and score >= wake_thresh and now - last_wake >= cfg.wake_cooldown:
                    t_wake = time.perf_counter()
                    last_wake = now
                    self.last_wake_score = score
                    engine.wake()
                    self.wake_ms = round((time.perf_counter() - t_wake) * 1000)
                    # Lock active speaker on wake word in Mode B
                    if prefs.speaker_mode == "active":
                        await asyncio.to_thread(self.speaker.update_active, samples)
                    custom_woke = awake = True

                if awake:
                    query = command if command is not None else text
                    if not done and query and query != last_partial:
                        last_partial = query
                        engine.send("transcript.partial", text=query)
                    if done:
                        # Update active speaker embedding cleanly when user speaks naturally
                        if prefs.speaker_mode == "active" and query and score >= 0.60:
                            await asyncio.to_thread(self.speaker.update_active, samples)
                        if not query and score < 0.35 and voiced >= 12 and not self.aec.is_playing_recent():
                            # Low-confidence unclear speech -> ask politely instead of hallucinating
                            from app.core.identity import clarify_prompt
                            engine.submit("", notice=clarify_prompt(prefs.language))
                        elif query and score < 0.32 and not custom_woke:
                            from app.core.identity import clarify_prompt
                            engine.submit("", notice=clarify_prompt(prefs.language))
                        elif query and (query != last_result or now - result_time > 2.0):
                            last_result, result_time = query, now
                            engine.submit(query, detected=detected)
                        elif custom_woke:
                            engine.submit("")
                        elif not engine.busy:
                            engine.ready()
            if done:
                pre.clear()
                last_partial = ""
                utterance.clear()
                custom_frames.clear()
                quiet = voiced = busy_voiced = 0
                custom_woke = False
                next_partial = 44
