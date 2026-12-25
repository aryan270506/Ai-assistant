"""16 kHz capture, DSP pipeline (HPF -> AEC -> NS -> Silero VAD -> SNR -> Speaker ID),
and multilingual Whisper transcription. No raw input audio leaves this device.
"""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
import logging
import math
import re
import threading
import time

log = logging.getLogger("universe.voice.recognition")

import numpy as np

from app.config import ROOT
from app.voice.dsp import (
    BLOCK,
    RATE,
    AcousticEchoCanceller,
    HighPassFilter,
    NoiseSuppressor,
)
from app.voice.duplex import DuplexTurnManager, _norm
from app.voice.speaker import SpeakerVerifier
from app.voice.vocabulary import transcription_prompt

INTERRUPT = re.compile(
    r"^(?:stop(?: speaking)?|wait|enough|cancel|hold on|be quiet|"
    r"रुको|बस करो|चुप हो जाओ|रुक जाओ|"
    r"थांब|बस कर|बोलणं थांबव|राहू दे|जरा थांब)(?:[\s,।.!?]+|$)",
    re.I,
)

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


@dataclass
class Utterance:
    conversation: str
    request: str
    started: float
    overlapping: bool
    awake: bool
    partial: str = ""
    interrupted: str = ""
    woke: bool = False
    finished: bool = False
    held: bool = False
    ignored: bool = False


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
        self.hold_ms = None
        self._last_result, self._result_time = "", 0.0
        self._last_wake = -100.0
        self.dropped_frames = 0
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
            "droppedFrames": self.dropped_frames,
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
            "holdMs": self.hold_ms,
            **self.duplex.status(),
        }

    def decode(self, samples: np.ndarray, language: str | None = None) -> tuple[str, str, float]:
        t0 = time.perf_counter()
        peak = float(np.max(np.abs(samples)))
        samples = samples * min(6.0, 0.85 / max(0.001, peak))
        prompt = transcription_prompt(language)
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
        # Only reject transcripts as self-echo while playback is active or just ended;
        # never silently drop normal user speech long after the speaker went silent.
        if not self.aec.is_playing_recent(window_s=3.5):
            return False
        if self.duplex.is_self_echo(text):
            return True
        if not self.aec.is_playing_recent(window_s=3.0) or not self.spoken:
            return False
        phrase = _norm(text)
        if not phrase:
            return False
        if INTERRUPT.match(phrase):
            return False
        spoken_norm = _norm(self.spoken)
        return f" {phrase} " in f" {spoken_norm} " or SequenceMatcher(None, phrase, spoken_norm).ratio() > 0.84

    async def capture_sample(self, seconds: float = 3.0) -> np.ndarray:
        """Record a short in-memory voice sample for owner enrollment/testing (never persisted raw)."""
        if self._enroll_event is not None:
            raise ValueError("Finish the current voice sample first.")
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
        from app.voice.dsp import resample_audio

        loop = asyncio.get_running_loop()
        queue = asyncio.Queue(maxsize=64)

        def push(block):
            if queue.full():
                self.dropped_frames += 1
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait(block)

        def make_callback(src_rate: int):
            def callback(data, *_):
                mono = data[:, 0].copy()
                if src_rate != RATE:
                    mono = resample_audio(mono, src_rate, RATE)
                    if len(mono) < BLOCK:
                        mono = np.pad(mono, (0, BLOCK - len(mono)))
                    elif len(mono) > BLOCK:
                        mono = mono[:BLOCK]
                loop.call_soon_threadsafe(push, mono)
            return callback

        # Try native device rate fallback on macOS to avoid CoreAudio AUHAL -10851 errors.
        candidates = [RATE]
        try:
            info = sd.query_devices(device, kind="input")
            native = int(round(float(info.get("default_samplerate", 0))))
            if native >= 8000 and native not in candidates:
                candidates.append(native)
        except Exception:
            pass
        for fallback in (48000, 44100):
            if fallback not in candidates:
                candidates.append(fallback)

        stream = None
        last_exc: Exception | None = None
        for dev in ([device] if device is None else [device, None]):
            for cand_rate in candidates:
                cand_block = max(1, int(round(BLOCK * cand_rate / RATE)))
                try:
                    stream = await asyncio.to_thread(
                        sd.InputStream,
                        samplerate=cand_rate,
                        blocksize=cand_block,
                        channels=1,
                        dtype="float32",
                        device=dev,
                        callback=make_callback(cand_rate),
                    )
                    log.info("mic_open rate=%d block=%d device=%s", cand_rate, cand_block, dev)
                    break
                except Exception as exc:
                    last_exc = exc
                    log.warning("mic_open_failed rate=%d device=%s err=%s", cand_rate, dev, type(exc).__name__)
            if stream is not None:
                break
        if stream is None:
            raise last_exc or RuntimeError("Microphone input unavailable")

        self.stream = stream
        try:
            await asyncio.to_thread(stream.start)
            while True:
                yield await asyncio.wait_for(queue.get(), timeout=3)
        finally:
            self.stream = None
            try:
                await asyncio.to_thread(stream.close)
            except Exception:
                pass

    async def _listen(self, engine, pending):
        """Always run DSP at capture cadence, even when Whisper is busy."""
        cfg = self.cfg
        pre_len = max(8, cfg.pre_buffer_ms // 32)
        pre = deque(maxlen=pre_len)
        frames, custom_frames = [], []
        quiet = voiced = blocks = zero_blocks = 0
        turn = None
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
                if not engine.busy and not engine.speech.player.playing:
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
                is_speech=(self.last_vad > 0.35 or pure_echo),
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

            if engine.paused or (turn and turn.conversation != engine.conversation):
                if turn is not None:
                    engine.speech.player.release(turn)
                pre.clear()
                frames.clear()
                custom_frames.clear()
                turn = None
                continue

            pre.append(clean)
            awake = engine.awake()
            if self.custom and not awake and not engine.busy:
                custom_frames.extend(clean)
                if len(custom_frames) < 1280:
                    continue
                chunk = (np.asarray(custom_frames[:1280]) * 32767).astype(np.int16)
                del custom_frames[:1280]
                scores = await asyncio.to_thread(self.custom.predict, chunk)
                self.last_wake_score = float(max(scores.values(), default=0.0))
                if self.last_wake_score < prefs.wake or time.monotonic() - self._last_wake < cfg.wake_cooldown:
                    continue
                self._last_wake = time.monotonic()
                engine.wake()
                awake = True
                custom_frames.clear()

            # A loud far end can coexist with a much quieter near end.
            playing = self.aec.is_playing_recent()
            floor = min(self.ns.noise_floor_rms, 0.020)
            talking = (
                not pure_echo and confidence >= (prefs.interrupt_sensitivity if playing else 0.42)
                and self.ns.last_clean_rms > max(0.003, floor * 1.35)
                and self.ns.snr_db >= (6.0 if playing else 4.0)
            )
            if turn is None:
                if not talking:
                    continue
                turn = Utterance(engine.conversation, engine.request, time.monotonic(),
                                 engine.busy, awake or (engine.busy and bool(engine.deadline)))
                frames.extend(pre)
                quiet = voiced = 0
                next_partial = 19 if turn.overlapping else 30
            else:
                frames.append(clean)

            quiet = 0 if talking else quiet + 1
            voiced += int(talking)
            # Do NOT freeze active playback on unverified raw VAD energy while
            # Whisper decodes: reverberant self-echo or room noise would cause
            # multi-second silence stalls. Keep full-duplex listening active and
            # interrupt immediately once speech/barge-in is confirmed.
            if voiced == 7 and talking and turn.awake and prefs.speaker_mode != "owner":
                engine.extend()
                if not engine.busy:
                    engine.set_state("listening")

            limit = self.duplex.adaptive_silence_ms(turn.partial, voiced, cfg.silence_ms, cfg.long_silence_ms)
            final = quiet * 32 >= limit or len(frames) >= 625
            minimum = max(4, cfg.min_speech_ms // 32)
            if turn.overlapping:
                minimum = min(minimum, 5)
            # Only spend CPU on partial Whisper decodes when interrupting active playback;
            # during normal listening, wait for final so the single decoder isn't delayed.
            partial = turn.overlapping and (
                (voiced >= next_partial and talking) or (quiet == 4 and voiced >= minimum)
            )
            if voiced >= minimum and (final or partial):
                if final:
                    turn.finished = True
                # One decoder. Skip redundant partials and bound audio retained under load.
                if final or pending.empty():
                    if pending.full():
                        skipped = pending.get_nowait()
                        engine.speech.player.release(skipped[0])
                        self.dropped_frames += 1
                    pending.put_nowait((turn, np.concatenate(frames), voiced, final))
                next_partial = voiced + (16 if turn.overlapping and not turn.interrupted else 38)
            if final:
                frames.clear()
                pre.clear()
                turn = None

    async def _interpret(self, engine, turn, samples, voiced, final):
        prefs = engine.prefs
        cfg = self.cfg

        def stale():
            return (not engine.prefs.mic or engine.prefs.speaker_mode != prefs.speaker_mode or engine.paused or turn.conversation != engine.conversation
                    or turn.request != engine.request)

        if stale() or (not final and turn.finished):
            engine.speech.player.release(turn)
            return
        if prefs.speaker_mode != "off":
            ok, score, status = await asyncio.to_thread(
                self.speaker.verify, samples, prefs.speaker_mode, prefs.speaker_threshold)
            if not ok:
                turn.ignored = True
                engine.speech.player.release(turn)
                self.last_interrupt_decision = "rejected"
                self.last_interrupt_reason = f"speaker_{status} ({score:.2f})"
                log.info("turn_ignored reason=%s mode=%s final=%s", self.last_interrupt_reason, prefs.speaker_mode, final)
                return
        if stale():
            engine.speech.player.release(turn)
            return
        if final and turn.awake and not engine.busy:
            engine.set_state("transcribing")
        hint = None
        if not prefs.detect:
            hint = "hi" if prefs.language == "hinglish" else prefs.language
        elif engine.language_override in ("mr", "hi"):
            hint = engine.language_override
        elif prefs.language in ("mr", "hi") and turn.awake:
            hint = prefs.language
        text, detected, score = await asyncio.to_thread(self.decode, samples, hint)
        if stale():
            return
        if self.repeated(text):
            engine.speech.player.release(turn)
            self.last_interrupt_decision, self.last_interrupt_reason = "rejected", "self_transcript"
            log.info("turn_ignored reason=self_transcript text=%r final=%s", text[:60], final)
            if final and not engine.busy:
                engine.ready()
            return

        wake = wake_command(text, cfg.wake_phrase)
        if final and not turn.awake and wake is None and detected != "en" and text:
            english, _, confidence = await asyncio.to_thread(self.decode, samples, "en")
            if stale():
                return
            if wake_command(english, cfg.wake_phrase) is not None:
                wake, score = wake_command(english, cfg.wake_phrase), confidence
        now = time.monotonic()
        if (not turn.awake and wake is not None and score >= min(prefs.wake, 0.4)
                and now - self._last_wake >= cfg.wake_cooldown):
            self._last_wake = now
            self.last_wake_score = score
            engine.wake()
            self.wake_ms = round((now - turn.started) * 1000)
            turn.awake = turn.woke = True

        query = wake if wake is not None else text
        intent, remainder = self.duplex.classify(query, assistant_speaking=turn.overlapping)
        if turn.overlapping:
            sleep_request = bool(re.fullmatch(r"stop listening[.?!]*", query, re.I))
            explicit = intent in ("interrupt_stop", "interrupt_pause")
            directed = (len(query.split()) >= 3 or query.endswith("?")
                        or re.match(r"^(?:no|actually|instead|sorry|why|how|what|नहीं|नाही|अरे|मला|मुझे|पण|लेकिन)(?:[ ,.!?।]|$)", query, re.I)
                        or intent in ("speed_command", "repeat_explain")
                        or self.speaker.last_status == "matched" and prefs.speaker_mode != "off")
            natural = (turn.awake and directed and prefs.allow_natural_interrupt and voiced >= (8 if final else 12)
                       and score >= (0.43 if final else 0.58) and intent not in ("none", "backchannel", "hesitation"))
            if intent == "backchannel" and wake is None:
                turn.ignored = True
                engine.speech.player.release(turn)
                self.last_interrupt_decision, self.last_interrupt_reason = "ignored", "backchannel"
                if final and not engine.busy:
                    engine.ready()
                return
            if not turn.interrupted:
                if (explicit and score >= 0.40) or (wake is not None and turn.awake) or natural:
                    turn.interrupted = intent if explicit else ("wake_phrase" if wake is not None else "natural_barge_in")
                    self.last_interrupt_decision, self.last_interrupt_reason = "accepted", turn.interrupted
                    self.duplex.interrupts_confirmed += 1
                    if engine.busy:
                        if intent == "interrupt_pause":
                            engine.pause_speech()
                        else:
                            engine.interrupt()
                    if turn.awake:
                        engine.extend()
                    engine.ready()
                    self.interrupt_ms = round((time.monotonic() - turn.started) * 1000)
                    self.duplex.last_barge_in_ms = self.interrupt_ms
                else:
                    engine.speech.player.release(turn)
                    if final:
                        self.last_interrupt_decision, self.last_interrupt_reason = "rejected", "not_confirmed_interrupt"
                        log.debug("interrupt_rejected reason=not_confirmed_interrupt query=%r", query[:60])
                        if not engine.busy:
                            engine.ready()
                    return
            if explicit and not sleep_request:
                query = remainder

        if not turn.awake:
            if final and text:
                log.info("turn_ignored reason=not_awake text=%r score=%.2f", text[:60], score)
            return
        if not final:
            # Stop playback on a partial but never execute a partial command.
            if query and query != turn.partial:
                turn.partial = query
                engine.send("transcript.partial", text=query)
            return

        if prefs.speaker_mode == "active" and (turn.woke or (query and score >= 0.60)):
            peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
            if peak < 0.99:
                await asyncio.to_thread(self.speaker.update_active, samples)
                if stale():
                    return
        if query and score < 0.32 and not turn.woke:
            from app.core.identity import clarify_prompt
            log.info("turn_clarify text=%r score=%.2f", query[:60], score)
            engine.submit("", notice=clarify_prompt(prefs.language))
        elif query and (query != self._last_result or now - self._result_time > 2):
            self._last_result, self._result_time = query, now
            log.info("turn_submit text=%r lang=%s score=%.2f woke=%s", query[:80], detected, score, turn.woke)
            engine.submit(query, detected=detected)
        elif turn.woke and not query:
            engine.submit("")
        else:
            if not query:
                log.info("turn_ignored reason=empty_transcript score=%.2f vad=%.2f snr=%.1f", score, self.last_vad, self.ns.snr_db)
            if not engine.busy:
                engine.ready()

    async def run(self, engine) -> None:
        await asyncio.to_thread(self.load)
        self._last_wake = -100.0
        self._last_result, self._result_time = "", 0.0
        pending = asyncio.Queue(maxsize=3)

        async def capture():
            await self._listen(engine, pending)
            await pending.put(None)

        async with asyncio.TaskGroup() as group:
            group.create_task(capture())
            while (item := await pending.get()) is not None:
                try:
                    await self._interpret(engine, *item)
                finally:
                    if item[-1]:
                        engine.speech.player.release(item[0])
