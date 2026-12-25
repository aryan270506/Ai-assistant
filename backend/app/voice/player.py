"""Single authoritative audio playback manager.

Guarantees only one assistant response plays at a time on a continuous output stream:
- High-quality polyphase resampling (native TTS sample rate preserved when supported)
- Leading/trailing silence trimming without clipping word edges
- Consistent perceived loudness (active-region RMS normalization)
- Soft-knee peak limiting and click-free Hann fades
- Pre-buffered bounded queue, instant cancellation, graceful device recovery
- Synchronized echo-reference feed for AEC and real speaker meter feed for the sphere
"""
from __future__ import annotations

import asyncio
import logging
import sys
import time
from typing import Callable

import numpy as np

from app.voice.dsp import normalize_and_limit, resample_audio, trim_silence

TARGET_STREAM_RATE = 24000
HOLD_TIMEOUT_S = 2.5
log = logging.getLogger("universe.voice.player")


class AudioPlayer:
    def __init__(
        self,
        on_reference: Callable[[np.ndarray, int], None] | None = None,
        on_meter: Callable[[np.ndarray, int], None] | None = None,
        on_state: Callable[[str], None] | None = None,
    ):
        self.on_reference = on_reference
        self.on_meter = on_meter
        self.on_state = on_state
        self.stream = None
        self.stream_rate = TARGET_STREAM_RATE
        self.stream_device = None
        self.playing = False
        self.underruns = 0
        self.last_error = ""
        self.queue_depth = 0
        self.last_gap_ms = 0.0
        self.max_gap_ms = 0.0
        self.stream_opens = 0
        self._lock = asyncio.Lock()
        self._generation = 0
        self._pending = None
        self._resume = asyncio.Event()
        self._resume.set()

    def hold(self, turn):
        """Preserve the playback cursor while a possible interruption is decoded."""
        if self.playing and self._pending is None:
            self._pending = turn
            self._resume.clear()
            log.debug("playback_hold gen=%d", self._generation)
            return True
        return False

    def release(self, turn=None):
        if turn is None or self._pending is turn:
            was_held = self._pending is not None
            self._pending = None
            self._resume.set()
            if was_held:
                log.debug("playback_release gen=%d", self._generation)

    def _close_stream(self) -> None:
        stream = self.stream
        self.stream = None
        if stream is not None:
            if getattr(stream, "active", True):
                try:
                    stream.abort()
                except Exception:
                    pass
            try:
                stream.close()
            except Exception:
                pass

    def _candidate_rates(self, requested: int, device: int | None) -> list[int]:
        import sounddevice as sd

        candidates: list[int] = []
        # Query device native rate first on macOS to avoid AUHAL -10851 / -50 mismatches.
        try:
            info = sd.query_devices(device, kind="output")
            native = int(round(float(info.get("default_samplerate", 0))))
            if native >= 8000:
                if sys.platform == "darwin":
                    candidates.append(native)
        except Exception:
            native = 0
        candidates.append(requested)
        if native >= 8000 and native not in candidates:
            candidates.append(native)
        for fallback in (48000, 44100, TARGET_STREAM_RATE):
            if fallback not in candidates:
                candidates.append(fallback)
        return candidates

    def _ensure_stream(self, rate: int, device: int | None):
        import sounddevice as sd

        if self.stream is not None and self.stream_device == device:
            if getattr(self.stream, "active", False):
                return self.stream
            try:
                self.stream.start()
                return self.stream
            except Exception:
                self._close_stream()

        self._close_stream()
        # Avoid forcing latency="low" on macOS CoreAudio (AUHAL err -50 / -10851).
        latency = None if sys.platform == "darwin" else "low"
        rates = self._candidate_rates(rate, device)
        devices_to_try = [device] if device is None else [device, None]
        last_exc: Exception | None = None
        for dev in devices_to_try:
            for cand_rate in rates:
                try:
                    kwargs = dict(samplerate=cand_rate, channels=1, dtype="float32", device=dev)
                    if latency is not None:
                        kwargs["latency"] = latency
                    stream = sd.OutputStream(**kwargs)
                    stream.start()
                    self.stream = stream
                    self.stream_rate = cand_rate
                    self.stream_device = dev
                    self.last_error = ""
                    self.stream_opens += 1
                    log.info("stream_open rate=%d device=%s opens=%d", cand_rate, dev, self.stream_opens)
                    return stream
                except Exception as exc:
                    last_exc = exc
                    log.warning("stream_open_failed rate=%d device=%s err=%s", cand_rate, dev, type(exc).__name__)
        self.last_error = f"Output unavailable ({type(last_exc).__name__ if last_exc else 'unknown'})"
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(self.last_error)

    def cancel(self) -> None:
        """Immediately invalidate any in-flight playback generation."""
        self.release()
        self._generation += 1
        self.playing = False
        self.queue_depth = 0
        self._close_stream()

    def close(self) -> None:
        self.cancel()

    def prepare_pcm(self, pcm: np.ndarray, src_rate: int, volume: float, dst_rate: int | None = None) -> tuple[np.ndarray, int]:
        """Trim silence, resample with polyphase filter, normalize loudness, limit peaks, fade edges."""
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32)
        if arr.size == 0:
            return arr, dst_rate or src_rate
        arr = trim_silence(arr, src_rate, threshold=0.008, pad_ms=28.0)
        if arr.size == 0:
            return arr, dst_rate or src_rate
        out_rate = dst_rate or src_rate
        if out_rate != src_rate:
            arr = resample_audio(arr, src_rate, out_rate)
        arr = normalize_and_limit(arr, out_rate, volume=volume, target_rms=0.145, peak_limit=0.92, fade_ms=5.0)
        return arr, out_rate

    def prepare_stream_chunk(self, pcm: np.ndarray, src_rate: int, volume: float, dst_rate: int | None = None) -> tuple[np.ndarray, int]:
        """Prepare a raw streaming PCM sub-chunk without trimming edges or pumping loudness."""
        arr = np.asarray(pcm, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32)
        if arr.size == 0:
            return arr, dst_rate or src_rate
        out_rate = dst_rate or src_rate
        if out_rate != src_rate:
            arr = resample_audio(arr, src_rate, out_rate)
        if volume <= 0:
            return np.zeros_like(arr), out_rate
        arr = np.clip(arr * float(np.clip(volume, 0.0, 1.0)), -0.92, 0.92).astype(np.float32)
        return arr, out_rate

    async def play_stream(
        self,
        pcm_queue: asyncio.Queue,
        volume: float,
        device: int | None,
        on_first_audio: Callable[[], None] | None = None,
        on_finished: Callable[[], None] | None = None,
        on_text: Callable[[str], None] | None = None,
    ) -> None:
        """Play pre-synthesized (pcm, rate, text) chunks sequentially on one continuous stream."""
        async with self._lock:
            gen = self._generation + 1
            self._generation = gen
            started = False
            last_write_end: float | None = None
            self.last_gap_ms = 0.0
            self.max_gap_ms = 0.0
            try:
                while gen == self._generation:
                    self.queue_depth = pcm_queue.qsize()
                    if started and pcm_queue.empty():
                        t_wait = time.monotonic()
                        item = await pcm_queue.get()
                        wait_ms = (time.monotonic() - t_wait) * 1000.0
                        if item is not None:
                            self.underruns += 1
                            log.warning(
                                "playback_underrun gen=%d wait_ms=%.1f", gen, wait_ms
                            )
                    else:
                        item = await pcm_queue.get()
                    self.queue_depth = pcm_queue.qsize()
                    if item is None:
                        break
                    if len(item) == 4:
                        pcm, src_rate, text, is_continuation = item
                    else:
                        pcm, src_rate, text = item
                        is_continuation = False
                    if gen != self._generation or pcm is None or len(pcm) == 0 or volume <= 0:
                        continue

                    target_rate = self.stream_rate if self.stream is not None and self.stream_device == device else TARGET_STREAM_RATE
                    prep_fn = self.prepare_stream_chunk if is_continuation else self.prepare_pcm
                    prepared, rate = await asyncio.to_thread(prep_fn, pcm, src_rate, volume, target_rate)
                    if gen != self._generation or len(prepared) == 0:
                        continue

                    try:
                        stream = await asyncio.to_thread(self._ensure_stream, rate, device)
                    except Exception:
                        # Retry once after resetting stream
                        self._close_stream()
                        stream = await asyncio.to_thread(self._ensure_stream, rate, device)

                    if self.stream_rate != rate:
                        prepared = await asyncio.to_thread(resample_audio, prepared, rate, self.stream_rate)
                        rate = self.stream_rate
                        if gen != self._generation or len(prepared) == 0:
                            continue

                    if not started:
                        started = True
                        self.playing = True
                        log.debug("playback_started gen=%d rate=%d qdepth=%d", gen, rate, pcm_queue.qsize())
                        if on_first_audio:
                            on_first_audio()

                    if on_text and text and not is_continuation:
                        on_text(text)

                    # Track inter-chunk playback gap (excluding first chunk)
                    now = time.monotonic()
                    if last_write_end is not None:
                        gap_ms = (now - last_write_end) * 1000.0
                        self.last_gap_ms = round(gap_ms, 1)
                        if gap_ms > self.max_gap_ms:
                            self.max_gap_ms = round(gap_ms, 1)
                        if gap_ms > 200.0:
                            log.warning("playback_gap gen=%d gap_ms=%.1f qdepth=%d", gen, gap_ms, pcm_queue.qsize())
                    log.debug(
                        "chunk_play_start gen=%d dur_ms=%.0f cont=%s qdepth=%d",
                        gen, len(prepared) * 1000.0 / rate, is_continuation, pcm_queue.qsize(),
                    )

                    # Stream in 20ms frames so cancellation, AEC reference, and sphere meter stay tight
                    step = max(256, rate // 50)
                    for i in range(0, len(prepared), step):
                        if not self._resume.is_set():
                            t_hold = time.monotonic()
                            try:
                                await asyncio.wait_for(self._resume.wait(), timeout=HOLD_TIMEOUT_S)
                            except TimeoutError:
                                log.warning("playback_hold_timeout gen=%d held_ms=%.0f", gen, (time.monotonic() - t_hold) * 1000.0)
                                self.release()
                            else:
                                log.debug("playback_resumed gen=%d held_ms=%.0f", gen, (time.monotonic() - t_hold) * 1000.0)
                        if gen != self._generation:
                            break
                        frame = prepared[i : i + step]
                        if self.on_reference is not None:
                            self.on_reference(frame, rate)
                        if self.on_meter is not None and len(frame) > 128:
                            self.on_meter(frame, rate)
                        write_task = asyncio.create_task(asyncio.to_thread(stream.write, frame))
                        try:
                            await asyncio.shield(write_task)
                        except asyncio.CancelledError:
                            await write_task
                            raise
                        except Exception as exc:
                            logging.warning("Audio write error (%s), recovering stream", type(exc).__name__)
                            self.underruns += 1
                            self._close_stream()
                            stream = await asyncio.to_thread(self._ensure_stream, rate, device)
                            await asyncio.to_thread(stream.write, frame)
                        last_write_end = time.monotonic()

                    # Brief natural inter-phrase gap (55ms of silence) ONLY between distinct sentences,
                    # never between continuation sub-chunks of the same streaming sentence.
                    if gen == self._generation and not pcm_queue.empty():
                        next_item = pcm_queue._queue[0]
                        next_is_cont = (
                            next_item is not None and len(next_item) == 4 and bool(next_item[3])
                        )
                        if next_item is not None and not next_is_cont:
                            gap = np.zeros(int(rate * 0.055), dtype=np.float32)
                            if self.on_reference:
                                self.on_reference(gap, rate)
                            await asyncio.to_thread(stream.write, gap)
                            last_write_end = time.monotonic()

                # Drain remaining items if cancelled
                while not pcm_queue.empty():
                    try:
                        pcm_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
            except asyncio.CancelledError:
                log.debug("playback_cancelled gen=%d", gen)
                self._close_stream()
                raise
            finally:
                self.playing = False
                self.queue_depth = 0
                if started:
                    log.debug(
                        "playback_finished gen=%d max_gap_ms=%.1f underruns=%d opens=%d",
                        gen, self.max_gap_ms, self.underruns, self.stream_opens,
                    )
                if started and on_finished:
                    on_finished()

