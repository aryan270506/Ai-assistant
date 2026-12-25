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
import time
from typing import Callable

import numpy as np

from app.voice.dsp import normalize_and_limit, resample_audio, trim_silence

TARGET_STREAM_RATE = 24000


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
        self._lock = asyncio.Lock()
        self._generation = 0

    def _close_stream(self) -> None:
        stream = self.stream
        self.stream = None
        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _ensure_stream(self, rate: int, device: int | None):
        import sounddevice as sd

        if self.stream is not None and self.stream_rate == rate and self.stream_device == device:
            if getattr(self.stream, "active", False):
                return self.stream
            try:
                self.stream.start()
                return self.stream
            except Exception:
                self._close_stream()

        self._close_stream()
        try:
            stream = sd.OutputStream(
                samplerate=rate,
                channels=1,
                dtype="float32",
                device=device,
                latency="low",
            )
            stream.start()
            self.stream = stream
            self.stream_rate = rate
            self.stream_device = device
            self.last_error = ""
            return stream
        except Exception as exc:
            # Graceful fallback to default output device rate if custom device/rate failed
            self.last_error = f"Output open failed ({type(exc).__name__})"
            if rate != TARGET_STREAM_RATE:
                try:
                    stream = sd.OutputStream(
                        samplerate=TARGET_STREAM_RATE,
                        channels=1,
                        dtype="float32",
                        device=device,
                        latency="low",
                    )
                    stream.start()
                    self.stream = stream
                    self.stream_rate = TARGET_STREAM_RATE
                    self.stream_device = device
                    self.last_error = ""
                    return stream
                except Exception as exc2:
                    self.last_error = f"Output unavailable ({type(exc2).__name__})"
            raise

    def cancel(self) -> None:
        """Immediately invalidate any in-flight playback generation."""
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
            try:
                while gen == self._generation:
                    self.queue_depth = pcm_queue.qsize()
                    item = await pcm_queue.get()
                    self.queue_depth = pcm_queue.qsize()
                    if item is None:
                        break
                    pcm, src_rate, text = item
                    if gen != self._generation or pcm is None or len(pcm) == 0 or volume <= 0:
                        continue

                    target_rate = self.stream_rate if self.stream is not None and self.stream_device == device else TARGET_STREAM_RATE
                    prepared, rate = await asyncio.to_thread(self.prepare_pcm, pcm, src_rate, volume, target_rate)
                    if gen != self._generation or len(prepared) == 0:
                        continue

                    try:
                        stream = await asyncio.to_thread(self._ensure_stream, rate, device)
                    except Exception:
                        # Retry once after resetting stream
                        self._close_stream()
                        stream = await asyncio.to_thread(self._ensure_stream, rate, device)

                    if not started:
                        started = True
                        self.playing = True
                        if on_first_audio:
                            on_first_audio()

                    if on_text and text:
                        on_text(text)

                    # Stream in 40ms frames so cancellation, AEC reference, and sphere meter stay tight
                    step = max(256, rate // 25)
                    for i in range(0, len(prepared), step):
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

                    # Brief natural inter-phrase gap (55ms of silence) without closing stream
                    if gen == self._generation and not pcm_queue.empty():
                        gap = np.zeros(int(rate * 0.055), dtype=np.float32)
                        await asyncio.to_thread(stream.write, gap)

                # Drain remaining items if cancelled
                while not pcm_queue.empty():
                    try:
                        pcm_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
            except asyncio.CancelledError:
                self._close_stream()
                raise
            finally:
                self.playing = False
                self.queue_depth = 0
                if started and on_finished:
                    on_finished()

