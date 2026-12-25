"""Real-time DSP pipeline: high-pass filter, adaptive noise suppression,
NLMS acoustic echo cancellation, resampling, loudness normalization, and limiting.
"""
from __future__ import annotations

from collections import deque
from math import gcd
import time

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

RATE = 16000
BLOCK = 512


def resample_audio(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """High-quality polyphase resampling returning float32."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or src_rate == dst_rate:
        return arr
    g = gcd(int(src_rate), int(dst_rate))
    up = int(dst_rate) // g
    down = int(src_rate) // g
    # Keep polyphase factors bounded for very unusual ratios
    if up > 512 or down > 512:
        new_len = max(1, int(round(arr.size * dst_rate / src_rate)))
        idx = np.linspace(0, arr.size - 1, new_len)
        return np.interp(idx, np.arange(arr.size), arr).astype(np.float32)
    return resample_poly(arr, up, down).astype(np.float32)


def trim_silence(pcm: np.ndarray, rate: int, threshold: float = 0.008, pad_ms: float = 25.0) -> np.ndarray:
    """Remove excessive leading/trailing silence while protecting word edges."""
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.size == 0:
        return arr
    active = np.flatnonzero(np.abs(arr) > threshold)
    if active.size == 0:
        return arr[:0]
    pad = int(rate * pad_ms / 1000.0)
    start = max(0, int(active[0]) - pad)
    end = min(arr.size, int(active[-1]) + pad + 1)
    return arr[start:end]


def normalize_and_limit(
    pcm: np.ndarray,
    rate: int,
    volume: float = 1.0,
    target_rms: float = 0.14,
    peak_limit: float = 0.92,
    fade_ms: float = 5.0,
) -> np.ndarray:
    """Consistent perceived loudness, soft peak limiting, and click-free fades."""
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.size == 0:
        return arr
    if volume <= 0:
        return np.zeros_like(arr)

    # Remove DC offset
    arr = arr - float(np.mean(arr))

    # Active-region RMS (ignore quiet tails so pauses don't skew loudness)
    energy_mask = np.abs(arr) > 0.015
    rms = float(np.sqrt(np.mean(arr[energy_mask] ** 2))) if np.any(energy_mask) else float(np.sqrt(np.mean(arr ** 2)))
    if rms > 1e-4:
        gain = min(4.0, target_rms / rms)
        arr = arr * gain

    arr = arr * float(np.clip(volume, 0.0, 1.0))

    # Soft-knee limiter above peak_limit * 0.85 to avoid hard digital clipping
    knee = peak_limit * 0.85
    abs_arr = np.abs(arr)
    over = abs_arr > knee
    if np.any(over):
        headroom = max(0.01, peak_limit - knee)
        arr = np.where(
            over,
            np.sign(arr) * (knee + headroom * np.tanh((abs_arr - knee) / headroom)),
            arr,
        ).astype(np.float32)

    arr = np.clip(arr, -peak_limit, peak_limit).astype(np.float32)

    # Hann fade-in / fade-out to eliminate inter-chunk clicks
    fade_len = min(arr.size // 4, max(4, int(rate * fade_ms / 1000.0)))
    if fade_len > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
        arr[:fade_len] *= ramp
        arr[-fade_len:] *= ramp[::-1]

    return arr


class HighPassFilter:
    """Stateful 2nd-order Butterworth high-pass filter (80 Hz removes fan/AC rumble)."""

    def __init__(self, cutoff_hz: float = 80.0, rate: int = RATE):
        self.sos = butter(2, cutoff_hz, btype="highpass", fs=rate, output="sos").astype(np.float64)
        self.zi = sosfilt_zi(self.sos) * 0.0

    def process(self, frame: np.ndarray) -> np.ndarray:
        out, self.zi = sosfilt(self.sos, np.asarray(frame, dtype=np.float64), zi=self.zi)
        return out.astype(np.float32)

    def reset(self) -> None:
        self.zi = sosfilt_zi(self.sos) * 0.0


class NoiseSuppressor:
    """Adaptive noise floor estimation and COLA overlap-add Wiener denoiser.

    Uses a 50% overlap-add sqrt(Hann) window so speech passes with flat unity gain and
    zero AM modulation/buzzing. Calibrates only on confirmed non-speech frames and clamps
    the noise floor so user speech can never poison the gate.
    """

    def __init__(self, block_size: int = BLOCK, rate: int = RATE, calibration_blocks: int = 94):
        self.block_size = block_size
        self.hop = block_size // 2
        self.rate = rate
        self.n_fft = block_size
        # sqrt(Hann) analysis/synthesis pair satisfies COLA exactly at 50% overlap
        hann = np.hanning(block_size).astype(np.float32)
        self.window = np.sqrt(np.maximum(hann, 1e-6))
        self.calibration_target = calibration_blocks  # ~3s at 32ms/block
        self.calibrated_blocks = 0
        self.noise_psd = np.full(block_size // 2 + 1, 1e-6, dtype=np.float32)
        self.prev_gain = np.ones(block_size // 2 + 1, dtype=np.float32)
        self.noise_floor_rms = 0.003
        self.snr_db = 0.0
        self.noise_db = -50.0
        self.last_raw_rms = 0.0
        self.last_clean_rms = 0.0
        self._calibration_samples: list[np.ndarray] = []
        self._in_tail = np.zeros(self.hop, dtype=np.float32)
        self._ola_buf = np.zeros(self.hop, dtype=np.float32)

    @property
    def calibrated(self) -> bool:
        return self.calibrated_blocks >= self.calibration_target

    def start_calibration(self) -> None:
        self.calibrated_blocks = 0
        self._calibration_samples.clear()
        self.noise_floor_rms = 0.003
        self._in_tail.fill(0.0)
        self._ola_buf.fill(0.0)

    def _process_hop(self, frame_n: np.ndarray, enabled: bool, is_speech: bool, raw_rms: float) -> np.ndarray:
        spec = np.fft.rfft(frame_n * self.window)
        mag_sq = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)

        # Only adapt noise model on quiet non-speech frames (never bake speech into floor)
        if not is_speech and raw_rms < 0.045:
            if not self.calibrated:
                self._calibration_samples.append(mag_sq)
                self.calibrated_blocks += 1
                if self.calibrated:
                    stacked = np.stack(self._calibration_samples, axis=0)
                    self.noise_psd = np.maximum(1e-7, np.percentile(stacked, 35, axis=0).astype(np.float32))
                    self._calibration_samples.clear()
                else:
                    self.noise_psd = 0.90 * self.noise_psd + 0.10 * mag_sq
            else:
                alpha = np.where(mag_sq < self.noise_psd, 0.12, 0.02).astype(np.float32)
                self.noise_psd = np.maximum(1e-7, (1.0 - alpha) * self.noise_psd + alpha * mag_sq)

            floor_alpha = 0.15 if raw_rms < self.noise_floor_rms else 0.02
            updated_floor = (1.0 - floor_alpha) * self.noise_floor_rms + floor_alpha * raw_rms
            # Clamp floor so unexpected loud bursts cannot deafen the wake detector
            self.noise_floor_rms = float(np.clip(updated_floor, 0.0008, 0.022))

        if not enabled:
            return frame_n

        # Gentle Wiener-like suppression with -14 dB floor (0.20) to protect crisp consonants
        snr_post = mag_sq / np.maximum(1e-7, self.noise_psd)
        gain = np.maximum(0.20, 1.0 - 0.80 / np.maximum(1.0, snr_post))
        gain = (0.55 * self.prev_gain + 0.45 * gain).astype(np.float32)
        self.prev_gain = gain
        return np.fft.irfft(spec * gain, n=self.block_size).astype(np.float32) * self.window

    def process(self, frame: np.ndarray, enabled: bool = True, is_speech: bool = False) -> np.ndarray:
        arr = np.asarray(frame, dtype=np.float32)
        if arr.size != self.block_size:
            return arr
        raw_rms = float(np.sqrt(np.mean(arr ** 2)))
        self.last_raw_rms = raw_rms
        self.noise_db = round(20.0 * np.log10(max(1e-6, self.noise_floor_rms)), 1)
        self.snr_db = round(20.0 * np.log10(max(1e-6, raw_rms) / max(1e-6, self.noise_floor_rms)), 1)

        if not enabled:
            # Keep noise floor tracking updated while bypassed
            self._process_hop(arr, enabled=False, is_speech=is_speech, raw_rms=raw_rms)
            self.last_clean_rms = raw_rms
            return arr

        # Two 50%-overlapping hops per 512-sample block -> seamless unit-gain COLA output
        h = self.hop
        w0 = np.concatenate((self._in_tail, arr[:h]))
        y0 = self._process_hop(w0, enabled=True, is_speech=is_speech, raw_rms=raw_rms)
        out0 = self._ola_buf + y0[:h]

        w1 = arr
        y1 = self._process_hop(w1, enabled=True, is_speech=is_speech, raw_rms=raw_rms)
        out1 = y0[h:] + y1[:h]

        self._in_tail = arr[h:].copy()
        self._ola_buf = y1[h:].copy()

        cleaned = np.concatenate((out0, out1)).astype(np.float32)
        self.last_clean_rms = float(np.sqrt(np.mean(cleaned ** 2)))
        return np.clip(cleaned, -1.0, 1.0)


class AcousticEchoCanceller:
    """Synchronized playback-reference NLMS acoustic echo canceller with double-talk detection.

    Uses a bounded ring buffer fed by the authoritative AudioPlayer, estimates acoustic delay
    via normalized cross-correlation, adapts a time-domain NLMS filter during single-talk echo,
    and applies soft residual suppression only when echo dominance is high.
    """

    def __init__(self, rate: int = RATE, block_size: int = BLOCK, ref_seconds: float = 0.9, filter_len: int = 128):
        self.rate = rate
        self.block_size = block_size
        self.max_ref = int(rate * ref_seconds)
        self.filter_len = filter_len
        self.reference = np.zeros(0, dtype=np.float32)
        self.weights = np.zeros(filter_len, dtype=np.float32)
        self.last_played = 0.0
        self.echo_active = False
        self.double_talk = False
        self.last_corr = 0.0
        self.estimated_delay_ms = 0.0
        self._corr_history: deque[float] = deque(maxlen=8)
        self.reference_timeout_s = 1.2

    def feed_reference(self, frame: np.ndarray, src_rate: int) -> None:
        resampled = resample_audio(frame, src_rate, self.rate)
        if resampled.size == 0:
            return
        if time.monotonic() - self.last_played > self.reference_timeout_s:
            self.clear_reference()
        if self.reference.size == 0:
            self.reference = resampled[-self.max_ref:].copy()
        else:
            combined = np.concatenate((self.reference, resampled))
            self.reference = combined[-self.max_ref:].astype(np.float32)
        self.last_played = time.monotonic()

    def clear_reference(self) -> None:
        self.reference = np.zeros(0, dtype=np.float32)
        self.weights.fill(0)
        self.echo_active = False
        self.double_talk = False
        self.last_corr = 0.0

    def is_playing_recent(self, window_s: float = 0.85) -> bool:
        return (time.monotonic() - self.last_played) <= window_s and self.reference.size >= self.block_size

    def _estimate_delay(self, mic: np.ndarray, search_start: int = 0, search_end: int | None = None) -> tuple[int, float]:
        ref = self.reference if search_end is None else self.reference[search_start:search_end]
        n = mic.size
        if ref.size < n:
            return search_start, 0.0
        mic_energy = float(np.dot(mic, mic))
        if mic_energy < 1e-7:
            return search_start, 0.0
        # Fast normalized cross-correlation across reference buffer
        csum = np.cumsum(np.r_[0.0, ref.astype(np.float64) ** 2])
        win_e = csum[n:] - csum[:-n]
        denom = np.sqrt(np.maximum(1e-12, win_e * mic_energy))
        corr = np.abs(np.correlate(ref, mic, mode="valid")) / denom
        idx = int(np.argmax(corr))
        peak = float(corr[idx])
        return search_start + idx, peak

    def _cancel_reverb_residual(self, mic: np.ndarray, idx0: int, max_taps: int = 4) -> tuple[np.ndarray, float, int]:
        """Cancel direct path plus sparse early room reflections if correlated with reference."""
        n = mic.size
        ref = self.reference
        residual = mic.astype(np.float32).copy()
        mic_rms = float(np.sqrt(np.mean(residual ** 2)))
        if mic_rms < 1e-6:
            return residual, 0.0, 0

        # Window covering early causal room reflections around the direct path (up to ~100ms earlier)
        win_lo = max(0, idx0 - int(0.10 * self.rate))
        win_hi = min(ref.size, idx0 + n + int(0.02 * self.rate))
        used_lags = [idx0]
        taps_used = 1

        def _subtract(sig: np.ndarray, lag: int) -> np.ndarray:
            seg = ref[lag : lag + n]
            seg_e = float(np.dot(seg, seg))
            if seg_e < 1e-7:
                return sig
            gain = float(np.dot(sig, seg)) / seg_e
            return sig - gain * seg

        residual = _subtract(residual, idx0)
        for _ in range(max_taps - 1):
            cur_rms = float(np.sqrt(np.mean(residual ** 2)))
            if cur_rms <= max(0.003, mic_rms * 0.20):
                break
            lag, c = self._estimate_delay(residual, win_lo, win_hi)
            # Threshold 0.38 keeps uncorrelated near-end noise/speech untouched
            if c < 0.38 or any(abs(lag - prev) < 12 for prev in used_lags):
                break
            used_lags.append(lag)
            residual = _subtract(residual, lag)
            taps_used += 1

        return residual, float(np.sqrt(np.mean(residual ** 2))), taps_used

    def process(self, mic_frame: np.ndarray, enabled: bool = True) -> tuple[np.ndarray, bool]:
        """Process a mic frame; returns (echo_cancelled_frame, is_pure_echo)."""
        mic = np.asarray(mic_frame, dtype=np.float32)
        if not enabled or not self.is_playing_recent():
            self.echo_active = False
            self.double_talk = False
            self.last_corr = 0.0
            return mic, False

        idx, corr = self._estimate_delay(mic)
        self.last_corr = round(corr, 3)
        self._corr_history.append(corr)
        delay_samples = max(0, self.reference.size - (idx + mic.size))
        self.estimated_delay_ms = round(delay_samples * 1000.0 / self.rate, 1)

        if corr < 0.25:
            # Uncorrelated with playback -> near-end speech or ambient sound
            self.echo_active = False
            self.double_talk = False
            return mic, False

        ref_aligned = self.reference[idx : idx + mic.size]
        ref_rms = float(np.sqrt(np.mean(ref_aligned ** 2)))
        mic_rms = float(np.sqrt(np.mean(mic ** 2)))

        # Estimate energy orthogonal to the aligned speaker signal.
        residual = mic_rms * np.sqrt(max(0.0, 1.0 - corr * corr))
        direct_dt = bool(residual > max(0.003, mic_rms * 0.24) and corr < 0.97)
        if direct_dt:
            # Distinguish uncorrelated near-end speech from multi-path room reverb echo.
            reverb_res, reverb_rms, taps = self._cancel_reverb_residual(mic, idx, max_taps=4)
            if taps > 1 and reverb_rms <= max(0.004, mic_rms * 0.28):
                # Residual was explained by room reflections of our own speaker output.
                self.double_talk = False
                self.echo_active = True
                return np.clip(reverb_res * 0.15, -1.0, 1.0), True
            if taps > 1:
                # Partial room echo + genuine near-end speech (keep near-end intact!)
                self.double_talk = True
                self.echo_active = True
                return np.clip(reverb_res, -1.0, 1.0), False
            # Single-tap direct subtraction preserves quieter near-end double-talk.
            gain = float(np.dot(mic, ref_aligned)) / max(1e-7, ref_rms ** 2 * mic.size)
            self.double_talk = True
            self.echo_active = True
            return np.clip(mic - gain * ref_aligned, -1.0, 1.0), False
        self.double_talk = False
        self.echo_active = True

        # Align a padded window for NLMS filtering
        pad_start = max(0, idx - self.filter_len + 1)
        ref_ctx = self.reference[pad_start : idx + mic.size]
        if ref_ctx.size < mic.size + self.filter_len - 1:
            ref_ctx = np.pad(ref_ctx, (mic.size + self.filter_len - 1 - ref_ctx.size, 0))

        # Block NLMS update (step size reduced / frozen during double-talk)
        out = np.empty_like(mic)
        mu = 0.0 if self.double_talk else 0.35
        eps = 1e-4
        w = self.weights
        flen = self.filter_len
        for n in range(mic.size):
            x = ref_ctx[n : n + flen][::-1]
            y_hat = float(np.dot(w, x))
            err = float(mic[n]) - y_hat
            out[n] = err
            if mu > 0.0:
                norm = float(np.dot(x, x)) + eps
                w += (mu / norm) * err * x
        # Keep weights bounded for numerical stability
        w_norm = float(np.linalg.norm(w))
        if w_norm > 4.0:
            w *= 4.0 / w_norm

        # Decide whether residual frame is pure echo (suppress aggressively) or double-talk
        is_pure_echo = corr > 0.46 and not self.double_talk
        if is_pure_echo:
            out *= 0.15  # Soft suppression avoids harsh digital gating
        elif corr > 0.35 and not self.double_talk:
            out *= 0.45

        return np.clip(out, -1.0, 1.0), is_pure_echo

