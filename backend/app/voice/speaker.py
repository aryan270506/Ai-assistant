"""Lightweight local speaker verification using WeSpeaker CAM++ ONNX (no PyTorch required).

Security note: voice verification is a convenience filter to focus on the active user and
ignore unrelated background speakers. It MUST NOT be treated as cryptographic authentication
for sensitive actions or private records.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time

import numpy as np

from app.config import ROOT
from app.voice.dsp import RATE

DEFAULT_MODEL = ROOT / "models" / "speaker" / "wespeaker_en_voxceleb_CAM++_LM.onnx"


def _mel_filterbank(n_mels: int = 80, n_fft: int = 512, sample_rate: int = RATE, f_min: float = 20.0, f_max: float = 7600.0) -> np.ndarray:
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_pts = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


_FBANK_MATRIX = _mel_filterbank()


def extract_fbank(samples: np.ndarray, rate: int = RATE) -> np.ndarray:
    """Compute Kaldi-compatible 80-dim log-Mel filterbanks with CMVN for WeSpeaker CAM++."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size < 400:
        arr = np.pad(arr, (0, 400 - arr.size))
    # Pre-emphasis (0.97)
    arr = np.append(arr[0], arr[1:] - 0.97 * arr[:-1]).astype(np.float32)
    win_len = int(rate * 0.025)  # 400
    hop_len = int(rate * 0.010)  # 160
    n_fft = 512
    # Frame using sliding window
    n_frames = max(1, 1 + (arr.size - win_len) // hop_len)
    if arr.size < win_len + (n_frames - 1) * hop_len:
        arr = np.pad(arr, (0, win_len + (n_frames - 1) * hop_len - arr.size))
    idx = np.arange(win_len)[None, :] + (np.arange(n_frames) * hop_len)[:, None]
    frames = arr[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    window = np.hamming(win_len).astype(np.float32)
    frames *= window
    spec = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    mel = np.matmul(spec, _FBANK_MATRIX.T)
    log_mel = np.log(np.maximum(mel, 1e-6)).astype(np.float32)
    # Utterance-level Cepstral Mean Normalization (WeSpeaker standard)
    log_mel -= log_mel.mean(axis=0, keepdims=True)
    return log_mel


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return vec
    return (vec / norm).astype(np.float32)


class SpeakerVerifier:
    """Manages local owner enrollment and temporary active-speaker tracking."""

    def __init__(self, data_dir: Path, model_path: Path | None = None, threshold: float = 0.58):
        self.data_dir = Path(data_dir)
        self.profile_path = self.data_dir / "owner-voice.json"
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL
        self.threshold = threshold
        self.session = None
        self.input_name = ""
        self.output_name = ""
        self.lock = threading.Lock()
        self.owner_embedding: np.ndarray | None = None
        self.owner_meta: dict = {}
        self.active_embedding: np.ndarray | None = None
        self.active_samples_count = 0
        self.last_score = 0.0
        self.last_status = "unverified"
        self._load_owner_profile()

    @property
    def available(self) -> bool:
        return self.model_path.exists()

    @property
    def enrolled(self) -> bool:
        return self.owner_embedding is not None

    def load(self) -> bool:
        with self.lock:
            if self.session is not None:
                return True
            if not self.model_path.exists():
                return False
            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.session = ort.InferenceSession(
                    str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self.input_name = self.session.get_inputs()[0].name
                self.output_name = self.session.get_outputs()[0].name
                return True
            except Exception:
                self.session = None
                return False

    def unload(self) -> None:
        with self.lock:
            self.session = None

    def _load_owner_profile(self) -> None:
        if not self.profile_path.exists():
            return
        try:
            data = json.loads(self.profile_path.read_text(encoding="utf-8"))
            vec = np.asarray(data["embedding"], dtype=np.float32)
            if vec.ndim == 1 and vec.size >= 64:
                self.owner_embedding = _l2_normalize(vec)
                self.owner_meta = {
                    "samples": int(data.get("samples", 0)),
                    "createdAt": data.get("createdAt"),
                    "languages": data.get("languages", []),
                    "consistency": float(data.get("consistency", 0.0)),
                }
        except Exception:
            self.owner_embedding = None
            self.owner_meta = {}

    def _save_owner_profile(self, embedding: np.ndarray, meta: dict) -> None:
        self.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        payload = {"embedding": [round(float(x), 6) for x in embedding], **meta}
        self.profile_path.write_text(json.dumps(payload), encoding="utf-8")
        os.chmod(self.profile_path, 0o600)

    def embed(self, samples: np.ndarray, rate: int = RATE) -> np.ndarray | None:
        if samples.size < int(rate * 0.35):
            return None
        if not self.load():
            return None
        feats = extract_fbank(samples, rate)[None, :, :]  # (1, T, 80)
        with self.lock:
            if self.session is None:
                return None
            out = self.session.run([self.output_name], {self.input_name: feats.astype(np.float32)})[0]
        return _l2_normalize(np.asarray(out, dtype=np.float32).reshape(-1))

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-8:
            return 0.0
        return float(np.dot(a, b) / denom)

    def enroll_embeddings(self, embeddings: list[np.ndarray], languages: list[str] | None = None) -> dict:
        if len(embeddings) < 3:
            raise ValueError("Collect at least 3 clear voice samples to build a reliable profile.")
        normed = [_l2_normalize(e) for e in embeddings]
        centroid = _l2_normalize(np.mean(np.stack(normed, axis=0), axis=0))
        sims = [self.cosine(centroid, e) for e in normed]
        consistency = float(np.mean(sims))
        meta = {
            "samples": len(normed),
            "createdAt": round(time.time(), 1),
            "languages": sorted(set(languages or [])),
            "consistency": round(consistency, 3),
        }
        self.owner_embedding = centroid
        self.owner_meta = meta
        self._save_owner_profile(centroid, meta)
        return meta

    def enroll_audio(self, samples_list: list[np.ndarray], languages: list[str] | None = None) -> dict:
        embs = []
        for wav in samples_list:
            e = self.embed(wav)
            if e is not None:
                embs.append(e)
        return self.enroll_embeddings(embs, languages)

    def delete_owner(self) -> None:
        self.owner_embedding = None
        self.owner_meta = {}
        self.last_score = 0.0
        self.last_status = "unregistered"
        if self.profile_path.exists():
            try:
                self.profile_path.unlink()
            except OSError:
                pass

    def clear_active(self) -> None:
        self.active_embedding = None
        self.active_samples_count = 0

    def update_active(self, samples: np.ndarray) -> bool:
        emb = self.embed(samples)
        if emb is None:
            return False
        if self.active_embedding is None:
            self.active_embedding = emb
            self.active_samples_count = 1
        elif self.cosine(self.active_embedding, emb) >= 0.50:
            w = min(0.25, 1.0 / (self.active_samples_count + 1))
            self.active_embedding = _l2_normalize((1.0 - w) * self.active_embedding + w * emb)
            self.active_samples_count += 1
        return True

    def verify(self, samples: np.ndarray, mode: str = "off", threshold: float | None = None) -> tuple[bool, float, str]:
        """Return (accepted, score, status) according to speaker mode ('off' | 'owner' | 'active')."""
        thresh = self.threshold if threshold is None else threshold
        if mode == "off":
            self.last_score = 0.0
            self.last_status = "disabled"
            return True, 0.0, "disabled"

        target = self.owner_embedding if mode == "owner" else self.active_embedding
        if target is None:
            self.last_score = 0.0
            self.last_status = "unregistered" if mode == "owner" else "calibrating"
            # Do not lock out the user if no profile exists yet
            return True, 0.0, self.last_status

        emb = self.embed(samples)
        if emb is None:
            self.last_score = 0.0
            self.last_status = "short_or_unavailable"
            return True, 0.0, self.last_status

        score = round(self.cosine(target, emb), 3)
        accepted = score >= thresh
        self.last_score = score
        self.last_status = "matched" if accepted else "rejected"
        return accepted, score, self.last_status

    def status(self) -> dict:
        return {
            "available": self.available,
            "enrolled": self.enrolled,
            "meta": self.owner_meta,
            "activeLocked": self.active_embedding is not None,
            "lastScore": self.last_score,
            "lastStatus": self.last_status,
            "threshold": self.threshold,
        }

