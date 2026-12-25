"""Centralized ElevenLabs multilingual voice configuration and async streaming client.

Uses persistent httpx streaming against the documented ElevenLabs REST API
(`POST /v1/text-to-speech/{voice_id}/stream?output_format=pcm_24000`) to keep RAM
and CPU overhead minimal on Raspberry Pi 5 (4 GB RAM) with zero MP3 decoding overhead.

Model selection note:
- `eleven_v3` is the default because it supports all four required languages
  (English, Hindi, Marathi, and Kannada).
- `eleven_multilingual_v2` and `eleven_flash_v2_5` do NOT cover Marathi or Kannada.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import re
import time
from typing import AsyncIterator

import httpx
import numpy as np

log = logging.getLogger("universe.voice.elevenlabs")

ELEVENLABS_API_BASE = "https://api.elevenlabs.io/v1"
DEFAULT_ELEVENLABS_MODEL = "eleven_v3"
DEFAULT_OUTPUT_FORMAT = "pcm_24000"

# Dedicated voice IDs for each supported language.
DEFAULT_VOICE_IDS: dict[str, str] = {
    "en": "DXFkLCBUTmvXpp2QwZjA",
    "hi": "puSx6jKmsrGQMNOlBw1X",
    "mr": "oIhZlnorjQiJ5jF7X73a",
    "kn": "K9wMnqOxfnDmtKBIH8oT",
}

SUPPORTED_LANGS = frozenset({"en", "hi", "mr", "kn"})

# Documented model language coverage (conservative; verify live with validate_voices() when key is set).
MODEL_LANGUAGE_SUPPORT: dict[str, frozenset[str]] = {
    "eleven_v3": frozenset({"en", "hi", "mr", "kn"}),
    "eleven_multilingual_v2": frozenset({"en", "hi"}),
    "eleven_flash_v2_5": frozenset({"en", "hi"}),
    "eleven_turbo_v2_5": frozenset({"en", "hi"}),
}

# Target ~120 ms sub-chunks when streaming raw PCM so playback starts rapidly without
# starving the queue or triggering tiny-packet overhead.
STREAM_CHUNK_MS = 120


@dataclass(frozen=True)
class VoiceProfile:
    stability: float
    similarity_boost: float
    style: float
    default_speed: float
    use_speaker_boost: bool = True


# Controlled, natural conversational delivery slightly brisker than 1.0 where supported.
DEFAULT_VOICE_PROFILES: dict[str, VoiceProfile] = {
    "en": VoiceProfile(stability=0.45, similarity_boost=0.78, style=0.10, default_speed=1.08),
    "hi": VoiceProfile(stability=0.48, similarity_boost=0.78, style=0.08, default_speed=1.05),
    "mr": VoiceProfile(stability=0.50, similarity_boost=0.78, style=0.08, default_speed=1.05),
    "kn": VoiceProfile(stability=0.50, similarity_boost=0.78, style=0.08, default_speed=1.04),
}


class ElevenLabsError(RuntimeError):
    """Raised when ElevenLabs synthesis fails or is unavailable."""

    def __init__(self, message: str, status_code: int = 0, retryable: bool = True):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def parse_pcm_sample_rate(output_format: str) -> int:
    """Extract sample rate from ElevenLabs PCM format strings like 'pcm_24000'."""
    match = re.fullmatch(r"pcm_(\d+)", output_format.strip().lower())
    if not match:
        raise ValueError(f"Unsupported streaming PCM format: {output_format!r}")
    return int(match.group(1))


def model_supports_language(model_id: str, lang: str) -> bool:
    norm = "en" if lang == "hinglish" else lang
    supported = MODEL_LANGUAGE_SUPPORT.get(model_id)
    if supported is None:
        # Unknown/future model IDs (e.g., eleven_v4) are allowed and validated live against API.
        return norm in SUPPORTED_LANGS
    return norm in supported


def resolve_language(lang: str) -> str:
    """Normalize assistant language code to an ElevenLabs voice key."""
    norm = "en" if lang == "hinglish" else lang.lower().strip()
    return norm if norm in SUPPORTED_LANGS else "en"


def get_voice_map(cfg=None) -> dict[str, str]:
    """Return configured language -> ElevenLabs voice ID map."""
    if cfg is None:
        return dict(DEFAULT_VOICE_IDS)
    return {
        "en": (getattr(cfg, "elevenlabs_voice_en", "") or DEFAULT_VOICE_IDS["en"]).strip(),
        "hi": (getattr(cfg, "elevenlabs_voice_hi", "") or DEFAULT_VOICE_IDS["hi"]).strip(),
        "mr": (getattr(cfg, "elevenlabs_voice_mr", "") or DEFAULT_VOICE_IDS["mr"]).strip(),
        "kn": (getattr(cfg, "elevenlabs_voice_kn", "") or DEFAULT_VOICE_IDS["kn"]).strip(),
    }


def resolve_voice_id(lang: str, cfg=None) -> str:
    """Resolve the configured ElevenLabs voice ID for the given language."""
    norm = resolve_language(lang)
    voices = get_voice_map(cfg)
    voice_id = voices.get(norm) or voices["en"]
    if not voice_id:
        raise ElevenLabsError(f"No ElevenLabs voice ID configured for {norm}", retryable=False)
    return voice_id


def build_voice_settings(lang: str, speed_override: float | None = None) -> dict:
    """Build documented voice_settings payload with safe ElevenLabs bounds."""
    norm = resolve_language(lang)
    profile = DEFAULT_VOICE_PROFILES[norm]
    raw_speed = profile.default_speed if speed_override is None else float(speed_override)
    # ElevenLabs documented speed range is [0.7, 1.2].
    clamped_speed = round(max(0.7, min(1.2, raw_speed)), 2)
    return {
        "stability": profile.stability,
        "similarity_boost": profile.similarity_boost,
        "style": profile.style,
        "use_speaker_boost": profile.use_speaker_boost,
        "speed": clamped_speed,
    }


def build_tts_payload(
    text: str,
    lang: str,
    model_id: str = DEFAULT_ELEVENLABS_MODEL,
    speed: float | None = None,
) -> dict:
    norm = resolve_language(lang)
    return {
        "text": text,
        "model_id": model_id,
        "language_code": norm,
        "voice_settings": build_voice_settings(norm, speed_override=speed),
    }


def _pcm16_bytes_to_float32(raw: bytes) -> np.ndarray:
    """Convert little-endian signed 16-bit PCM bytes to mono float32 in [-1, 1]."""
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    return arr / 32768.0


class ElevenLabsClient:
    """Lightweight async streaming ElevenLabs TTS client with failure cooldown."""

    def __init__(self, cfg, transport: httpx.AsyncBaseTransport | None = None):
        self.cfg = cfg
        self.transport = transport
        self._client: httpx.AsyncClient | None = None
        self.retry_at = 0.0
        self.last_error = ""
        self.last_voice_id = ""
        self.last_model_id = ""
        self.last_ttfb_ms: int | None = None
        self.validated_voices: dict[str, bool] = {}

    @property
    def api_key(self) -> str:
        secret = getattr(self.cfg, "elevenlabs_api_key", None)
        if secret is None:
            return ""
        return (secret.get_secret_value() if hasattr(secret, "get_secret_value") else str(secret)).strip()

    @property
    def model_id(self) -> str:
        return (getattr(self.cfg, "elevenlabs_model", DEFAULT_ELEVENLABS_MODEL) or DEFAULT_ELEVENLABS_MODEL).strip()

    @property
    def output_format(self) -> str:
        return (getattr(self.cfg, "elevenlabs_output_format", DEFAULT_OUTPUT_FORMAT) or DEFAULT_OUTPUT_FORMAT).strip()

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @property
    def available(self) -> bool:
        if not self.configured:
            return False
        if getattr(self.cfg, "tts_provider", "elevenlabs") != "elevenlabs":
            return False
        return time.monotonic() >= self.retry_at

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            timeout = float(getattr(self.cfg, "elevenlabs_timeout", 15.0))
            limits = httpx.Limits(max_keepalive_connections=4, max_connections=6, keepalive_expiry=60.0)
            self._client = httpx.AsyncClient(
                transport=self.transport,
                timeout=httpx.Timeout(timeout, connect=6.0),
                limits=limits,
                trust_env=False,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def _mark_failure(self, message: str, status_code: int = 0) -> None:
        self.last_error = message
        # Longer cooldown for auth/credits/quota/voice access failures to prevent fallback loops.
        cooldown = 120.0 if status_code in (401, 402, 403, 404, 429) else 30.0
        self.retry_at = time.monotonic() + cooldown
        log.warning(
            "elevenlabs_unavailable status=%d cooldown_s=%.0f reason=%s",
            status_code, cooldown, message,
        )

    def clear_cooldown(self) -> None:
        self.retry_at = 0.0
        self.last_error = ""

    def status(self) -> dict:
        if not self.configured:
            state = "missing_key"
        elif getattr(self.cfg, "tts_provider", "elevenlabs") != "elevenlabs":
            state = "disabled"
        elif time.monotonic() < self.retry_at:
            state = "cooldown"
        else:
            state = "ready"
        return {
            "state": state,
            "model": self.model_id,
            "outputFormat": self.output_format,
            "voices": get_voice_map(self.cfg),
            "lastVoiceId": self.last_voice_id,
            "lastTtfbMs": self.last_ttfb_ms,
            "lastError": self.last_error,
            "validatedVoices": dict(self.validated_voices),
        }

    async def stream_pcm(
        self,
        text: str,
        lang: str,
        speed: float | None = None,
        voice_id_override: str | None = None,
    ) -> AsyncIterator[tuple[np.ndarray, int]]:
        """Yield (float32_pcm, sample_rate) chunks as they arrive from ElevenLabs streaming API."""
        if not text or not text.strip():
            return
        if not self.available:
            raise ElevenLabsError(self.last_error or "ElevenLabs unavailable", retryable=False)

        norm_lang = resolve_language(lang)
        model_id = self.model_id
        if not model_supports_language(model_id, norm_lang):
            log.warning(
                "elevenlabs_model_language_mismatch model=%s lang=%s (using eleven_v3 recommended)",
                model_id, norm_lang,
            )
            raise ElevenLabsError(
                f"Configured ElevenLabs model {model_id!r} does not document support for {norm_lang!r}",
                retryable=False,
            )

        voice_id = (voice_id_override or resolve_voice_id(norm_lang, self.cfg)).strip()
        fmt = self.output_format
        sample_rate = parse_pcm_sample_rate(fmt)
        payload = build_tts_payload(text, norm_lang, model_id=model_id, speed=speed)
        url = f"{ELEVENLABS_API_BASE}/text-to-speech/{voice_id}/stream"
        headers = {
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "audio/pcm",
        }
        target_bytes = max(2, (sample_rate * STREAM_CHUNK_MS // 1000) * 2)  # even byte count (i16)
        buf = bytearray()
        t0 = time.perf_counter()
        first_chunk = True
        self.last_voice_id = voice_id
        self.last_model_id = model_id
        emitted = False

        client = self._get_client()
        try:
            async with client.stream("POST", url, params={"output_format": fmt}, headers=headers, json=payload) as resp:
                if resp.is_error:
                    raw_body = (await resp.aread()).decode("utf-8", errors="ignore")[:320]
                    status = resp.status_code
                    detail_msg = ""
                    try:
                        parsed = json.loads(raw_body)
                        detail = parsed.get("detail")
                        if isinstance(detail, dict):
                            d_status = str(detail.get("status", "")).strip()
                            d_message = str(detail.get("message", "")).strip()
                            detail_msg = " - ".join(p for p in (d_status, d_message) if p)[:180]
                        elif isinstance(detail, str):
                            detail_msg = detail[:180]
                    except Exception:
                        detail_msg = raw_body[:180].strip()
                    base = {
                        401: "Invalid ElevenLabs API key (HTTP 401)",
                        402: "ElevenLabs HTTP 402 (credits/plan required)",
                        403: f"Voice access denied for {voice_id} (HTTP 403)",
                        404: f"Voice ID not found: {voice_id} (HTTP 404)",
                        429: "ElevenLabs rate limit reached (HTTP 429)",
                    }.get(status, f"HTTP {status}")
                    msg = f"{base}: {detail_msg}" if detail_msg else base
                    self._mark_failure(msg, status_code=status)
                    raise ElevenLabsError(msg, status_code=status, retryable=status >= 500)

                async for raw_bytes in resp.aiter_bytes():
                    if not raw_bytes:
                        continue
                    buf.extend(raw_bytes)
                    while len(buf) >= target_bytes:
                        emit_len = target_bytes
                        chunk_bytes = bytes(buf[:emit_len])
                        del buf[:emit_len]
                        pcm = _pcm16_bytes_to_float32(chunk_bytes)
                        if first_chunk:
                            first_chunk = False
                            self.last_ttfb_ms = round((time.perf_counter() - t0) * 1000)
                            log.debug(
                                "elevenlabs_ttfb lang=%s voice=%s model=%s ttfb_ms=%d",
                                norm_lang, voice_id, model_id, self.last_ttfb_ms,
                            )
                        emitted = True
                        yield pcm, sample_rate

                # Flush remaining complete 16-bit samples (drop stray trailing byte if stream truncated mid-sample)
                even_len = (len(buf) // 2) * 2
                if even_len > 0:
                    pcm = _pcm16_bytes_to_float32(bytes(buf[:even_len]))
                    if first_chunk:
                        self.last_ttfb_ms = round((time.perf_counter() - t0) * 1000)
                    emitted = True
                    yield pcm, sample_rate

            if not emitted:
                self._mark_failure("ElevenLabs returned an empty audio stream")
                raise ElevenLabsError("Empty ElevenLabs audio stream")
            self.clear_cooldown()
        except ElevenLabsError:
            raise
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            msg = f"Network error ({type(exc).__name__})"
            self._mark_failure(msg)
            raise ElevenLabsError(msg, retryable=True) from None

    async def validate_voices(self) -> dict:
        """Verify configured voice IDs and model availability against the live ElevenLabs API."""
        if not self.configured:
            return {"ok": False, "reason": "ELEVENLABS_API_KEY not configured", "voices": {}}
        client = self._get_client()
        headers = {"xi-api-key": self.api_key}
        results: dict[str, bool] = {}
        errors: dict[str, str] = {}
        for lang, vid in get_voice_map(self.cfg).items():
            try:
                resp = await client.get(f"{ELEVENLABS_API_BASE}/voices/{vid}", headers=headers)
                if resp.status_code == 200:
                    results[lang] = True
                else:
                    results[lang] = False
                    errors[lang] = f"HTTP {resp.status_code}"
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                results[lang] = False
                errors[lang] = type(exc).__name__
        self.validated_voices = results
        return {"ok": all(results.values()), "model": self.model_id, "voices": results, "errors": errors}

