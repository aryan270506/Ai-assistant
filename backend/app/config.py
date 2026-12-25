from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
LANGS = dict(en="English", hi="Hindi", mr="Marathi", hinglish="Hinglish", ta="Tamil",
             te="Telugu", kn="Kannada", ml="Malayalam", gu="Gujarati", bn="Bengali",
             pa="Punjabi", ur="Urdu")
Provider = Literal["gemini", "groq"]
DeviceProfile = Literal["macos", "raspberry_pi"]
SpeakerMode = Literal["off", "owner", "active"]


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore", hide_input_in_errors=True)
    device_profile: DeviceProfile = "macos"
    gemini_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.1-flash-lite"
    groq_model: str = "openai/gpt-oss-20b"
    primary_ai_provider: Provider = "gemini"
    fallback_ai_provider: Provider = "groq"
    assistant_name: str = "UniVerse"
    creator_name: str = "Aryan Ashok Bhoge"
    owner_name: str = "Aryan Ashok Bhoge"
    default_language: str = "en"
    default_timezone: str = "Asia/Kolkata"
    wake_phrase: str = Field("hello universe", min_length=4)
    wake_word_model_path: str = ""
    stt_provider: Literal["local"] = "local"
    tts_provider: Literal["elevenlabs", "local"] = "elevenlabs"
    tts_fallback_provider: Literal["local", "none"] = "local"
    elevenlabs_api_key: SecretStr = SecretStr("")
    elevenlabs_model: str = "eleven_v3"
    elevenlabs_voice_en: str = "DXFkLCBUTmvXpp2QwZjA"
    elevenlabs_voice_hi: str = "puSx6jKmsrGQMNOlBw1X"
    elevenlabs_voice_mr: str = "oIhZlnorjQiJ5jF7X73a"
    elevenlabs_voice_kn: str = "K9wMnqOxfnDmtKBIH8oT"
    elevenlabs_output_format: str = "pcm_24000"
    elevenlabs_streaming: bool = True
    elevenlabs_buffer_size: int = Field(8, ge=2, le=32)
    elevenlabs_timeout: float = Field(15.0, gt=0, le=60)
    enable_web_search: bool = True
    enable_memory: bool = True
    enable_camera: bool = True
    enable_hardware_simulation: bool = True
    microphone_enabled: bool = False
    backend_host: Literal["127.0.0.1", "localhost"] = "127.0.0.1"
    backend_port: int = Field(8000, ge=1024, le=65535)
    searxng_url: str = ""
    serial_port: str = ""
    mqtt_host: str = ""
    weather_city: str = ""
    temperature: float = Field(0.4, ge=0, le=1.5)
    max_tokens: int = Field(1024, ge=64, le=4096)
    provider_timeout: float = Field(18, gt=0, le=120)
    silence_ms: int = Field(850, ge=300, le=3000)
    long_silence_ms: int = Field(1200, ge=500, le=4000)
    pre_buffer_ms: int = Field(400, ge=128, le=1000)
    min_speech_ms: int = Field(250, ge=100, le=1000)
    wake_cooldown: float = Field(2.5, ge=0, le=30)
    whisper_path: str = ""
    speaker_model_path: str = "models/speaker/wespeaker_en_voxceleb_CAM++_LM.onnx"
    data_dir: Path = ROOT / "data"

    def resolved_whisper_path(self) -> Path:
        if self.whisper_path:
            p = ROOT / self.whisper_path
            if (p / "model.bin").exists():
                return p
        # Profile-aware default: whisper-small on macOS (much better Marathi!), whisper-base on RPi 5
        if self.device_profile == "macos":
            small = ROOT / "models/whisper-small"
            if (small / "model.bin").exists():
                return small
        return ROOT / "models/whisper-base"

    @field_validator("default_timezone")
    @classmethod
    def valid_timezone(cls, value):
        ZoneInfo(value)
        return value


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)
    mic: bool = False
    input: int | None = Field(None, ge=0)
    output: int | None = Field(None, ge=0)
    sensitivity: float = Field(1.0, ge=0.25, le=3.0)
    wake: float = Field(0.55, ge=0.25, le=0.95)
    # Legacy shared voice field retained for backwards compatibility
    voice: str = Field("auto", max_length=80)
    voice_en: str = Field("auto", max_length=80)
    voice_hi: str = Field("auto", max_length=80)
    voice_mr: str = Field("auto", max_length=80)
    voice_kn: str = Field("auto", max_length=80)
    speed: float = Field(1.15, ge=0.8, le=1.6)
    speed_en: float = Field(1.15, ge=0.8, le=1.6)
    speed_hi: float = Field(1.10, ge=0.8, le=1.6)
    speed_mr: float = Field(1.10, ge=0.8, le=1.6)
    speed_kn: float = Field(1.08, ge=0.8, le=1.6)
    volume: float = Field(0.85, ge=0.0, le=1.0)
    language: str = "en"
    detect: bool = True
    timeout: int = Field(30, ge=10, le=300)
    greeting: bool = False
    memory: bool = True
    research: bool = True
    camera: bool = True
    city: str = Field("", max_length=80)
    # Advanced audio processing
    noise_suppression: bool = True
    echo_cancellation: bool = True
    speaker_mode: SpeakerMode = "off"
    speaker_threshold: float = Field(0.58, ge=0.30, le=0.90)
    allow_natural_interrupt: bool = True
    interrupt_sensitivity: float = Field(0.65, ge=0.50, le=0.95)
    diagnostics: bool = False

    @field_validator("language")
    @classmethod
    def valid_language(cls, value):
        if value not in LANGS:
            raise ValueError("Unknown language")
        return value
