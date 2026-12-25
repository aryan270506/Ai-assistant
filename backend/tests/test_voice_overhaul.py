import os
import stat
import time

import numpy as np
import pytest

from app.config import Config, Preferences, ROOT
from app.core.engine import Engine
from app.core.identity import clarify_prompt, identity, language
from app.voice.dsp import (
    AcousticEchoCanceller,
    HighPassFilter,
    NoiseSuppressor,
    normalize_and_limit,
    resample_audio,
    trim_silence,
)
from app.voice.normalizer import segment_by_script, split_sentences, spoken
from app.voice.speaker import SpeakerVerifier
from app.voice.speech import Speech


def test_text_normalization_comprehensive():
    s = spoken("**UniVerse** costs ₹30,000, runs at 25°C on 4GB RAM and Raspberry Pi 5 at 10:30 AM with 85% load. AI API CPU GPU ESP32 Groq. https://example.com [1] 😀", "en")
    assert "Universe" in s
    assert "thirty thousand rupees" in s
    assert "twenty-five degrees Celsius" in s
    assert "four gigabytes of R A M" in s
    assert "Raspberry Pi five" in s
    assert "ten thirty A M" in s
    assert "eighty-five percent" in s
    assert "A I" in s and "A P I" in s and "C P U" in s and "G P U" in s
    assert "E S P thirty two" in s
    assert "Grok" in s
    assert "https" not in s and "[1]" not in s and "**" not in s and "😀" not in s

    code_res = spoken("Here is code:\n```python\nprint('hi')\n```\nDone.", "en")
    assert "Code is on the display" in code_res and "print" not in code_res

    mr_res = spoken("आजचे तापमान 25°C आणि बॅटरी 85% आहे. किंमत ₹500.", "mr")
    assert "सेल्सिअस" in mr_res and "टक्के" in mr_res and "रुपये" in mr_res

    # Pronunciation dict for UniVerse in Marathi/Hindi
    assert "युनिव्हर्स" in spoken("मी UniVerse आहे.", "mr")
    assert "यूनिवर्स" in spoken("मैं UniVerse हूँ।", "hi")


def test_smart_sentence_segmentation():
    phrases, rest = split_sentences("Dr. Rao measured 3.14 volts at 10:30 A.M. today. Next sentence is ready.")
    assert len(phrases) == 1
    assert phrases[0].startswith("Dr. Rao measured 3.14")
    assert rest == "Next sentence is ready."

    final, empty = split_sentences(rest, flush=True)
    assert final == ["Next sentence is ready."] and empty == ""

    phrases2, _ = split_sentences("1. First item ready. Second item?", flush=True)
    assert any("First item ready." in p for p in phrases2)


def test_mixed_language_segmentation():
    segs = segment_by_script("मला Python programming आणि machine learning शिकायचे आहे.", "mr")
    langs = [l for _, l in segs]
    assert "mr" in langs and "en" in langs


@pytest.mark.parametrize("text", [
    "तू कोण आहेस?",
    "तुला कोणी बनवलं?",
    "माझं नाव काय आहे?",
    "आजचे हवामान कसे आहे?",
    "मला उद्या सकाळी सात वाजता उठव.",
    "मला मराठीत माहिती सांग.",
    "माझ्या प्रोजेक्टबद्दल मला माहिती दे.",
    "मला आर्टिफिशियल इंटेलिजन्स समजावून सांग.",
    "मला Python programming शिकायची आहे.",
    "मला आजच्या क्रिकेट मॅचचा स्कोअर सांग.",
    "आज पुण्यात पाऊस पडेल का?",
    "Mala Marathi madhe sang.",
    "Tu kon ahes?",
    "Tula koni banavla?",
    "Aaj hava kashi aahe?",
    "Majha project konta aahe?",
])
def test_marathi_language_routing(text):
    # Even if Whisper mistakenly reports Hindi for Devanagari, strong Marathi markers win
    assert language(text, default="en", detected="hi") == "mr"


def test_dsp_hpf_noise_suppression_and_limiter():
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    low_rumble = 0.2 * np.sin(2 * np.pi * 30 * t)
    voice_band = 0.2 * np.sin(2 * np.pi * 500 * t)
    hpf = HighPassFilter(cutoff_hz=80.0, rate=sr)
    rumble_out = hpf.process(low_rumble)
    voice_out = hpf.process(voice_band)
    assert np.sqrt(np.mean(rumble_out ** 2)) < 0.35 * np.sqrt(np.mean(low_rumble ** 2))
    assert np.sqrt(np.mean(voice_out ** 2)) > 0.85 * np.sqrt(np.mean(voice_band ** 2))

    # Calibrate noise suppressor on synthetic steady fan noise
    rng = np.random.default_rng(42)
    ns = NoiseSuppressor(block_size=512, rate=sr, calibration_blocks=10)
    fan_rms_in = []
    fan_rms_out = []
    for _ in range(15):
        fan = rng.normal(0, 0.03, 512).astype(np.float32)
        cleaned = ns.process(fan, enabled=True, is_speech=False)
        fan_rms_in.append(float(np.sqrt(np.mean(fan ** 2))))
        fan_rms_out.append(float(np.sqrt(np.mean(cleaned ** 2))))
    assert ns.calibrated
    assert np.mean(fan_rms_out[-4:]) < np.mean(fan_rms_in[-4:]) * 0.7

    # High-quality resampling + silence trim + loudness normalize + soft limiting
    raw = np.concatenate([np.zeros(4000), 0.05 * np.sin(np.arange(12000) * 0.08), np.zeros(4000)]).astype(np.float32)
    trimmed = trim_silence(raw, 24000)
    assert len(trimmed) < 14000
    rs = resample_audio(trimmed, 24000, 16000)
    assert abs(len(rs) - int(len(trimmed) * 16000 / 24000)) < 5
    normed = normalize_and_limit(raw * 20.0, 24000, volume=1.0, peak_limit=0.92)
    assert float(np.max(np.abs(normed))) <= 0.92 + 1e-5
    assert abs(normed[0]) < 1e-4 and abs(normed[-1]) < 1e-4


def test_aec_cancels_echo_preserves_double_talk():
    rng = np.random.default_rng(7)
    aec = AcousticEchoCanceller(rate=16000, block_size=512)
    # Simulate speaker output buffered 128 samples earlier
    spk = rng.normal(0, 0.25, 4096).astype(np.float32)
    aec.feed_reference(spk, 16000)
    echo_mic = spk[-512 - 128 : -128] * 0.65
    cleaned, is_pure_echo = aec.process(echo_mic, enabled=True)
    assert is_pure_echo
    assert float(np.sqrt(np.mean(cleaned ** 2))) < float(np.sqrt(np.mean(echo_mic ** 2))) * 0.35

    # Uncorrelated strong near-end speech should NOT be marked pure echo
    near_end = rng.normal(0, 0.30, 512).astype(np.float32)
    out2, is_echo2 = aec.process(near_end, enabled=True)
    assert not is_echo2
    assert float(np.sqrt(np.mean(out2 ** 2))) > float(np.sqrt(np.mean(near_end ** 2))) * 0.8


@pytest.mark.skipif(
    not (ROOT / "models/speaker/wespeaker_en_voxceleb_CAM++_LM.onnx").exists(),
    reason="Speaker model not downloaded",
)
def test_speaker_verification_and_enrollment(tmp_path):
    cfg = Config(_env_file=None, data_dir=tmp_path)
    speech = Speech(type("R", (), {"playback": lambda *a: None, "spoken": ""})())
    speech.load()
    pcm_g1, sr = speech.render("Good morning, Aryan. All available systems are online.", "en", Preferences(voice_en="bm_george"))
    pcm_g2, _ = speech.render("How may I assist you with your project today?", "en", Preferences(voice_en="bm_george"))
    pcm_d, _ = speech.render("Good morning, Aryan. All available systems are online.", "en", Preferences(voice_en="bm_daniel"))
    w1 = resample_audio(pcm_g1, sr, 16000)
    w2 = resample_audio(pcm_g2, sr, 16000)
    wd = resample_audio(pcm_d, sr, 16000)

    sv = SpeakerVerifier(data_dir=tmp_path)
    assert sv.available
    meta = sv.enroll_audio([w1, w2, w1], languages=["en"])
    assert meta["samples"] == 3
    mode = stat.S_IMODE(os.stat(sv.profile_path).st_mode)
    assert mode == 0o600

    ok_same, score_same, _ = sv.verify(w2, mode="owner")
    _, score_diff, _ = sv.verify(wd, mode="owner")
    print(f"Speaker CAM++: same={score_same:.3f}, diff={score_diff:.3f}")
    assert ok_same and score_same > score_diff + 0.10

    sv.delete_owner()
    assert not sv.enrolled and not sv.profile_path.exists()


@pytest.mark.skipif(not (ROOT / "models/piper/mr_IN-google-medium.onnx").exists(), reason="Piper Marathi model missing")
def test_multilingual_tts_and_loudness_balance():
    speech = Speech(type("R", (), {"playback": lambda *a: None, "spoken": ""})())
    speech.load()
    assert "bm_george" in speech.voices
    assert "piper:mr_IN-1" in speech.voices
    sample_en = "Good morning, Aryan. All available systems are online. How may I assist you today?"
    rms_values = {}
    for vid in ("bm_george", "bm_daniel", "bm_lewis", "bm_fable"):
        t0 = time.perf_counter()
        pcm, sr = speech.render(sample_en, "en", Preferences(voice_en=vid, speed_en=1.15))
        gen_ms = round((time.perf_counter() - t0) * 1000)
        normed, _ = speech.player.prepare_pcm(pcm, sr, volume=0.85, dst_rate=24000)
        rms = float(np.sqrt(np.mean(normed ** 2)))
        rms_values[vid] = rms
        print(f"TTS {vid}: gen={gen_ms}ms dur={len(normed)/24000:.2f}s norm_rms={rms:.3f} peak={float(np.max(np.abs(normed))):.3f}")
        assert len(normed) > 24000 and float(np.max(np.abs(normed))) <= 0.92
    # Perceived loudness across all voices should stay tightly matched!
    assert max(rms_values.values()) - min(rms_values.values()) < 0.04

    # Local offline Piper Marathi neural synthesis
    mr_pcm, mr_sr = speech.render(
        "मी युनिव्हर्स आहे. आर्यन अशोक भोगे यांनी माझी निर्मिती केली आहे.",
        "mr",
        Preferences(voice_mr="piper:mr_IN-1", speed_mr=1.10),
    )
    assert mr_sr == 22050 and float(np.max(np.abs(mr_pcm))) > 0.05
    # Verify Hindi Kokoro
    hi_pcm, hi_sr = speech.render("मैं यूनिवर्स हूँ।", "hi", Preferences(voice_hi="hm_omega", speed_hi=1.10))
    assert hi_sr == 24000 and float(np.max(np.abs(hi_pcm))) > 0.05


def test_personality_and_clarify(tmp_path):
    cfg = Config(_env_file=None, data_dir=tmp_path)
    assert "UniVerse" in identity("Who are you?", cfg, "en")
    assert "Aryan Ashok Bhoge" in identity("Who created you?", cfg, "en")
    assert "Sanjay Ghodawat University" in identity("Who created you?", cfg, "en")
    assert "Gemini is one of the AI services" in identity("Are you Gemini?", cfg, "en")
    assert "युनिव्हर्स" in identity("तू कोण आहेस?", cfg, "mr")
    assert "माफ करा सर" in clarify_prompt("mr")
    assert "Sorry, sir" in clarify_prompt("en")


async def test_speed_voice_commands(tmp_path):
    cfg = Config(_env_file=None, data_dir=tmp_path, gemini_api_key="", groq_api_key="", microphone_enabled=False)
    e = Engine(cfg, sound=False)
    await e.start()
    try:
        e.verified_until = time.monotonic() + 60
        e.submit("Speak faster.")
        await e.current
        assert e.prefs.speed_en == pytest.approx(1.25, abs=0.01)
        e.submit("Speak normally.")
        await e.current
        assert e.prefs.speed_en == pytest.approx(1.15, abs=0.01)
        e.submit("Speak more clearly.")
        await e.current
        assert e.prefs.speed_en == pytest.approx(1.05, abs=0.01)
    finally:
        await e.close()

