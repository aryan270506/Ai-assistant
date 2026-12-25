"""Speech text normalization, pronunciation dictionary, and smart streaming segmentation."""
from __future__ import annotations

import json
import re
from pathlib import Path

from num2words import num2words

from app.config import ROOT

PREVIEW_SENTENCES = {
    "en": "Good morning, Aryan. All available systems are online. How may I assist you today?",
    "hi": "सुप्रभात आर्यन। सभी सिस्टम ऑनलाइन हैं। आज मैं आपकी क्या सहायता कर सकता हूँ?",
    "mr": "शुभ सकाळ आर्यन. सर्व सिस्टम ऑनलाइन आहेत. आज मी तुम्हाला कशी मदत करू शकतो?",
    "kn": "ಶುಭೋದಯ ಆರ್ಯನ್. ಎಲ್ಲಾ ಸಿಸ್ಟಮ್‌ಗಳು ಆನ್‌ಲೈನ್‌ನಲ್ಲಿವೆ. ಇಂದು ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?",
}

DEFAULT_PRONUNCIATION_EN = {
    "UniVerse": "Universe",
    "UNIVERSE": "Universe",
    "universe": "Universe",
    "Aryan Ashok Bhoge": "Aaryan Ashok Bhogay",
    "Aryan": "Aaryan",
    "Bhoge": "Bhogay",
    "Sanjay Ghodawat University": "Sanjay Ghodawat University",
    "SkillSetu": "Skill Setu",
    "Raspberry Pi": "Raspberry Pi",
    "Gemini": "Gemini",
    "Groq": "Grok",
    "ESP32": "E S P thirty two",
    "Maharashtra": "Maharashtra",
    "Kolhapur": "Kolhapur",
    "Wardha": "Wardha",
    "Pune": "Poonay",
    "Hyderabad": "Hyderabad",
}

DEFAULT_PRONUNCIATION_MR = {
    "UniVerse": "युनिव्हर्स",
    "Aryan Ashok Bhoge": "आर्यन अशोक भोगे",
    "Aryan": "आर्यन",
    "Sanjay Ghodawat University": "संजय घोडावत विद्यापीठ",
    "SkillSetu": "स्किल सेतू",
    "Raspberry Pi": "रास्पबेरी पाय",
    "Gemini": "जेमिनी",
    "Groq": "ग्रॉक",
    "ESP32": "ई एस पी बत्तीस",
    "Maharashtra": "महाराष्ट्र",
    "Kolhapur": "कोल्हापूर",
    "Wardha": "वर्धा",
    "Pune": "पुणे",
    "Hyderabad": "हैदराबाद",
}

DEFAULT_PRONUNCIATION_HI = {
    "UniVerse": "यूनिवर्स",
    "Aryan Ashok Bhoge": "आर्यन अशोक भोगे",
    "Aryan": "आर्यन",
    "Sanjay Ghodawat University": "संजय घोडावत यूनिवर्सिटी",
    "SkillSetu": "स्किल सेतू",
    "Raspberry Pi": "रास्पबेरी पाई",
    "Gemini": "जेमिनी",
    "Groq": "ग्रॉक",
    "ESP32": "ई एस पी बत्तीस",
    "Maharashtra": "महाराष्ट्र",
    "Kolhapur": "कोल्हापुर",
    "Wardha": "वर्धा",
    "Pune": "पुणे",
    "Hyderabad": "हैदराबाद",
}

DEFAULT_PRONUNCIATION_KN = {
    "UniVerse": "ಯುನಿವರ್ಸ್",
    "Aryan Ashok Bhoge": "ಆರ್ಯನ್ ಅಶೋಕ್ ಭೋಗೆ",
    "Aryan": "ಆರ್ಯನ್",
    "Gemini": "ಜೆಮಿನಿ",
    "Groq": "ಗ್ರಾಕ್",
    "Raspberry Pi": "ರಾಸ್ಪ್ಬೆರಿ ಪೈ",
}

_ABBREV_SPELLING = {
    "AI": "A I",
    "API": "A P I",
    "APIs": "A P Is",
    "CPU": "C P U",
    "GPU": "G P U",
    "RAM": "R A M",
    "ROM": "R O M",
    "USB": "U S B",
    "HDMI": "H D M I",
    "LED": "L E D",
    "LCD": "L C D",
    "IoT": "I o T",
    "MQTT": "M Q T T",
    "HTTP": "H T T P",
    "HTTPS": "H T T P S",
    "URL": "U R L",
    "URLs": "U R Ls",
    "SQL": "S Q L",
    "SSD": "S S D",
    "HDD": "H D D",
    "OS": "O S",
    "UI": "U I",
    "UX": "U X",
    "STT": "S T T",
    "TTS": "T T S",
    "VAD": "V A D",
    "AEC": "A E C",
    "DSP": "D S P",
    "SNR": "S N R",
    "NLP": "N L P",
    "LLM": "L L M",
    "LLMs": "L L Ms",
    "GPIO": "G P I O",
    "GPS": "G P S",
    "WiFi": "Wi-Fi",
    "CSE": "C S E",
    "PDF": "P D F",
    "HTML": "H T M L",
    "CSS": "C S S",
    "JS": "JavaScript",
    "TS": "TypeScript",
    "JSON": "Jason",
    "SDK": "S D K",
    "CLI": "C L I",
    "IP": "I P",
    "DNS": "D N S",
    "SSH": "S S H",
    "RPM": "R P M",
    "FPS": "F P S",
}

_UNIT_MAP = [
    ("°C", "degrees Celsius"),
    ("°F", "degrees Fahrenheit"),
    ("km/h", "kilometres per hour"),
    ("m/s", "metres per second"),
    ("dB", "decibels"),
    ("kHz", "kilohertz"),
    ("MHz", "megahertz"),
    ("GHz", "gigahertz"),
    ("Hz", "hertz"),
    ("ms", "milliseconds"),
    ("TB", "terabytes"),
    ("GB", "gigabytes"),
    ("MB", "megabytes"),
    ("KB", "kilobytes"),
    ("kg", "kilograms"),
    ("km", "kilometres"),
    ("cm", "centimetres"),
    ("mm", "millimetres"),
    ("mA", "milliamps"),
    ("m", "metres"),
    ("g", "grams"),
    ("s", "seconds"),
    ("%", "percent"),
]

_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
_MONTH_FULL = {
    "jan": "January", "feb": "February", "mar": "March", "apr": "April",
    "jun": "June", "jul": "July", "aug": "August", "sep": "September",
    "sept": "September", "oct": "October", "nov": "November", "dec": "December",
}

_NON_BREAKING_ABBREVS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
    "a.m", "p.m", "no", "fig", "vol", "eq", "approx", "inc", "ltd", "co", "dept",
}

_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002300-\U000023FF"
    "]+",
    flags=re.UNICODE,
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def load_pronunciation_dict(lang: str = "en", custom_path: Path | None = None) -> dict[str, str]:
    base = dict(
        DEFAULT_PRONUNCIATION_MR if lang == "mr"
        else DEFAULT_PRONUNCIATION_HI if lang == "hi"
        else DEFAULT_PRONUNCIATION_KN if lang == "kn"
        else DEFAULT_PRONUNCIATION_EN
    )
    path = custom_path or (ROOT / "data" / "pronunciation.json")
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                section = data.get(lang)
                if isinstance(section, dict):
                    base.update({str(k): str(v) for k, v in section.items()})
                elif lang == "en":
                    for k, v in data.items():
                        if isinstance(v, str):
                            base[str(k)] = v
        except Exception:
            pass
    return base


def _safe_num2words(raw: str, ordinal: bool = False) -> str:
    clean = raw.replace(",", "").strip()
    if not clean or len(clean) > 15:
        return raw
    try:
        if "." in clean:
            whole, frac = clean.split(".", 1)
            whole_words = num2words(int(whole)) if whole else "zero"
            frac_words = " ".join(num2words(int(ch)) for ch in frac)
            return f"{whole_words} point {frac_words}"
        val = int(clean)
        return num2words(val, to="ordinal" if ordinal else "cardinal")
    except Exception:
        return raw


def _apply_dict(text: str, mapping: dict[str, str]) -> str:
    # Replace longest keys first so multi-word names match before single words.
    for key in sorted(mapping, key=len, reverse=True):
        val = mapping[key]
        if key.isascii() and key[0].isalnum():
            pattern = re.compile(r"\b" + re.escape(key) + r"\b", re.IGNORECASE if key.lower() == "universe" else 0)
            text = pattern.sub(val, text)
        else:
            text = text.replace(key, val)
    return text


def _normalize_summary(lang: str, kind: str) -> str:
    if lang == "mr":
        return {"code": " कोड स्क्रीनवर आहे. ", "table": " तक्ता स्क्रीनवर दिला आहे. ", "json": " डेटा स्क्रीनवर दाखवला आहे. "}[kind]
    if lang == "hi":
        return {"code": " कोड स्क्रीन पर है। ", "table": " तालिका स्क्रीन पर दी गई है। ", "json": " डेटा स्क्रीन पर दिखाया गया है। "}[kind]
    if lang == "kn":
        return {"code": " ಕೋಡ್ ಪರದೆಯ ಮೇಲಿದೆ. ", "table": " ಕೋಷ್ಟಕವನ್ನು ಪರದೆಯ ಮೇಲೆ ತೋರಿಸಲಾಗಿದೆ. ", "json": " ಡೇಟಾವನ್ನು ಪರದೆಯ ಮೇಲೆ ತೋರಿಸಲಾಗಿದೆ. "}[kind]
    return {"code": " Code is on the display. ", "table": " The table is shown on the display. ", "json": " The data is shown on the display. "}[kind]


def _normalize_english(text: str) -> str:
    # Currency: ₹30,000 -> thirty thousand rupees
    currency_map = {"₹": "rupees", "$": "dollars", "£": "pounds", "€": "euros"}
    text = re.sub(
        r"([₹$£€])\s*(\d[\d,]*(?:\.\d+)?)",
        lambda m: f"{_safe_num2words(m[2])} {currency_map[m[1]]}",
        text,
    )
    text = re.sub(r"\b(?:INR|Rs\.?)\s*(\d[\d,]*(?:\.\d+)?)", lambda m: f"{_safe_num2words(m[1])} rupees", text, flags=re.I)
    text = re.sub(r"\bUSD\s*(\d[\d,]*(?:\.\d+)?)", lambda m: f"{_safe_num2words(m[1])} dollars", text, flags=re.I)

    # Time: 10:30 AM -> ten thirty A M
    def _time_sub(m: re.Match) -> str:
        hr = int(m[1])
        mn = int(m[2])
        ampm = " ".join(m[3].upper().replace(".", "")) if m[3] else ""
        if mn == 0:
            spoken_min = "o'clock" if not ampm else ""
        elif mn < 10:
            spoken_min = "oh " + num2words(mn)
        else:
            spoken_min = num2words(mn)
        parts = [num2words(hr)]
        if spoken_min:
            parts.append(spoken_min)
        if ampm:
            parts.append(ampm)
        return " ".join(parts)

    text = re.sub(r"\b(\d{1,2}):(\d{2})(?:\s*(A\.?M\.?|P\.?M\.?))?\b", _time_sub, text, flags=re.I)

    # Dates: 25/12/2026 or December 25, 2026
    text = re.sub(
        rf"\b({_MONTHS})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b",
        lambda m: (
            f"{_MONTH_FULL.get(m[1].lower(), m[1])} {_safe_num2words(m[2], ordinal=True)}"
            + (f" {num2words(int(m[3]))}" if m[3] else "")
        ),
        text,
        flags=re.I,
    )
    text = re.sub(r"\b(\d{1,2})(st|nd|rd|th)\b", lambda m: _safe_num2words(m[1], ordinal=True), text, flags=re.I)

    # Units like 4GB RAM -> four gigabytes of R A M, 25°C -> twenty-five degrees Celsius
    text = re.sub(r"\b(\d+(?:\.\d+)?)\s*GB\s+RAM\b", lambda m: f"{_safe_num2words(m[1])} gigabytes of RAM", text, flags=re.I)
    for unit, spoken_unit in _UNIT_MAP:
        if unit in ("°C", "°F", "%"):
            pattern = r"(\d[\d,]*(?:\.\d+)?)\s*" + re.escape(unit)
        else:
            pattern = r"(\d[\d,]*(?:\.\d+)?)\s*" + re.escape(unit) + r"(?![A-Za-z])"
        text = re.sub(pattern, lambda m, u=spoken_unit: f"{_safe_num2words(m[1])} {u}", text)

    # Math operators between numbers
    text = re.sub(r"(\d)\s*\+\s*(\d)", r"\1 plus \2", text)
    text = re.sub(r"(\d)\s*[×x]\s*(\d)", r"\1 times \2", text)
    text = re.sub(r"(\d)\s*÷\s*(\d)", r"\1 divided by \2", text)
    text = re.sub(r"(\d)\s*=\s*(\d)", r"\1 equals \2", text)
    text = re.sub(r"(\d)\s*\^\s*(\d)", r"\1 to the power of \2", text)

    # Common readable abbreviations
    text = re.sub(r"\bMr\.", "Mister", text)
    text = re.sub(r"\bMrs\.", "Missus", text)
    text = re.sub(r"\bDr\.", "Doctor", text)
    text = re.sub(r"\bProf\.", "Professor", text)
    text = re.sub(r"\be\.g\.", "for example", text, flags=re.I)
    text = re.sub(r"\bi\.e\.", "that is", text, flags=re.I)
    text = re.sub(r"\bvs\.", "versus", text, flags=re.I)
    text = re.sub(r"\betc\.", "etcetera", text, flags=re.I)

    # Pronunciation dictionary (before acronym splitting so ESP32/Groq/etc. match cleanly)
    text = _apply_dict(text, load_pronunciation_dict("en"))

    # Technical acronyms
    for abbr, spoken_abbr in _ABBREV_SPELLING.items():
        text = re.sub(r"\b" + re.escape(abbr) + r"\b", spoken_abbr, text)

    # Remaining numbers (years 1900-2099 stay natural via num2words)
    def _num_sub(m: re.Match) -> str:
        raw = m[0].rstrip(",")
        if re.fullmatch(r"(19|20)\d{2}", raw):
            yr = int(raw)
            if 2000 <= yr <= 2009:
                return num2words(yr)
            return f"{num2words(yr // 100)} {num2words(yr % 100) if yr % 100 else 'hundred'}"
        return _safe_num2words(raw)

    text = re.sub(r"(?<![\w:.])\d[\d,]*(?:\.\d+)?(?![\w:])", _num_sub, text)
    return text


def _normalize_indic(text: str, lang: str) -> str:
    # Devanagari currency / percentage / temperature words
    if lang == "mr":
        text = re.sub(r"₹\s*(\d[\d,]*(?:\.\d+)?)", r"\1 रुपये", text)
        text = re.sub(r"(\d+(?:\.\d+)?)\s*°C", r"\1 अंश सेल्सिअस", text)
        text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 टक्के", text)
    else:
        text = re.sub(r"₹\s*(\d[\d,]*(?:\.\d+)?)", r"\1 रुपये", text)
        text = re.sub(r"(\d+(?:\.\d+)?)\s*°C", r"\1 डिग्री सेल्सियस", text)
        text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 प्रतिशत", text)
    text = _apply_dict(text, load_pronunciation_dict(lang))
    return text


def spoken(text: str, lang: str = "en") -> str:
    """Convert markdown/written AI output into clean, natural spoken text."""
    if not text:
        return ""
    norm_lang = "en" if lang == "hinglish" else lang

    # Replace fenced code blocks with short summary
    text = re.sub(r"(?s)```.*?```", _normalize_summary(norm_lang, "code"), text)
    text = re.sub(r"(?s)```.*$", _normalize_summary(norm_lang, "code"), text)

    # Replace large JSON blocks (>120 chars inside braces)
    if re.search(r"(?s)\{.{120,}\}", text):
        text = re.sub(r"(?s)\{.{120,}\}", _normalize_summary(norm_lang, "json"), text)

    # Replace multi-line markdown tables
    if text.count("|") >= 6 and re.search(r"\|[-:\s|]+\|", text):
        text = re.sub(r"(?m)(?:^\|.*\|$\n?){2,}", _normalize_summary(norm_lang, "table"), text)

    # Markdown links [label](url) -> label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Remove raw URLs, citations [1], HTML tags, inline code ticks, markdown symbols
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\[\d+(?:,\s*\d+)*\]", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[*_~`#>|]+", " ", text)
    # Remove decorative symbols & emojis
    text = _EMOJI_RE.sub(" ", text)
    text = re.sub(r"[•▪▸►◆◇●○★☆✓✔✕✖✗→←↑↓⇒⇐≡≈±]+", " ", text)
    # Replace stray brackets while preserving readable text
    text = re.sub(r"[(){}\[\]]", " ", text)
    # Replace bullet dashes at line starts
    text = re.sub(r"(?m)^\s*[-–—]\s+", "", text)
    # Replace em-dash / en-dash with gentle comma pause
    text = re.sub(r"\s*[–—]+\s*", ", ", text)

    if norm_lang == "en":
        text = _normalize_english(text)
    elif norm_lang in ("mr", "hi"):
        text = _normalize_indic(text, norm_lang)
    elif norm_lang == "kn":
        text = re.sub(r"₹\s*(\d[\d,]*(?:\.\d+)?)", r"\1 ರೂಪಾಯಿಗಳು", text)
        text = re.sub(r"(\d+(?:\.\d+)?)\s*°C", r"\1 ಡಿಗ್ರಿ ಸೆಲ್ಸಿಯಸ್", text)
        text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 ಶೇಕಡ", text)
        text = _apply_dict(text, load_pronunciation_dict("kn"))
    else:
        text = _apply_dict(text, load_pronunciation_dict("en"))

    # Collapse repeated punctuation & stray spaces before punctuation
    text = re.sub(r"([!?.,।])\1+", r"\1", text)
    text = re.sub(r"\s+([!?.,।;:])", r"\1", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = " ".join(text.split())
    return text.strip()


def split_sentences(buffer: str, flush: bool = False) -> tuple[list[str], str]:
    """Incrementally split streaming text into complete spoken sentences.

    Avoids breaking at abbreviations (Dr., Mr., e.g.), decimals (3.14), or numbered list markers.
    """
    phrases: list[str] = []
    start = 0
    length = len(buffer)
    i = 0
    while i < length:
        ch = buffer[i]
        # Newline boundary
        if ch == "\n":
            segment = buffer[start:i].strip()
            if segment:
                phrases.append(segment)
            start = i + 1
            i += 1
            continue
        if ch in ".!?।":
            # Look ahead to ensure boundary (whitespace or end when flushing)
            if i + 1 < length and buffer[i + 1].isspace():
                if ch == ".":
                    # Avoid splitting decimal numbers or ellipsis
                    if i > 0 and buffer[i - 1].isdigit() and (i + 1 < length and buffer[i + 1].isdigit()):
                        i += 1
                        continue
                    # Look back for the token before '.'
                    prefix = buffer[start:i].rstrip()
                    last_word = re.split(r"[\s(\[\"'`]+", prefix)[-1].lower() if prefix else ""
                    if last_word in _NON_BREAKING_ABBREVS or (len(last_word) == 1 and last_word.isalpha()):
                        i += 1
                        continue
                    # Numbered list marker like "1. " at start of line/phrase
                    if last_word.isdigit() and len(prefix) <= 3:
                        i += 1
                        continue
                segment = buffer[start : i + 1].strip()
                if len(segment) >= 2:
                    phrases.append(segment)
                start = i + 1
                # Skip trailing whitespace
                while start < length and buffer[start].isspace():
                    start += 1
                i = start
                continue
        i += 1

    remainder = buffer[start:]
    if flush and remainder.strip():
        phrases.append(remainder.strip())
        remainder = ""
    return phrases, remainder


def segment_by_script(text: str, default_lang: str = "en") -> list[tuple[str, str]]:
    """Split mixed-language text into contiguous (segment_text, lang) chunks.

    Only splits when a Devanagari response has a substantial English phrase (2+ letters
    and not just a single short word already handled by pronunciation dict) so mixed
    Marathi-English / Hindi-English responses pronounce English technical terms cleanly.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    base = "en" if default_lang == "hinglish" else default_lang
    has_dev = bool(_DEVANAGARI_RE.search(cleaned))
    has_lat = bool(_LATIN_RE.search(cleaned))
    if not (has_dev and has_lat):
        if has_dev:
            return [(cleaned, base if base in ("mr", "hi") else "hi")]
        return [(cleaned, "en")]

    # Mixed Devanagari + Latin: keep sentence cohesive if Latin portion is tiny (<2 words),
    # otherwise split on script runs preserving punctuation with the preceding run.
    latin_words = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", cleaned)
    if len(latin_words) < 2 and base in ("mr", "hi"):
        return [(cleaned, base)]

    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\s.,'\"/:+-]*[A-Za-z0-9]|[A-Za-z]+|[^\sA-Za-z]+|\s+", cleaned)
    segments: list[tuple[str, str]] = []
    cur_text = ""
    cur_lang = base if base in ("mr", "hi") else "hi"

    for tok in tokens:
        if tok.isspace():
            cur_text += tok
            continue
        if _DEVANAGARI_RE.search(tok):
            tok_lang = base if base in ("mr", "hi") else "hi"
        elif _LATIN_RE.search(tok):
            tok_lang = "en"
        else:
            # Attach punctuation/numbers to current segment
            cur_text += tok
            continue

        if cur_text.strip() and tok_lang != cur_lang:
            segments.append((cur_text.strip(), cur_lang))
            cur_text = tok
            cur_lang = tok_lang
        else:
            cur_text += tok
            cur_lang = tok_lang

    if cur_text.strip():
        segments.append((cur_text.strip(), cur_lang))
    return segments

