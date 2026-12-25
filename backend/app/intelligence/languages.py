import re

from app.config import LANGS

_MARATHI_DEV_MARKERS = (
    "मराठी", "मला", "काय", "तुला", "कोणी", "माझ", "सांग", "तुझ", "आहेस", "बनवल",
    "आता", "थांब", "कसे", "कसा", "कशी", "कुठे", "कधी", "पाऊस", "पडेल", "हवामान",
    "पुण्यात", "कोल्हापूर", "वर्धा", "सकाळी", "उद्या", "वाजता", "उठव", "शिकायची",
    "समजावून", "माहिती", "बद्दल", "माझ्या", "तुझ्या", "तुम्ही", "आहोत", "आहेत",
    "नाही", "होय", "नक्कीच", "राहू दे", "जरा थांब", "बोलणं", "नाव", "कोण",
    "प्रोजेक्ट", "स्कोअर", "क्रिकेट", "आजचे", "आजचा", "होते", "करू",
)

_MARATHI_ROMAN_RE = re.compile(
    r"\b(marathi|mala|tula|koni|banavla|banavle|majha|maza|majhi|mazi|tujha|tuza|"
    r"ahes|aahes|aahe|hava|havaman|madhe|sang|sanga|kashi|kasa|kase|konta|konti|"
    r"uthav|sakali|udya|paus|padel|pune|punyat|tham|thamb|nahi|nakkich)\b",
    re.I,
)

_HINDI_DEV_MARKERS = (
    "नमस्ते", "मैं", "मुझे", "मेरा", "मेरी", "आपका", "तुम्हारा", "कौन", "क्या", "कैसे",
    "कैसा", "कैसी", "बताओ", "बताइए", "रुको", "रुक जाओ", "बस करो", "चुप हो जाओ", "हिन्दी",
    "हिंदी", "आज का", "मौसम", "है", "हैं", "हूँ", "हूं", "किया", "बनाया",
)

_HINGLISH_RE = re.compile(
    r"\b(kya|kaisa|kaisi|tumhara|aapka|aaj|subah|baje|batao|bataiye|mera|meri|"
    r"lagao|hai|hain|hoon|kaun|kisne|banaya|ruko|hindi)\b",
    re.I,
)

_MR_DEV_CHARS_RE = re.compile(r"[ळॲऑऱ]")


_KANNADA_ROMAN_RE = re.compile(
    r"\b(kannada|hegiddiya|hegiddira|hegidira|hegide|neenu|naanu|nanna|ninna|"
    r"helu|heli|maadu|maadi|aagide|ilva|havamaana|ivattu|naale|yaake|yavaaga|"
    r"yelli|sari|dhanyavaada|mundu|thumba|yaaru|enu)\b",
    re.I,
)

_EXPLICIT_NATIVE_REQUESTS = (
    ("mr", re.compile(r"मराठीत|मराठी में|in marathi", re.I)),
    ("hi", re.compile(r"हिंदी में|हिन्दी में|in hindi", re.I)),
    ("kn", re.compile(r"ಕನ್ನಡದಲ್ಲಿ|कन्नड़ में|in kannada", re.I)),
    ("en", re.compile(r"इंग्रजीत|अंग्रेज़ी में|अंग्रेजी में|ಇಂಗ್ಲಿಷ್‌ನಲ್ಲಿ|in english", re.I)),
)


def language(text: str, default: str = "en", detected: str | None = None) -> str:
    lower = text.lower()
    for code, name in LANGS.items():
        if re.search(r"\b(?:in|to|speak|use|continue in|reply in|switch to) " + name.lower() + r"\b", lower):
            return code
    for code, pattern in _EXPLICIT_NATIVE_REQUESTS:
        if pattern.search(text):
            return code
    # Kannada native script (U+0C80..U+0CFF) — never confused with Devanagari or English
    if any(0x0C80 <= ord(ch) <= 0x0CFF for ch in text):
        return "kn"
    if _KANNADA_ROMAN_RE.search(lower):
        return "kn"
    if _MARATHI_ROMAN_RE.search(lower):
        return "mr"
    if re.search(r"[\u0900-\u097f]", text):
        # Distinctively Marathi Devanagari letters (ळ, ॲ, ऑ, ऱ) or strong Marathi markers
        if _MR_DEV_CHARS_RE.search(text):
            return "mr"
        mr_hits = sum(1 for tok in _MARATHI_DEV_MARKERS if tok in text)
        hi_hits = sum(1 for tok in _HINDI_DEV_MARKERS if tok in text)
        if re.search(r"(?:^|\s)तू(?:\s|$|[?!.,।])", text):
            mr_hits += 2
        if mr_hits > hi_hits and mr_hits >= 1:
            return "mr"
        if detected == "mr":
            return "mr"
        if hi_hits > mr_hits:
            return "hi"
        if detected == "hi":
            return "hi"
        # Preserve user's active Indic language instead of forcing every Devanagari text to Hindi
        if default in ("mr", "hi"):
            return default
        return "hi"
    if _HINGLISH_RE.search(lower):
        return "hinglish"
    for code, lo in [("bn", 0x980), ("pa", 0xA00), ("gu", 0xA80), ("ta", 0xB80),
                     ("te", 0xC00), ("kn", 0xC80), ("ml", 0xD00), ("ur", 0x600)]:
        if any(lo <= ord(char) < lo + 128 for char in text):
            return code
    return detected if detected in LANGS else default
