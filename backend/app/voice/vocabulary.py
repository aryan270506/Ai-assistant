"""Language hints for local transcription. Keep these short to avoid prompt echoes."""

_HINTS = {
    "mr": "मराठीत बोलताना स्पष्ट उच्चार आणि योग्य शब्दलेखन वापरावे. युनिव्हर्स, आर्यन, पुणे, कोल्हापूर.",
    "hi": "हिंदी में बातचीत। यूनिवर्स, आर्यन, पुणे, कोल्हापुर।",
    "en": "UniVerse, Aryan Ashok Bhoge, Sanjay Ghodawat University, SkillSetu, Raspberry Pi, Gemini, Groq.",
}


def transcription_prompt(language):
    return _HINTS.get(language, "UniVerse, Aryan, युनिव्हर्स, यूनिवर्स.")
