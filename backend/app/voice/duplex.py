"""Full-duplex conversational turn-taking manager.

Separates conversational state, intent classification, pause/resume buffering,
backchannel rejection, hesitation detection, and spoken-history echo tracking
from raw audio DSP and TTS synthesis.
"""
from __future__ import annotations

from collections import deque
from difflib import SequenceMatcher
import logging
import re
import time
from typing import Literal

log = logging.getLogger("universe.voice.duplex")

TurnIntent = Literal[
    "none",
    "interrupt_stop",
    "interrupt_pause",
    "resume_continue",
    "backchannel",
    "hesitation",
    "repeat_explain",
    "speed_command",
    "new_turn",
]

_STOP_RE = re.compile(
    r"^(?:please )?(?:stop(?: speaking| talking| now)?|enough|cancel|be quiet|quiet|shut up|"
    r"रुको|रुक जाओ|बस करो|चुप हो जाओ|चुप|"
    r"थांब|बस कर|बोलणं थांबव|राहू दे|"
    r"ನಿಲ್ಲಿಸು|ನಿಲ್ಲಿಸಿ|ಸಾಕು|ಮಾತು ನಿಲ್ಲಿಸು)(?:[\s,।.!?]+|$)",
    re.I,
)

_PAUSE_RE = re.compile(
    r"^(?:please )?(?:wait(?: a (?:sec|second|moment|minute))?|hold on|pause(?: that)?|one (?:sec|second|moment)|"
    r"जरा रुको|एक मिनट|थोड़ा रुको|"
    r"जरा थांब|एक मिनिट|थोडं थांब|"
    r"ಒಂದು ಕ್ಷಣ|ಸ್ವಲ್ಪ ತಡಿ|ತಡಿ)(?:[\s,।.!?]+|$)",
    re.I,
)

_CONTINUE_RE = re.compile(
    r"^(?:continue|go on|keep going|carry on|resume|please continue|go ahead|"
    r"आगे बताओ|आगे बोलो|जारी रखो|चलाओ|"
    r"पुढे सांग|पुढे बोल|चालू ठेव|सुरू ठेव|"
    r"ಮುಂದುವರಿಸು|ಮುಂದುವರಿಸಿ|ಮುಂದೆ ಹೇಳು)[!?.।,\s]*$",
    re.I,
)

_REPEAT_RE = re.compile(
    r"^(?:(?:can you |please )?(?:repeat|explain)(?: that| it)?(?: again)?|"
    r"say that again|what did you say|come again|pardon|"
    r"फिर से (?:बताओ|बोलो|समझाओ)|दोबारा बताओ|"
    r"पुन्हा सांग|परत सांग|पुन्हा समजावून सांग|"
    r"ಮತ್ತೆ ಹೇಳು|ಮತ್ತೆ ಹೇಳಿ|ಪುನಃ ಹೇಳು)[!?.।,\s]*$",
    re.I,
)

_SPEED_RE = re.compile(
    r"^(?:speak (?:faster|slowly|slower|normally|more clearly)|"
    r"(?:increase|decrease) (?:your )?speaking speed)[!?.।,\s]*$",
    re.I,
)

# Short listener affirmations that must NOT falsely barge-in / cancel TTS
_BACKCHANNEL_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|ok|okay|alright|right|sure|got it|i see|uh[\s-]*huh|mm[\s-]*hmm|"
    r"hmm+|aha|nice|good|great|cool|fine|"
    r"haan|han|accha|theek hai|thik hai|sahi hai|ji|"
    r"हाँ|हां|अच्छा|ठीक है|जी|सही|"
    r"हो|होय|बरोबर|छान|ठीक आहे|अच्छा|हं|"
    r"ಹೌದು|ಸರಿ|ಚೆನ್ನಾಗಿದೆ|ಹೂಂ)[!?.।,\s]*$",
    re.I,
)

# Trailing hesitations mean the user has NOT finished their thought yet
_HESITATION_END_RE = re.compile(
    r"(?:\b(?:um+|uh+|er+|ah+|hmm+|like|well|so|and|but|or|because|actually|"
    r"let me think|wait a second|meaning|uhh)\s*[.…,\-]*|"
    r"(?:अं|म्हणजे|आणि|पण|तर|किंवा|मतलब|और|लेकिन)\s*[.…,\-]*)$",
    re.I,
)


def _norm(text: str) -> str:
    return re.sub(r"[^\w\u0900-\u0963]+", " ", text.lower()).strip()


class DuplexTurnManager:
    """Tracks full-duplex conversational state across simultaneous listen/speak."""

    def __init__(self, spoken_history_size: int = 8, echo_window_s: float = 12.0):
        self.echo_window_s = echo_window_s
        self.spoken_history: deque[tuple[float, str]] = deque(maxlen=spoken_history_size)
        self.paused_phrases: deque[str] = deque(maxlen=32)
        self.paused_lang: str = "en"
        self.last_answer: str = ""
        self.last_question: str = ""
        self.turn_state: str = "idle"
        self.last_intent: TurnIntent = "none"
        self.backchannels_ignored: int = 0
        self.interrupts_confirmed: int = 0
        self.echo_rejected: int = 0
        self.last_barge_in_ms: int | None = None

    def record_spoken(self, text: str) -> None:
        cleaned = _norm(text)
        if cleaned:
            self.spoken_history.append((time.monotonic(), cleaned))

    def is_self_echo(self, text: str) -> bool:
        """Check whether a transcript matches recently spoken assistant output."""
        phrase = _norm(text)
        if not phrase:
            return False
        raw = text.strip()
        # Never treat explicit stop/pause commands as self-echo
        if _STOP_RE.match(raw) or _PAUSE_RE.match(raw):
            return False
        # Do not suppress explicit user correction/question starts as echo
        is_user_lead = bool(re.match(
            r"^(?:no|actually|instead|sorry|why|how|what|who|when|where|can you|could you|"
            r"नहीं|नाही|अरे|मला|मुझे|पण|लेकिन|काय|क्या)\b",
            raw,
            re.I,
        ))
        now = time.monotonic()
        phrase_tokens = [tok for tok in phrase.split() if len(tok) >= 3]
        for ts, spoken_norm in list(self.spoken_history):
            if now - ts > self.echo_window_s:
                continue
            if len(phrase) >= 6 and phrase in spoken_norm:
                self.echo_rejected += 1
                log.debug("echo_rejected reason=substring phrase=%r", phrase[:60])
                return True
            if len(phrase) >= 8 and SequenceMatcher(None, phrase, spoken_norm).ratio() > 0.84:
                self.echo_rejected += 1
                log.debug("echo_rejected reason=fuzzy phrase=%r", phrase[:60])
                return True
            # Handle slightly garbled echo fragments from longer spoken sentences
            if not is_user_lead and len(phrase_tokens) >= 3:
                spoken_tokens = set(spoken_norm.split())
                overlap = sum(1 for tok in phrase_tokens if tok in spoken_tokens) / len(phrase_tokens)
                if overlap >= 0.67:
                    self.echo_rejected += 1
                    log.debug("echo_rejected reason=token_overlap=%.2f phrase=%r", overlap, phrase[:60])
                    return True
        return False

    def classify(self, text: str, assistant_speaking: bool = False) -> tuple[TurnIntent, str]:
        """Classify utterance intent and return (intent, remainder_text)."""
        raw = text.strip()
        if not raw:
            return "none", ""

        # Check explicit pause/wait vs hard stop first
        m_pause = _PAUSE_RE.match(raw)
        if m_pause:
            rem = raw[m_pause.end():].strip()
            self.last_intent = "interrupt_pause"
            return "interrupt_pause", rem

        m_stop = _STOP_RE.match(raw)
        if m_stop:
            rem = raw[m_stop.end():].strip()
            self.last_intent = "interrupt_stop"
            return "interrupt_stop", rem

        if _CONTINUE_RE.match(raw):
            self.last_intent = "resume_continue"
            return "resume_continue", ""

        if _REPEAT_RE.match(raw):
            self.last_intent = "repeat_explain"
            return "repeat_explain", ""

        if _SPEED_RE.match(raw):
            self.last_intent = "speed_command"
            return "speed_command", raw

        # Backchannel only suppresses barge-in while UniVerse is actively speaking
        if assistant_speaking and _BACKCHANNEL_RE.match(raw):
            self.backchannels_ignored += 1
            self.last_intent = "backchannel"
            return "backchannel", ""

        if _HESITATION_END_RE.search(raw) and len(raw.split()) <= 8:
            self.last_intent = "hesitation"
            return "hesitation", raw

        self.last_intent = "new_turn"
        return "new_turn", raw

    def adaptive_silence_ms(self, text_hint: str, voiced_blocks: int, base_ms: int, long_ms: int) -> int:
        """Extend end-of-speech pause when user hesitates or speaks a long sentence."""
        if text_hint and _HESITATION_END_RE.search(text_hint.strip()):
            return max(long_ms + 400, 1600)
        if voiced_blocks > 125:
            return long_ms
        return max(850, base_ms)

    def save_paused(self, remaining_phrases: list[str], lang: str) -> None:
        self.paused_phrases.clear()
        for phrase in remaining_phrases:
            if phrase and phrase.strip():
                self.paused_phrases.append(phrase.strip())
        self.paused_lang = lang
        if self.paused_phrases:
            self.turn_state = "paused_reply"

    def pop_paused(self) -> tuple[list[str], str]:
        phrases = list(self.paused_phrases)
        lang = self.paused_lang
        self.paused_phrases.clear()
        return phrases, lang

    def clear_session(self) -> None:
        self.paused_phrases.clear()
        self.spoken_history.clear()
        self.last_answer = ""
        self.last_question = ""
        self.turn_state = "idle"
        self.last_intent = "none"

    def status(self) -> dict:
        return {
            "turnState": self.turn_state,
            "lastIntent": self.last_intent,
            "backchannelsIgnored": self.backchannels_ignored,
            "interruptsConfirmed": self.interrupts_confirmed,
            "echoRejected": self.echo_rejected,
            "pausedPhrases": len(self.paused_phrases),
            "lastBargeInMs": self.last_barge_in_ms,
        }

