"""Isolated espeak-ng text-to-IPA helper so Piper never shares global C state with Kokoro."""
import ctypes as c
from pathlib import Path
import sys

from espeakng_loader import get_data_path, load_library

voice = sys.argv[1] if len(sys.argv) > 1 else "mr"
text = sys.stdin.buffer.read().decode("utf-8", errors="ignore").strip()
if not text:
    raise SystemExit(0)

lib = load_library()
rate = lib.espeak_Initialize(2, 0, str(Path(get_data_path()).parent).encode(), 0)
if rate <= 0 or lib.espeak_SetVoiceByName(voice.encode()) != 0:
    raise SystemExit(1)

lib.espeak_TextToPhonemes.restype = c.c_char_p
lib.espeak_TextToPhonemes.argtypes = [c.POINTER(c.c_void_p), c.c_int, c.c_int]

# Phonemize line/clause chunks preserving punctuation markers
buf = c.create_string_buffer(text.encode("utf-8"))
ptr = c.c_void_p(c.addressof(buf))
chunks = []
while ptr.value:
    p = lib.espeak_TextToPhonemes(c.byref(ptr), 1, 2)
    if not p:
        break
    chunks.append(p.decode("utf-8", errors="ignore"))

sys.stdout.write(" ".join(chunks))

