"""Small isolated synchronous renderer for languages without a system voice."""
import ctypes as c
import sys
from pathlib import Path
import wave
from espeakng_loader import get_data_path, load_library

lib = load_library()
rate = lib.espeak_Initialize(2, 0, str(Path(get_data_path()).parent).encode(), 0)
if rate <= 0 or lib.espeak_SetVoiceByName(sys.argv[1].encode()) != 0:
    raise SystemExit(1)
lib.espeak_SetParameter(1, int(sys.argv[2]), 0)
pcm = bytearray()


@c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_int, c.c_void_p)
def collect(samples, length, events):
    if samples:
        pcm.extend(c.string_at(samples, length*2))
    return 0


lib.espeak_SetSynthCallback(collect)
data = sys.stdin.buffer.read() + b"\x00"
lib.espeak_Synth(data, len(data), 0, 1, 0, 1, None, None)
lib.espeak_Synchronize()
if not pcm:
    raise SystemExit(2)
with wave.open(sys.stdout.buffer, "wb") as audio:
    audio.setparams((1, 2, rate, 0, "NONE", ""))
    audio.writeframes(pcm)
