# Audio implementation status — UniVerse AI Assistant

Updated after the comprehensive voice intelligence and audio system overhaul.

## Root causes identified

1. **Quiet, unbalanced voice loudness & per-sentence gaps**: Kokoro voices varied by >2x in RMS (`bm_lewis` 0.067 vs `hm_omega` 0.160), causing weak intelligibility on small speakers and sudden volume jumps across languages. Playback also opened/closed a separate `sounddevice.OutputStream` per sentence and synthesized sentences serially, causing pops, cut-off edges, and noticeable pauses.
2. **Broken mixed-language routing & 540-char truncation**: `Engine.turn()` locked `voice_lang` on the first phrase of a response and silently truncated spoken responses after 540 characters. Lines containing `|` were dropped.
3. **Missing Marathi neural voice**: Kokoro does not support Marathi and this Mac has no native Marathi `say` voice, so Marathi fell back to robotic `espeak-ng`.
4. **Weak Marathi STT & hardcoded Hindi Devanagari assumptions**: `whisper-base` frequently misrecognized Marathi. `identity.py` also missed common Marathi markers (e.g. `"आज पुण्यात पाऊस पडेल का?"`), defaulting unmatched Devanagari to Hindi.
5. **No real DSP noise suppression or acoustic echo cancellation**: Capture used only a low amplitude gate (`0.000012` mean-square) and a correlation check that zeroed the whole block (breaking double-talk). No high-pass filter, no adaptive noise floor calibration, no Wiener/spectral denoiser.
6. **No speaker verification**: Neither owner-only enrollment nor temporary active-speaker tracking existed.
7. **Repeated TLS handshakes & naive sentence splitting**: `Providers._send()` created a new `httpx.AsyncClient` on every request, and `turn()` split on raw `[.!?।]` (breaking `Dr.`, `3.14`, `10:30 A.M.`, etc.).
8. **Outdated `.env` defaults**: `CREATOR_NAME` / `OWNER_NAME` were set to `Aryan Bhoge` instead of `Aryan Ashok Bhoge`, and `SILENCE_MS` was `800`.

## Implemented in this overhaul

- **Voice & TTS engine (`backend/app/voice/speech.py`, `backend/app/voice/piper_phonemize.py`)**:
  - Per-language voice routing: `voice_en`, `voice_hi`, `voice_mr` (legacy `voice` retained for backwards compatibility).
  - English local default: **Kokoro `bm_george`** (British male). Also selectable: `bm_daniel`, `bm_lewis`, `bm_fable`, macOS `Daniel`, and optional online neural `edge:en-GB-RyanNeural`, `edge:en-GB-ThomasNeural`.
  - Hindi local default: **Kokoro `hm_omega`** (Hindi male). Also selectable: `hm_psi`, macOS `Lekha`, and optional online neural `edge:hi-IN-MadhurNeural`.
  - Marathi neural voices: **Default `edge:mr-IN-ManoharNeural`** (native Marathi male online neural voice; sends only spoken reply text, never mic audio) with automatic local offline neural fallback to **Piper `mr_IN-google-medium`** (`piper:mr_IN-1` lowest pitch 189.3 Hz, `piper:mr_IN-0`, `piper:mr_IN-4`). eSpeak-ng is explicit last-resort only with warning.
  - Concurrent phrase synthesis pipelining (synthesizes phrase N+1 while phrase N plays).
  - Mixed-language script segmentation routes English technical phrases and Devanagari segments to their native voices.
  - Voice comparison feature in Settings previews any available candidate voice with `"Good morning, Aryan. All available systems are online. How may I assist you today?"` (plus native HI/MR sentences).
- **Authoritative audio playback manager (`backend/app/voice/player.py`)**:
  - Single continuous `sounddevice.OutputStream` manager with queue depth tracking, cancellation, pre-buffering, graceful stream recovery, and underrun counting.
  - High-quality polyphase resampling (`scipy.signal.resample_poly`), leading/trailing silence trimming with 28 ms protective padding, active-region RMS loudness normalization, soft-knee peak limiting (`0.92`), and 5 ms Hann fade-in/out ramps.
  - Synchronized echo-reference feed to AEC and real speaker-audio FFT meter feed to the particle sphere.
- **Text normalization & smart segmentation (`backend/app/voice/normalizer.py`)**:
  - Configurable pronunciation dictionary (`UniVerse`, `Aryan`, `Aryan Ashok Bhoge`, `Sanjay Ghodawat University`, `SkillSetu`, `Raspberry Pi`, `Gemini`, `Groq`, `ESP32`, `Maharashtra`, `Kolhapur`, `Wardha`, `Pune`, `Hyderabad`, overridable via `backend/data/pronunciation.json`).
  - Converts currency (`₹30,000`), temperature (`25°C`), storage/units (`4GB RAM`), dates, times (`10:30 AM`), percentages (`85%`), math expressions, and acronyms (`AI`, `API`, `CPU`, `GPU`, etc.).
  - Strips markdown, URLs, citations, HTML, brackets, emojis, repeated punctuation; replaces large code blocks, tables, and JSON with concise spoken summaries.
  - Incremental `split_sentences()` avoids splitting on abbreviations (`Dr.`, `Mr.`, `e.g.`, `A.M.`), decimal numbers (`3.14`), and list markers (`1. `).
- **DSP, noise suppression & acoustic echo cancellation (`backend/app/voice/dsp.py`)**:
  - Stateful 2nd-order 80 Hz Butterworth high-pass filter (removes fan/AC rumble and DC offset).
  - Adaptive noise floor calibration (3 s startup + continuous slow tracking) and gentle Wiener-like spectral suppression with -16 dB gain floor to preserve consonant clarity.
  - Synchronized playback-reference NLMS acoustic echo canceller with cross-correlation delay estimation, Geigel-style double-talk detection, and soft residual suppression.
- **Speaker verification (`backend/app/voice/speaker.py`)**:
  - Pure ONNX Runtime **WeSpeaker CAM++ LM** (`wespeaker_en_voxceleb_CAM++_LM.onnx`, 28 MB, 512-dim embeddings, zero PyTorch).
  - Local enrollment (`backend/data/owner-voice.json`, `0o600` permissions, embeddings only—raw audio is discarded).
  - Modes: `off`, `owner` (Owner Only), and `active` (Active Speaker, temporary embedding cleared when conversation ends).
  - Clearly documented as a convenience filter, not cryptographic authentication.
- **Speech recognition, Marathi routing & intelligent interruption (`backend/app/voice/recognition.py`, `backend/app/core/identity.py`)**:
  - Upgraded to multilingual **`whisper-small`** (macOS profile) while preserving **`whisper-base`** for `DEVICE_PROFILE=raspberry_pi`.
  - Runs in `task="transcribe"` mode with language-aware `initial_prompt`, explicit Marathi/Hindi preference routing, and expanded Marathi Devanagari + Romanized markers.
  - Low-confidence clarification prompts (`"Sorry, sir. Could you repeat that?"` / `"माफ करा सर, तुम्ही पुन्हा सांगू शकाल का?"`).
  - Adaptive end-of-speech timeouts: 850 ms normal, 1200 ms long, 400 ms pre-buffer, 250 ms min speech.
  - Multi-factor interruption gate (VAD threshold + SNR dB + echo rejection + speaker verification + explicit EN/HI/MR stop commands; optional natural interruption mode).
- **Latency & device profiles (`backend/app/providers/manager.py`, `backend/app/config.py`, `backend/app/core/engine.py`)**:
  - Persistent `httpx.AsyncClient` connection pooling in `Providers`.
  - `DEVICE_PROFILE=macos|raspberry_pi` selects appropriate Whisper model and CPU threads.
  - Per-language speed settings (`speed_en=1.15`, `speed_hi=1.10`, `speed_mr=1.10`, range `0.8–1.6`, presets: Relaxed / Normal / Fast / Very Fast) and voice commands (`"Speak faster."`, `"Speak slowly."`, `"Speak normally."`, `"Speak more clearly."`).
- **UI Settings & developer diagnostics (`src/screens/SettingsScreen.tsx`, `src/components/controls/DeveloperPanel.tsx`, `src/services/connection.ts`)**:
  - Existing touchscreen UI design and dotted particle sphere preserved unchanged.
  - Added per-language voice selection, voice comparison buttons, speed presets/sliders, noise suppression / echo cancellation toggles, 3s calibration button, speaker enrollment / test / delete controls, interruption controls, and live developer diagnostics (hidden behind `D` key and Settings toggle).

## Dependencies installed & models added

- Python packages (`backend/.venv`): `scipy==1.18.1`, `edge-tts==7.4.2` (plus transitive deps: `aiohttp`, `aiohappyeyeballs`, `aiosignal`, `frozenlist`, `multidict`, `propcache`, `tabulate`, `yarl`).
- Models downloaded locally under `backend/models/`:
  - `whisper-small/` (461 MB, `Systran/faster-whisper-small`)
  - `piper/mr_IN-google-medium.onnx` + `.onnx.json` (73 MB, local offline neural Marathi TTS)
  - `speaker/wespeaker_en_voxceleb_CAM++_LM.onnx` (28 MB, local speaker verification)

## Measured results & automated tests

- **Backend pytest**: **68 passed** (`test_backend.py`, `test_speech.py`, `test_voice_overhaul.py`).
- **Frontend**: 3/3 unit tests passed (`tests/sphere.test.mjs`), ESLint clean, `tsc --noEmit` clean, Vite production build succeeded.
- **Kokoro TTS benchmarks (after loudness normalization & soft limiting)**:
  - `bm_george`: gen 722 ms, dur 5.17 s, norm RMS 0.102, peak 0.636
  - `bm_daniel`: gen 692 ms, dur 4.29 s, norm RMS 0.102, peak 0.683
  - `bm_lewis`: gen 717 ms, dur 5.13 s, norm RMS 0.089, peak 0.913
  - `bm_fable`: gen 966 ms, dur 4.92 s, norm RMS 0.089, peak 0.755
- **Speaker verification (`WeSpeaker CAM++ LM`)**: same speaker cosine `0.905` vs different British male speaker `0.714` (`+0.191` separation).
- **STT + Marathi TTS round-trip (`whisper-small`)**:
  - EN (`bm_george`): 1907 ms, `en`, conf `0.85` -> `"Hello UniVerse, Introduce Yourself."`
  - EN (`bm_daniel`): 1911 ms, `en`, conf `0.91` -> `"Hello UniVerse, what time is it?"`
  - MR (`edge:mr-IN-ManoharNeural`): tts 1147–1378 ms, stt 981–1065 ms, `mr`, conf `0.62–0.75`
  - MR (`piper:mr_IN-1` offline): stt 1017 ms, `mr`, conf `0.53`
  - HI (`hm_omega`): stt 995 ms, `hi`, conf `0.69`

## Remaining limitations & manual tests required

- **Physical listening and room acoustics tests were NOT executed** inside this automated environment (macOS audio devices returned `[-1, -1]` in the sandbox). You must listen through your real MacBook speakers / external Raspberry Pi speakers to pick your preferred English voice (`bm_george` vs `bm_daniel` vs `bm_lewis` vs `bm_fable` vs `Ryan`/`Thomas`) and validate pronunciation, fan noise, keyboard clicks, background conversations, double-talk echo cancellation, and live interruption feel.
- **No local offline male Marathi neural model**: `piper/mr_IN-google-medium` has 9 speakers with median F0 `189–256 Hz` (predominantly higher-pitched/female; `sid=1` is lowest at `189.3 Hz`). Online `edge:mr-IN-ManoharNeural` provides a native Marathi male voice when internet is available.
- **Raspberry Pi 5 (4 GB RAM) performance is untested** on real hardware. Use `DEVICE_PROFILE=raspberry_pi` in `backend/.env` when deploying to Pi so it selects `whisper-base` and 2 CPU threads.
- **Speaker verification accuracy**: WeSpeaker CAM++ was trained primarily on VoxCeleb (English/multilingual); enroll 5 varied English/Hindi/Marathi samples in a quiet room and tune the threshold slider (`0.58–0.78`) if needed.
- **Restart the running backend server** (`npm run dev:all` or restart PID `45370`) so the live browser session picks up the updated backend code and models.


## Full-duplex voice & autonomous code agent upgrade

- **COLA overlap-add denoiser & silent-mic detection (`backend/app/voice/dsp.py`, `backend/app/voice/recognition.py`)**: Fixed AM-chopping in `NoiseSuppressor` with 50% overlap-add `sqrt(Hann)` windows (VAD restored from `0.504` to `0.867`), prevented speech from poisoning `noise_floor_rms` (`0.04868 → 0.00302`), and added 3 s digital-silence detection for macOS Microphone TCC permission issues.
- **Full-duplex turn-taking manager (`backend/app/voice/duplex.py`)**: Added continuous listen-while-speaking turn classification (`interrupt_stop`, `interrupt_pause`, `resume_continue`, `backchannel`, `hesitation`, `repeat_explain`, `speed_command`, `new_turn`), faster ~450 ms barge-in checks while speaking, backchannel immunity (`yeah`, `okay`, `mm-hmm`, `हो`, `अच्छा`, etc.), hesitation timeout extension (`≥ 1600 ms`), spoken-history self-echo rejection, pause/resume phrase buffer (`"wait"` → `"continue"`, `"जरा थांब"` → `"पुढे सांग"`), and `"explain again"` / `"repeat that"` replay.
- **Secure autonomous code agent (`backend/app/agent/self_improve.py`)**:
  - Inspects backend, frontend, tests, docs, dependencies, and architecture while strictly blocking `.env`, credentials, `data/`, `models/`, `.git/`, and path traversal.
  - Uses existing Gemini (primary) / Groq (fallback) `Providers` to propose targeted patches and optional language-migration trade-off analyses (MacBook M4 & Raspberry Pi 5 4 GB RAM).
  - Enforces security guardrails (blocks `shell=True`, `eval`, `exec`, `os.system`, wildcard CORS/host, `sudo`, `chmod 777`, and removing `TrustedHostMiddleware`/`compare_digest`/`resolve()`/`sensitive()`/`protected()`). Flags core runtime files.
  - Stages inside an isolated `git worktree` (when `.git` is present) or isolated copy sandbox (when not), runs real `py_compile`, `pytest`, `tsc --noEmit`, frontend tests, and security scans.
  - Requires authenticated owner approval before atomic apply; saves SHA-256 backup snapshots (`0o600`) in `backend/data/agent_backups/` with persistent history and one-click byte-exact rollback (including deleting newly created files).
- **UI & docs**: Added **Autonomous code agent** controls inside owner-unlocked Settings (`src/screens/SettingsScreen.tsx`) and live full-duplex metrics in `DeveloperPanel.tsx` without altering the main touchscreen layout or particle sphere. Updated `docs/RASPBERRY_PI.md`.
