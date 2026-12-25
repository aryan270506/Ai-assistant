# UniVerse

A local touchscreen assistant by Aryan Ashok Bhoge, a Computer Science and Engineering student at Sanjay Ghodawat University, India. Its default screen is the existing 3,500-point WebGL cloud. A loopback Python service handles voice, commands, scheduling, and opt-in cloud requests.

## Start here

The Mac workspace has been set up with Python 3.12.16, Node 22.23.2 and npm 12.0.2. From the project root run

```sh
npm run dev:all
```

Open [UniVerse](http://127.0.0.1:5173/). Use browser fullscreen for an edge-to-edge display. One command runs Vite and FastAPI. Keep the terminal open. Press **Ctrl+C** to stop both. If a previous session is running, use that session or stop it before relaunching. A browser refresh does not restart the Python service.

For a new checkout with Python 3.12 and Node 22.18+ in the 22 series installed, run

```sh
npm ci
bash backend/scripts/install.sh
npm run dev:all
```

The installer uses uv when available and otherwise uses venv and pip. It installs pinned dependencies into `backend/.venv`, copies the example only when the local environment file is missing, and downloads about 267 MiB of public speech model assets. It does not change OS startup settings. Review the [implementation status](IMPLEMENTATION_STATUS.md) for test results and limitations.

### Enable hands-free use

1. Open Settings. Read the eight-digit code in [backend/data/owner-code.txt](backend/data/owner-code.txt) locally and enter it on the touchscreen. The backend generates this private file on first startup. Never send the code in chat.
2. Enable **Hands-free microphone**. Allow microphone permission for the app launching Python if macOS asks. In System Settings, check Privacy & Security → Microphone if access was previously denied. Choose your input and output devices if needed.
3. Wait for the microphone indicator and say **Hello UniVerse** or **Hello UniVerse, what time is it?** The backend listens for the wake phrase whenever capture is enabled, including when the screen is closed. The short pre-buffer lives in RAM.
4. Speak follow-ups within 30 seconds by default. Say **Stop speaking** to cancel, or start a replacement request. **Go to sleep**, **Stop listening**, **Goodbye**, and **That's all** end the session while leaving wake detection enabled. Disable the microphone in Settings to stop capture. The privacy-off control is available even while locked.
5. Tap the answer at the top to read the full text or open a source. The nine dots beside Listening and Speaking grow with the actual signal and shrink back in silence. The sphere remains free to expand. Tap the cloud for a ripple.

The wake phrase identifies a command, never the speaker. Unlock is a short physical-access session for a trusted room, with a three-minute maximum. Ending the conversation, locking, disconnecting the owner display, or inactivity after a turn clears owner access. Anyone within earshot during an unlocked session may issue commands. Lock before leaving. Voice biometrics are not implemented. Settings includes an optional startup greeting, language, speed, volume, sensitivity, voice, device selection, city, microphone, timeout, web and camera controls. Device preferences persist in SQLite. Graphics and developer controls are local to the page.

### Provider setup

Edit [backend/.env](backend/.env) locally. Keep keys out of source control, frontend files, shell history and screenshots. The project uses the providers' documented streaming HTTP interfaces through HTTPX. No OpenAI account or key is involved.

| Variable | Purpose |
| --- | --- |
| GEMINI_API_KEY | Create a key in [Google AI Studio](https://aistudio.google.com/apikey) for a project with free-tier access and enter it here. Required for Gemini image analysis. |
| GROQ_API_KEY | Create a key in [Groq Console](https://console.groq.com/keys) for a free account. Works as the sole conversational provider if Gemini is empty. |
| GEMINI_MODEL | Defaults to [gemini-3.1-flash-lite](https://ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite). |
| GROQ_MODEL | Defaults to [openai/gpt-oss-20b](https://console.groq.com/docs/model/openai/gpt-oss-20b) on Groq. |
| PRIMARY_AI_PROVIDER, FALLBACK_AI_PROVIDER | Defaults are gemini and groq. The vision path only uses Gemini. |
| TEMPERATURE, MAX_TOKENS, PROVIDER_TIMEOUT | Defaults are 0.4, 1024 generated tokens and 18 seconds per attempt. |
| DEFAULT_TIMEZONE, DEFAULT_LANGUAGE | Asia/Kolkata and en. Device preferences take precedence after saving. |
| MICROPHONE_ENABLED, ENABLE_MEMORY, ENABLE_WEB_SEARCH, ENABLE_CAMERA | The first sets the initial capture preference. The other three are backend ceilings. Changing a ceiling does not grant a prior opt-out. |
| WAKE_PHRASE, WAKE_WORD_MODEL_PATH, WHISPER_PATH | Local phrase, optional trained ONNX classifier, local multilingual model directory. |
| SILENCE_MS, WAKE_COOLDOWN | 800 ms of silence and a 2.5 second cooldown. |
| WEATHER_CITY, SEARXNG_URL | Optional initial location and trusted SearXNG base URL. Set your actual city in Settings. |
| BACKEND_HOST, BACKEND_PORT | Loopback only, normally 127.0.0.1 and 8000. If you change the port, match VITE_BACKEND_PORT in a root .env.local. |
| SERIAL_PORT, MQTT_HOST | Optional trusted local telemetry sources. Empty values keep external bridges off. |

See [the complete example](backend/.env.example). Restart the backend after editing. Check Settings for missing, configured, online, rate-limited or unavailable status. Configured means the key exists. A successful live call is required to demonstrate access. Quotas and regional availability vary. Check [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing) and [Groq limits](https://console.groq.com/docs/rate-limits). Use free-tier accounts without billing. The app cannot detect billing agreements or enforce provider-side spending caps. No paid subscription is required by the local features.

On temporary failures UniVerse can retry with bounded backoff or switch providers. It preserves the message context. It stops on refusals, policy errors or partly displayed answers. Function calls are limited to validated arithmetic. Other actions are routed locally from the user's words. Retrieved webpages and model output cannot execute system commands.

### Data flow and privacy

- The backend owns the normal microphone. Audio stays in memory and undergoes local voice detection, recognition and spectrum analysis. There is no cloud transcription path. Before wake, no audio or transcript goes to a provider.
- After activation, cloud conversation may send text, recent turns and system instructions to the configured provider. Research sends the query to data sources, and source excerpts may accompany a model request. Free-tier providers may retain submitted data. Avoid secrets. Sensitive-text filtering is heuristic.
- The camera button starts a local preview only after permission. Voice requests such as “What am I holding?” open the review step. Confirm **Send frame to Gemini** to send a single JPEG. The backend validates dimensions, re-encodes the frame, and does not save it. Preview stops on close, backgrounding, expiry or after one minute. Browser camera permission is separate from microphone permission.
- The private database is local and unencrypted. Filesystem permissions restrict access to the local account. The owner code is stored as a private local file. This is not a multi-user security boundary. The dev server denies backend files. Never expose either server to a LAN or proxy the WebSocket publicly.
- Persistent history requires owner access and memory enabled. Personal notes and explicit memories are handled locally. Memory and conversation deletion are separate. Confirm deletion in Settings. Delete all clears app records and resets preferences. It keeps the owner code, configured identity, model files and provider credentials. This is logical deletion, not a secure erase of system backups.
- The assistant does not send messages, make purchases, install updates or actuate appliances.

## Voice examples

| Say | Behavior |
| --- | --- |
| Who are you? Who created you? | Local identity, independent of model and saved memories |
| Tumhara naam kya hai? / तुला कोणी तयार केले? | Offline identity in Hinglish or Marathi |
| What time is it? / Calculate 12 times 7 | Local clock and bounded arithmetic |
| Convert 2 km to m / Convert 100 dollars into Indian rupees | Local unit conversion or a dated [Frankfurter](https://frankfurter.dev/) reference rate |
| Set a timer for two minutes / Wake me up tomorrow at 7 AM | Persistent local schedule |
| Kal subah 7 baje alarm lagao | Tomorrow morning alarm |
| Remind me to submit my assignment at 5 PM | Owner-only personal reminder |
| Remember that my project is called SkillSetu / What is my project name? | Save and recall an explicit fact in an unlocked session |
| Create a note called project components / Add a task buy milk / Read my notes | Local notes and simple lists |
| Call me Aryan / Continue in English | Owner preferences or a temporary language switch |
| Increase the volume to 70 percent / Set system volume to 40 percent | Assistant level or macOS system level after unlocking |
| How much RAM are you using? / Are you online? | Local metrics or a connectivity probe |
| Weather in Pune | Current [Open-Meteo](https://open-meteo.com/) conditions |
| Explain artificial intelligence in Hindi / Now explain it in Marathi | Provider-backed conversation with recent context |
| Translate good morning into Marathi | Provider-backed translation |
| Search the internet for today's technology news | BBC Technology listings with links and optional model synthesis |
| Compare Raspberry Pi alternatives | Configure broad web search for specific product and price coverage |
| Read the text in front of you | Review and approve a frame for Gemini |

A powered-off machine cannot sound an alarm. The backend checks past-due events when it resumes or restarts. Keep the service and speakers running. A busy assistant can show a notification without speaking it. The deterministic parser understands a limited set of patterns. Ask for a specific number, time, unit or location.

## Models and language coverage

Run `bash backend/scripts/models.sh` to restore missing files. The installer uses [Faster-Whisper base](https://huggingface.co/Systran/faster-whisper-base) with CPU int8 inference, [Silero](https://github.com/snakers4/silero-vad) from the pinned Faster-Whisper distribution, and [Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) with a quantized model and stock voice bank. The default British male voice is bm_george. No actor cloning or movie audio is involved. The voice registry enumerates installed macOS voices, compatible Kokoro voices and tested eSpeak language engines. Discovery does not guarantee successful playback for every voice. Failed voices are skipped until restart.

The supported routing options are English, Hindi, Marathi, Hinglish, Tamil, Telugu, Kannada, Malayalam, Gujarati, Bengali, Punjabi and Urdu. Hinglish uses mixed text and English phonetics for Latin script. Kokoro covers selected English and Hindi voices. macOS and eSpeak NG cover other installed languages with varying quality. Mixed-language accuracy, names, numbers and regional accents require evaluation. Code blocks and raw URLs are filtered from speech. The full text stays available while spoken output is limited to approximately 540 characters.

The default wake path runs local Whisper on speech detected by Silero and checks a phrase at the start. It is not a trained wake-word model. Refer to [custom wake-word training](docs/WAKE_WORD.md) for the optional classifier path. Background music, distance and room echo affect results.

## Research

Without a search server, the default sources are Wikipedia search and BBC world or technology feeds. These do not provide comprehensive live sports, shopping or price search. For broader search set SEARXNG_URL to a trusted [SearXNG installation supporting JSON](https://docs.searxng.org/dev/search_api.html). Query detection selects up to three pages for a quick answer or six for an explicit research or comparison request. The backend ranks hits, checks public IPs, pins the chosen address, disallows redirects and embedded credentials, limits downloads, extracts article text and dates, and caches recent results for three minutes. Known publisher excerpts can be displayed when a full article cannot be fetched. A cloud key enables comparative synthesis and a request for a cited table. Verify the links and dates yourself before relying on a recommendation. No prices are hardcoded.

## Architecture and operations

- `src/` contains React 19, Vite, TypeScript, Tailwind, Lucide, Motion and Zustand. Three.js and React Three Fiber draw a single point cloud with per-particle shader seeds. The Canvas fallback projects the same data. Adaptive quality reduces point count after slow frames. Sleeping lowers the WebGL update rate to about 10 FPS.
- `src/services/connection.ts` manages the WebSocket, reconnect, snapshots, sequence and request checks. The audio hook smooths eight bands without per-frame React state changes. The standalone dev preview keeps the original browser mic, simulation and camera test paths separate.
- `backend/app/main.py` runs FastAPI and validates incoming commands. `core/` owns the session, identity and database. `providers/` handles streaming and failover. `voice/` runs audio capture, recognition, synthesis and playback. `tools/` contains research and local commands. `hardware/` owns discovery and telemetry.
- Dependencies are declared in [package.json](package.json), [requirements.in](backend/requirements.in) and [the Python lock](backend/requirements.txt). The Python stack includes FastAPI, Uvicorn, websockets, Pydantic Settings, HTTPX, NumPy, sounddevice, soundfile, Faster-Whisper, ONNX Runtime, Kokoro ONNX, espeakng-loader, num2words, aiosqlite, Beautiful Soup, psutil, pyserial, paho-mqtt, Pillow, pytest and pytest-asyncio. PyAV bundles the decoder and the macOS sounddevice wheel includes PortAudio. No global FFmpeg install is required.
- [Backend protocol and database](backend/README.md) and [Pi installation and hardware guide](docs/RASPBERRY_PI.md) cover runtime details.

| Command | Purpose |
| --- | --- |
| npm run dev:all | Both services with a shared shutdown handler |
| npm run dev:backend | FastAPI alone |
| npm run dev:frontend | Vite alone |
| npm test | Frontend unit tests and backend pytest |
| npm run lint / npm run typecheck / npm run build | Static checks and production frontend |
| npm run check:health | Running backend health, two WebSocket handshakes and heartbeats |
| npm run test:integrated | Local app, file privacy, Settings and reconnect in installed Chrome |
| npm run test:browser | Standalone Chrome suite with synthetic streams and screenshots in test-results |
| npm run preview | Preview the built UI on port 4173 with a separately running backend |

For the last three browser checks use the relevant local services. Press **D** during development for the simulation panel, resolution previews, particle controls and FPS. Use [the development-only original preview](http://127.0.0.1:5173/?standalone=1) for browser mic testing with backend capture disabled. Never run both captures together. The normal application uses the backend and has no wake button.

## Troubleshooting

- **Disconnected** — check [health](http://127.0.0.1:8000/health). Use exactly localhost or 127.0.0.1 and the configured ports. If another tab has owner access, lock it or close it first.
- **Mic off or unavailable** — unlock Settings, grant macOS permission, choose a working input, and check local model files. The service retries device errors. Private browsing and sandboxed launchers may block device discovery.
- **Missed wake-ups** — try a small reduction in wake confidence, adjust input sensitivity, pause slightly after the phrase or try a headset. Increase confidence for false activations. The default model needs speech time and inference time.
- **Speech interrupts itself** — reduce speaker volume or use headphones. Playback-reference matching and transcript rejection are best effort, not full acoustic echo cancellation.
- **No cloud answer** — check keys locally, restart, inspect the provider labels, and verify free account eligibility. A refusal or an interrupted streamed answer is not replayed on another provider.
- **No results** — verify connectivity, choose a specific topic, and check your SearXNG JSON settings. Private and nonpublic addresses are intentionally rejected.
- **Missing dependencies** — use the Python 3.12 installer above. The separate optional wake classifier requires its own dependencies. On Pi, check ARM64 wheel compatibility first.

## Mobile status dashboard

With the main app running, start `npm run dev:mobile` in another terminal on macOS. Open the HTTPS address printed by that command on a phone connected to the same Wi-Fi. The one-use eight-digit code is in `backend/data/mobile-pairing-code.txt` on the Mac. It expires ten minutes after startup. The private file is removed on a normal shutdown. Restart the command to issue a new code. Disconnect from the phone to end its session. A session expires after eight hours or when the dashboard stops. Pairing and sessions are in memory.

The dashboard uses a locally generated self-signed certificate, so the phone will display a security warning. Confirm that the address matches the one printed on your Mac before proceeding, and use this only on a trusted Wi-Fi network. The warning means the browser cannot independently verify the Mac's identity. Do not use the pairing code on an untrusted network. The dashboard binds to the Mac's en0 private address and uses port 8443. Wireless client isolation or a firewall may prevent phone access. The address may change after reconnecting to Wi-Fi. The gateway exposes a read-only status view, not the owner-control API. Phone microphone, commands and device control are not yet supported. Stopping the main application makes the status show offline. Stopping the mobile dashboard disconnects the phone.

When the paired mobile dashboard is open, an unlocked owner can say “Open WhatsApp on my mobile.” The phone displays a button for up to one minute. Tap it to ask Android to open WhatsApp. Browser and installed-app behavior varies. This handoff does not grant UniVerse access to contacts, messages or other apps.
