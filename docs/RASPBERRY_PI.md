# Raspberry Pi 5 migration plan

These are deployment templates for a future 4 GB ARM64 Pi with a 1024 × 600 touchscreen. They have not been applied to macOS or tested on a Pi.

1. Install 64-bit Raspberry Pi OS with the desktop and a local account. Check CPU architecture and select Python 3.12, Node 22.18+ in the 22 series, npm and uv. Install the OS PortAudio and libsndfile runtime libraries, Chromium and eSpeak NG where needed. Check ARM64 wheel availability for CTranslate2, ONNX Runtime, PyAV, sounddevice and espeakng-loader.
2. Copy source without node_modules, .venv, .cache, .env, data, models or dist. Run the clean install steps in the root README. If ARM64 packages differ, resolve requirements.in in a separate target environment, re-run tests and retain the Pi lock independently. Do not copy macOS binaries.
3. Build with npm run build. Test backend/scripts/run.sh with the actual PipeWire or ALSA devices. Choose input and output in Settings and verify 16 kHz capture and local speech output. Configure echo cancellation in the audio stack if available. Calibrate input gain, VAD, wake threshold and the speaker distance. Start with Low graphics. Measure sustained frame rate, RSS, thermal throttling and latency on the display.
4. Serve only dist with a local static server bound to 127.0.0.1 on port 4173. Restrict the browser to the assistant. The application accepts loopback origins only. Never serve the repository root or backend files.
5. After manual validation create user services under ~/.config/systemd/user on the Pi. Replace the project location below with the real path. Example backend unit, universe.service

```ini
[Unit]
Description=UniVerse local assistant
After=pipewire.service

[Service]
Type=simple
WorkingDirectory=%h/AI-Assistant/backend
ExecStart=%h/AI-Assistant/backend/.venv/bin/python -m app.main
Restart=on-failure
RestartSec=3
UMask=0077
NoNewPrivileges=true

[Install]
WantedBy=default.target
```

An example local static preview unit, universe-screen.service

```ini
[Unit]
Description=UniVerse local screen
After=universe.service

[Service]
WorkingDirectory=%h/AI-Assistant/dist
ExecStart=/usr/bin/python3 -m http.server 4173 --bind 127.0.0.1
Restart=on-failure

[Install]
WantedBy=default.target
```

Use a hardened local static server for a permanent installation. On the target only, run systemctl --user daemon-reload then systemctl --user enable --now universe.service universe-screen.service. Check journalctl --user -u universe.service. For a labwc desktop, follow the [Raspberry Pi kiosk guide](https://www.raspberrypi.com/tutorials/how-to-use-a-raspberry-pi-in-kiosk-mode/) and launch Chromium once the local screen is serving.

```sh
chromium http://127.0.0.1:4173/ --kiosk --no-first-run --noerrdialogs &
```

## Hardware boundaries

- The 7-inch touch display uses browser pointer events. The microphone and speakers are chosen by PortAudio device index. Device ordering can change on reboot. Test an Audio HAT with the same stream contract.
- Camera preview and one-shot capture require a browser-visible device. Camera Module 3 may need a libcamera to V4L2 bridge or a future permission-aware adapter.
- The frontend standalone preview provides marked simulated readings. Normal mode reads system telemetry. It does not synthesize external sensor values.
- For a trusted ESP32 gateway, set SERIAL_PORT to a local serial path at 115200 baud or MQTT_HOST to a trusted local broker. These opt-in adapters receive JSON lines or messages on universe/telemetry, for example `{"sensor":"BME280","temperatureC":24.1,"humidity":45}`. Packets are capped at 2 KiB. No actuator topics are published. The MQTT example does not implement TLS or authentication. Keep it on an isolated trusted loopback broker or add secured transport first.
- Supported telemetry names are ESP32-S3, LD2410, BME280, BH1750, NEO-M8N, INA226, BMS, Bluetooth and Wi-Fi. Only an explicit BMS report may supply a battery value. INA226 voltage and current do not yield a reliable percentage. Physical drivers, sensor calibration, Bluetooth pairing and Wi-Fi provisioning remain device work.

## Full-duplex voice & autonomous code agent on Raspberry Pi 5 (4 GB)

1. Set `DEVICE_PROFILE=raspberry_pi` in `backend/.env` and leave `WHISPER_PATH=` empty so UniVerse automatically loads `models/whisper-base` with 2 CPU threads (preserving RAM under 4 GB).
2. Copy the downloaded lightweight models to `backend/models/` on the Pi:
   - `whisper-base/` (145 MB multilingual STT)
   - `kokoro-v1.0.int8.onnx` + `voices-v1.0.bin` (British male & Hindi male local TTS)
   - `piper/mr_IN-google-medium.onnx` + `.onnx.json` (73 MB local offline Marathi neural TTS)
   - `speaker/wespeaker_en_voxceleb_CAM++_LM.onnx` (28 MB local speaker verification)
3. Enable PipeWire WebRTC echo cancellation when available on the Pi audio HAT / external mic array, and keep UniVerse's built-in NLMS `echo_cancellation` and COLA `noise_suppression` toggles on in Settings. Test full-duplex barge-in (`"stop"`, `"wait"`, `"continue"`, `"थांब"`, `"पुढे सांग"`, `"रुको"`) at normal speaker volume and calibrate `speaker_threshold` (`0.58–0.78`) and `interrupt_sensitivity` (`0.75–0.85`).
4. For the **Autonomous Code Agent**:
   - Initialize a Git repo on the Pi (`git init`) so staging uses isolated `git worktree` checkouts; otherwise it automatically uses an isolated copy sandbox under `backend/data/agent_sandboxes/`.
   - Never run the backend as `root` or grant passwordless `sudo`. Keep `NoNewPrivileges=true` and `UMask=0077` in `universe.service`.
   - Every proposed change is blocked from accessing `.env`, `backend/data/`, `models/`, or weakening security checks, runs real sandbox checks (`py_compile`, `pytest`, `tsc`, frontend tests), requires authenticated owner approval, creates SHA-256 backups in `backend/data/agent_backups/`, and supports one-click rollback.
   - Start with `Low` graphics quality in Settings and verify sustained frame rate, RAM RSS, CPU temperature, and barge-in latency.
