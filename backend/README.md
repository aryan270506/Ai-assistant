# UniVerse backend

See the [root guide](../README.md) for prerequisites, model downloads and credentials. Run `npm run dev:backend` at the project root or `bash scripts/run.sh` here. The launcher uses the virtual environment directly. The default host is loopback. Only a single ASGI worker should run, so capture, speech, timers and models each have one owner.

## Runtime

The lifespan starts SQLite and device discovery, then schedules speech initialization. GET /health reports readiness, state, mic status and configured-provider booleans. Ready means initialization completed. Check Settings for unavailable devices or models. Local features start without probing a cloud provider.

Voice capture is mono float32 at 16 kHz, 512 samples per block. The queue holds at most 64 blocks. A 12-block lead-in covers about 384 ms. Silero uses recurrent state. Whisper decodes on worker threads, including periodic hypotheses on long utterances. Partial recognition can add latency. The wake threshold in Whisper mode is based on segment scores, not a calibrated keyword probability. Audio stays in RAM. The normal frontend gets only an envelope and eight spectral peaks, approximately 16 updates per second for input and 25 for output.

Interruption cancels generation and queued sentences. Each audio write is bounded to about 40 ms of PCM, although device buffers and recognition add delay. A CPU inference already in progress can finish on a worker after cancellation. Its old playback task is discarded. Echo filtering combines matching against recent playback samples and transcript similarity.

## WebSocket

Connect to ws://127.0.0.1:8000/ws/assistant from the local app. Accepted browser origins are HTTP on localhost or 127.0.0.1, port 5173 or 4173. The origin allowlist is not authentication for other local processes.

Every server message has type, seq, requestId, conversationId, timestamp in Unix seconds and payload. A new client gets assistant.ready and timer.updated. The snapshot carries preferences, voice registry, request display content, notices, health, hardware and current mode. Reconnect resets client sequence tracking. The frontend checks request IDs for streaming responses and level events. It sends ping every ten seconds and reconnects with bounded backoff after missed heartbeats.

| Event | Payload details |
| --- | --- |
| assistant.state | state from the list below |
| assistant.ready | Snapshot on connection, initialization, lock and configuration changes |
| assistant.error | Safe message and optional exception class |
| wake.detected | Activates the visual ripple |
| audio.level | source, energy and bands[8], each normalized to 0–1 |
| transcript.partial / transcript.final | text |
| response.delta / response.complete | Incremental text or final text, language and firstMs |
| speech.started / speech.finished / speech.interrupted | Playback transitions and initial latencyMs |
| research.started / research.progress / research.results | Progress message or sources with title, URL and date |
| memory.updated / confirmation.required | Storage change or pending deletion group |
| timer.updated / reminder.triggered | Array of task kinds and due times, or an alert |
| hardware.status / device.connected / device.disconnected | System status and detected devices |
| providers.status | Health by provider |
| camera.requested / session.cleared / pong | Camera review prompt, session reset and heartbeat |

States are booting, idle, sleeping, wake_detected, listening, transcribing, thinking, researching, speaking, interrupted, camera_active, success, error and offline. Idle is used when mic capture is off. Sleeping keeps the wake detector running.

Client messages require a unique id with at most 64 letters, digits or hyphens and one allowed type. The last 256 IDs on the connection are deduplicated. Allowed actions are ping, sync, unlock, lock, configure, cancel, command, delete, camera.open, camera.close, camera.analyze and dismiss. A configuration patch is validated against Preferences. Owner-only operations require unlock. Capture can always be disabled. Deletion and camera upload require an explicit confirm flag from the confirmation UI. Owner access belongs to a single display session. Locking clears transient assistant context. Do not use a shared untrusted network.

## SQLite

The database is backend/data/universe.sqlite using WAL. A private eight-digit owner code lives separately. Back up after a clean shutdown.

| Tables | Contents |
| --- | --- |
| profiles, preferences | Initial owner name and preferred address |
| settings | Validated device preferences, including microphone choice |
| memories | Explicit facts separate from the core identity |
| conversations, messages | Owner history, with request text and role |
| notes | Note text with a to-do flag |
| alarms, reminders, timers | Absolute due timestamp, label and delivered flag |

The active model context uses recent turns and a bounded extract of earlier questions. Conversation history is available to the owner. Long-term recall uses local commands. Loading old chats into every new AI session is intentionally avoided. Deleting history does not change the configured creator identity.

## Tests

Run `.venv/bin/python -m pytest -q` in this folder. The local speech test needs the downloaded models. The tests use temporary databases. HTTP transport mocks cover service limits, streaming and refusals. `.venv/bin/python -m scripts.research_check` makes live, fixed public-data requests. `.venv/bin/python -m scripts.smoke` checks a running instance with its microphone configuration unchanged.

## Optional live checks

From the backend directory, run `.venv/bin/python -m scripts.provider_check` for authenticated model discovery. This sends no generation prompts. The following two commands make real provider requests and count toward quota. Use them only with an account you intend to test.

```sh
.venv/bin/python -m scripts.provider_check --generate both
.venv/bin/python -m scripts.live_features
```

The first submits short Hindi and Marathi turns to each provider. The second uses public news and a generated text image with no camera capture. The scripts report diagnostics and do not print keys or raw model responses. Regular tests use mocks for provider access.
