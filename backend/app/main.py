import asyncio
import base64
from contextlib import asynccontextmanager
import io
import re
import secrets
import time
from typing import Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from PIL import Image

from app.config import Config
from app.core.engine import Engine

ORIGINS = {f"http://{host}:{port}" for host in ("127.0.0.1", "localhost") for port in (5173, 4173)}


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    type: Literal[
        "ping", "sync", "unlock", "lock", "configure", "cancel", "command", "delete",
        "camera.open", "camera.close", "camera.analyze", "dismiss",
        "voice.preview", "voice.compare", "mic.calibrate",
        "speaker.enroll", "speaker.test", "speaker.delete",
        "agent.inspect", "agent.propose", "agent.verify", "agent.apply", "agent.reject", "agent.rollback", "agent.status",
    ]
    id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9-]+$")
    patch: dict = Field(default_factory=dict, max_length=32)
    text: str = Field("", max_length=1400)
    image: str = Field("", max_length=1100000)
    confirm: bool = False


def validate_frame(data):
    stream = io.BytesIO(base64.b64decode(data, validate=True))
    with Image.open(stream, formats=["JPEG"]) as frame:
        if frame.width * frame.height > 2000000:
            raise ValueError()
        frame.load()
        clean = io.BytesIO()
        frame.convert("RGB").save(clean, "JPEG", quality=88)
    return base64.b64encode(clean.getvalue()).decode()


def create_app(cfg, sound=True):
    engine = Engine(cfg, sound)
    lockout = []
    owner = None
    camera = None

    @asynccontextmanager
    async def lifespan(app):
        await engine.start()
        try:
            yield
        finally:
            await engine.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.engine = engine
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    app.add_middleware(CORSMiddleware, allow_origins=list(ORIGINS), allow_methods=["GET"])

    @app.get("/health")
    async def health():
        return {
            "service": "UniVerse",
            "ready": engine.loaded,
            "state": engine.state,
            "microphone": engine.mic_live,
            "profile": cfg.device_profile,
            "sttModel": engine.recognition.model_name or cfg.resolved_whisper_path().name,
            "voices": engine.speech.selected_by_lang,
            "configured": {n: bool(engine.providers.key(n)) for n in engine.providers.health},
        }

    @app.websocket("/ws/assistant")
    async def assistant(ws: WebSocket):
        nonlocal owner, camera
        if ws.headers.get("origin") not in ORIGINS:
            await ws.close(code=1008)
            return
        await ws.accept()
        queue = asyncio.Queue(192)
        seen = {}
        engine.clients.add(queue)

        async def sync():
            await queue.put(engine.event("assistant.ready", **engine.snapshot()))
            await engine.timers()

        async def sender():
            while True:
                event = await queue.get()
                if engine.verified and owner is not ws:
                    await ws.close(code=1008)
                    return
                await ws.send_json(event)

        async def handle(msg):
            nonlocal owner, camera
            kind = msg.type
            if kind == "ping":
                await queue.put(engine.event("pong"))
                return
            if kind == "sync":
                await sync()
                return
            if kind == "unlock":
                if engine.verified and owner is not ws:
                    raise ValueError()
                now = time.monotonic()
                lockout[:] = [t for t in lockout if now - t < 60]
                if (
                    len(lockout) >= 5
                    or not re.fullmatch(r"\d{8}", msg.text, re.ASCII)
                    or not secrets.compare_digest(engine.db.code, msg.text)
                ):
                    lockout.append(now)
                    raise ValueError()
                owner = ws
                engine.verified_until = now + 180
                await sync()
                return
            if engine.verified and owner is not ws:
                raise ValueError()
            if kind == "cancel":
                engine.interrupt()
                engine.ready()
            elif kind == "lock":
                engine.sleep()
                owner = None
            elif kind == "dismiss":
                engine.notices.clear()
                await sync()
            elif kind == "configure" and msg.patch == {"mic": False}:
                await engine.change(msg.patch)
            elif kind == "camera.close":
                if camera is ws:
                    engine.paused = False
                    camera = None
                    engine.ready()
            elif not engine.verified or owner is not ws:
                await queue.put(engine.event("assistant.error", message="Unlock owner controls in Settings first."))
            elif kind == "configure":
                if any(k in msg.patch for k in ("mic", "camera", "memory", "research")) and not msg.confirm:
                    raise ValueError()
                await engine.change(msg.patch)
            elif kind == "command" and msg.text.strip():
                engine.submit(msg.text)
            elif kind == "voice.preview":
                lang = str(msg.patch.get("lang", "en"))
                voice_id = msg.text.strip() or (
                    engine.prefs.voice_mr if lang == "mr"
                    else engine.prefs.voice_hi if lang == "hi"
                    else engine.prefs.voice_en
                )
                engine.preview_voice(voice_id, lang)
            elif kind == "voice.compare":
                lang = str(msg.patch.get("lang", "en"))
                voice_id = msg.text.strip()
                if not voice_id or voice_id not in engine.speech.voices:
                    raise ValueError("Unknown voice")
                engine.preview_voice(voice_id, lang)
            elif kind == "mic.calibrate":
                engine.recognition.calibrate_noise()
                await queue.put(engine.event("assistant.error", message="Recalibrating ambient noise floor for 3 seconds…"))
            elif kind == "speaker.enroll":
                engine.spawn(engine.enroll_owner_step())
            elif kind == "speaker.test":
                engine.spawn(engine.test_owner_voice())
            elif kind == "speaker.delete" and msg.confirm:
                engine.recognition.speaker.delete_owner()
                engine._enroll_samples.clear()
                await sync()
            elif kind == "agent.status":
                await queue.put(engine.event("agent.status", **engine.agent.status()))
            elif kind == "agent.inspect":
                info = await asyncio.to_thread(engine.agent.inspect_repo)
                await queue.put(engine.event("agent.inspected", **info))
            elif kind == "agent.propose" and msg.text.strip():
                async def _propose():
                    try:
                        include_mig = bool(msg.patch.get("migration", False))
                        prop = await engine.agent.propose(msg.text.strip(), engine.providers, include_migration=include_mig)
                        if prop["status"] == "draft" and prop.get("files"):
                            prop = await asyncio.to_thread(engine.agent.stage_and_verify, prop["id"])
                        engine.send("agent.status", **engine.agent.status())
                        engine.send("agent.updated", proposal=prop)
                    except Exception as exc:
                        engine.send("assistant.error", message=f"Code proposal failed: {exc}")
                engine.spawn(_propose())
            elif kind == "agent.verify" and msg.text.strip():
                async def _verify():
                    try:
                        prop = await asyncio.to_thread(engine.agent.stage_and_verify, msg.text.strip())
                        engine.send("agent.status", **engine.agent.status())
                        engine.send("agent.updated", proposal=prop)
                    except Exception as exc:
                        engine.send("assistant.error", message=f"Verification failed: {exc}")
                engine.spawn(_verify())
            elif kind == "agent.apply" and msg.confirm and msg.text.strip():
                prop = await asyncio.to_thread(engine.agent.approve_and_apply, msg.text.strip(), engine.verified)
                engine.send("agent.status", **engine.agent.status())
                engine.send("agent.updated", proposal=prop)
            elif kind == "agent.reject" and msg.text.strip():
                prop = engine.agent.reject(msg.text.strip())
                engine.send("agent.status", **engine.agent.status())
                engine.send("agent.updated", proposal=prop)
            elif kind == "agent.rollback" and msg.confirm and msg.text.strip():
                rb = await asyncio.to_thread(engine.agent.rollback, msg.text.strip(), engine.verified)
                engine.send("agent.status", **engine.agent.status())
                engine.send("agent.updated", rollback=rb)
            elif kind == "delete" and msg.confirm and msg.text in ("all", "last", "history", "memories"):
                engine.sleep()
                await engine.db.forget(msg.text)
                if msg.text == "all":
                    from app.config import Preferences
                    defaults = Preferences(
                        mic=False, memory=False, research=False, camera=False, language=cfg.default_language
                    )
                    engine.prefs = defaults
                    engine.recognition.speaker.delete_owner()
                    engine.restart_capture()
                    engine.ready()
                    await engine.db.save(defaults)
                await engine.timers()
                await sync()
            elif kind == "camera.open" and engine.prefs.camera:
                engine.interrupt()
                camera = ws
                engine.paused = True
                engine.set_state("camera_active")
            elif kind == "camera.analyze" and msg.confirm and camera is ws and engine.prefs.camera:
                frame = await asyncio.to_thread(validate_frame, msg.image)
                camera = None
                engine.paused = False
                engine.submit(msg.text or "Describe what you see.", image=frame)
            else:
                raise ValueError()

        send_task = asyncio.create_task(sender())
        try:
            await sync()
            while not send_task.done():
                raw = await asyncio.wait_for(ws.receive_text(), 45)
                try:
                    msg = Event.model_validate_json(raw)
                    if msg.id in seen:
                        continue
                    seen[msg.id] = True
                    if len(seen) > 256:
                        seen.pop(next(iter(seen)))
                    await handle(msg)
                except (ValidationError, ValueError, OSError, TypeError):
                    await queue.put(engine.event("assistant.error", message="Request declined. Check owner code or settings."))
        except (WebSocketDisconnect, TimeoutError, RuntimeError):
            pass
        finally:
            engine.clients.discard(queue)
            send_task.cancel()
            if camera is ws:
                engine.paused = False
                camera = None
                engine.ready()
            if owner is ws:
                owner = None
                engine.sleep()
            await asyncio.gather(send_task, return_exceptions=True)

    return app


if __name__ == "__main__":
    import uvicorn
    config = Config()
    uvicorn.run(
        create_app(config),
        host=config.backend_host,
        port=config.backend_port,
        ws_max_size=1200000,
        access_log=False,
        ws="websockets-sansio",
    )
