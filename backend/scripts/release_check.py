"""Exercise supervised release and recovery using disposable source, data, and Git."""
import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from websockets.asyncio.client import connect

from app.agent.self_improve import CodeManagementAgent
from app.config import ROOT


async def exercise(work):
    project = work / "project"
    data = work / "private"
    data.mkdir(mode=0o700)
    backend = project / "backend"
    CodeManagementAgent(data_dir=data)._snapshot(project)
    for dest, source in [(project / "node_modules", ROOT.parent / "node_modules"),
                         (backend / ".venv", ROOT / ".venv"), (backend / "models", ROOT / "models")]:
        dest.symlink_to(source)
    subprocess.run(["git", "init", "--quiet", str(project)], check=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(PATH=os.environ["PATH"], HOME=str(work), TMPDIR=str(work),
               GEMINI_API_KEY="", GROQ_API_KEY="", DATA_DIR=str(data), BACKEND_PORT=str(port),
               MICROPHONE_ENABLED="false", PYTHONDONTWRITEBYTECODE="1")
    controller = subprocess.Popen([sys.executable, "-m", "scripts.supervise"], env=env, cwd=backend)
    origin = "http://127.0.0.1:5173"
    async def attach():
        for _ in range(150):
            if controller.poll() is not None:
                raise RuntimeError("Supervisor exited early")
            try:
                return await connect(f"ws://127.0.0.1:{port}/ws/assistant", origin=origin, proxy=None)
            except (OSError, ConnectionError):
                await asyncio.sleep(0.4)
        raise TimeoutError("Timed out waiting for test backend")

    async def send(ws, kind, text="", confirm=False):
        await ws.send(json.dumps(dict(type=kind, id=str(time.monotonic_ns()), text=text, confirm=confirm)))

    async def wait_for(ws, kind, predicate):
        async with asyncio.timeout(80):
            while True:
                event = json.loads(await ws.recv())
                if event["type"] == kind and predicate(event["payload"]):
                    return event["payload"]

    async def drain_until_closed(ws):
        from websockets.exceptions import ConnectionClosed
        try:
            while True:
                await ws.recv()
        except ConnectionClosed:
            return

    async def unlock(ws):
        await wait_for(ws, "assistant.ready", lambda view: view["loaded"])
        await send(ws, "ui.ready")
        await send(ws, "unlock", (data / "owner-code.txt").read_text().strip())
        return await wait_for(ws, "assistant.ready", lambda view: view["verified"])

    target = project / "src/store/useDeviceStore.ts"
    initial = target.read_bytes()
    marker = data / "pending-release.json"
    try:
        ws = await attach()
        await unlock(ws)
        await send(ws, "command", "Change your particle sphere colour to blue.")
        status = await wait_for(ws, "agent.status", lambda value: not value["running"])
        assert status["proposals"], status["message"]
        proposal = status["proposals"][0]
        assert proposal["status"] == "pending_approval", proposal["verification"]
        assert target.read_bytes() == initial
        await send(ws, "agent.apply", proposal["id"], True)
        await asyncio.wait_for(drain_until_closed(ws), timeout=25)
        assert "#287aff" in target.read_text()
        print("Owner approval wrote the verified change in the disposable copy.", flush=True)
        ws = await attach()
        if "--failure" in sys.argv:
            # Withhold the simulated display heartbeat to exercise the watchdog.
            await ws.close()
            async with asyncio.timeout(100):
                while marker.exists():
                    await asyncio.sleep(0.25)
            ws = await attach()
            view = await unlock(ws)
            assert view["agent"]["proposals"][0]["status"] == "auto_reverted"
            assert target.read_bytes() == initial
            print("Missing display triggered automatic byte-exact recovery.", flush=True)
        else:
            view = await unlock(ws)
            async with asyncio.timeout(8):
                while marker.exists():
                    await asyncio.sleep(0.1)
            assert view["agent"]["proposals"][0]["status"] == "applied"
            await send(ws, "agent.rollback", proposal["id"], True)
            await asyncio.wait_for(drain_until_closed(ws), timeout=20)
            ws = await attach()
            view = await unlock(ws)
            assert view["agent"]["proposals"][0]["status"] == "rolled_back" and target.read_bytes() == initial
            print("Startup checks passed. Manual rollback restored original bytes.", flush=True)
        count = subprocess.check_output(["git", "--git-dir", str(data / "agent_versions.git"),
                                         "rev-list", "--count", "updates"], text=True)
        assert int(count) >= 3
        print("Git snapshots", count.strip(), flush=True)
        await ws.close()
    finally:
        controller.terminate()
        await asyncio.to_thread(controller.wait, timeout=20)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        asyncio.run(exercise(Path(temp).resolve()))
