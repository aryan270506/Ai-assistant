"""Own the backend process, surviving an import failure in a newly deployed module."""
import json
import os
import re
import signal
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler

from app.agent.self_improve import CodeManagementAgent
from app.agent.releases import record_version
from app.config import Config, ROOT


def healthy(port, mic, display=False):
    try:
        with build_opener(ProxyHandler({})).open(f"http://127.0.0.1:{port}/health", timeout=1) as response:
            status = json.load(response)
        return (status["service"] == "UniVerse" and status["ready"] and status["sttLoaded"]
                and status["voiceReady"] and (not display or status["displayReady"]) and (not mic or status["microphone"]))
    except (OSError, ValueError, KeyError):
        return False


def recover(agent, backup):
    if not re.fullmatch(r"[a-f0-9]{12}-[0-9]+", backup):
        raise ValueError("Invalid release ID.")
    folder = agent.backup_root / backup
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["backupId"] != backup:
        raise ValueError("Unexpected release manifest.")
    files = manifest["files"]
    agent.validate_restore(folder, files, partial=True)
    agent._restore_files(folder, files)
    pid = manifest["proposalId"]
    if pid in agent.proposals:
        agent.proposals[pid]["status"] = "auto_reverted"
    for row in agent.history:
        if row["backupId"] == backup:
            row.update(status="auto_reverted", rolledBackAt=time.time())
    agent._save_state()
    if agent._git:
        record_version(agent.data_dir, agent.repo_root, [m["file"] for m in files], "Recover " + backup)


def supervise():
    cfg = Config()
    marker = cfg.data_dir / "pending-release.json"
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def start():
        return subprocess.Popen([sys.executable, "-m", "app.main"], cwd=ROOT,
                                env=dict(os.environ, UNIVERSE_SUPERVISED="1"))

    def shutdown(child):
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    def restore(event):
        recover(CodeManagementAgent(data_dir=cfg.data_dir), event["backup"])
        marker.unlink()
        print("UniVerse restored the pre-update files.", flush=True)

    # A crash during the write or before the health check must fail closed.
    if marker.exists():
        event = json.loads(marker.read_text())
        if event["phase"] == "restore":
            marker.unlink()
        else:
            restore(event)
    child = start()
    try:
        while not stopping:
            time.sleep(0.35)
            if not marker.exists():
                if child.poll() is not None:
                    return child.returncode
                continue
            event = json.loads(marker.read_text())
            if event["phase"] == "writing":
                if child.poll() is None:
                    continue
                restore(event)
                child = start()
                continue
            shutdown(child)
            child = start()
            deadline = time.monotonic() + 75
            passed = False
            while not stopping and child.poll() is None and time.monotonic() < deadline:
                if healthy(cfg.backend_port, event["microphone"], event.get("display")):
                    passed = True
                    break
                time.sleep(0.5)
            if stopping:
                break
            if passed:
                marker.unlink()
                print("UniVerse release passed startup checks.", flush=True)
            elif event["phase"] == "restore":
                raise RuntimeError("Restored files failed startup checks. Inspect service logs.")
            else:
                shutdown(child)
                restore(event)
                child = start()
    finally:
        shutdown(child)
    return 0


if __name__ == "__main__":
    sys.exit(supervise())
