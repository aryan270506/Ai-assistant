"""Trusted release journal and private Git history. Never change the owner's index."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def record_version(directory: Path, root: Path, files: list[str], label: str):
    git = shutil.which("git")
    if not git:
        raise RuntimeError("Git is required to deploy changes.")
    store = directory / "agent_versions.git"
    env = dict(PATH=os.defpath, HOME=str(directory), GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_AUTHOR_NAME="UniVerse",
               GIT_AUTHOR_EMAIL="updates@localhost", GIT_COMMITTER_NAME="UniVerse",
               GIT_COMMITTER_EMAIL="updates@localhost")

    def run(*args, data=None):
        result = subprocess.run([git, "-c", "core.hooksPath=/dev/null", *args], cwd=directory,
                                input=data, capture_output=True, timeout=10, env=env, check=True)
        return result.stdout.decode().strip()

    if not store.exists():
        run("init", "--bare", "--template=", str(store))
    env["GIT_DIR"] = str(store)
    ref = "refs/heads/updates"
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        env["GIT_INDEX_FILE"] = str(Path(tmp) / "index")
        parent = run("for-each-ref", "--format=%(objectname)", ref)
        if parent:
            run("read-tree", parent)
        for name in files:
            target = root / name
            if target.exists():
                blob = run("hash-object", "-w", "--stdin", data=target.read_bytes())
                run("update-index", "--add", "--cacheinfo", "100644", blob, name)
            elif parent:
                run("update-index", "--index-info", data=f"0 {'0'*40}\t{name}\n".encode())
        tree = run("write-tree")
        commit = run("commit-tree", tree, *(["-p", parent] if parent else []), "-m", label)
        run("update-ref", ref, commit, parent)
        return commit


def journal(directory: Path, phase: str, backup_id: str, microphone=False, display=False):
    target = directory / "pending-release.json"
    with tempfile.NamedTemporaryFile(dir=directory, delete=False, mode="w") as handle:
        json.dump(dict(phase=phase, backup=backup_id, microphone=microphone, display=display), handle)
        handle.flush()
        os.fsync(handle.fileno())
    Path(handle.name).replace(target)
