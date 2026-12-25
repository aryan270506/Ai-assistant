"""Low priority verification. Never run staged programs without OS isolation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

# This trusted launcher runs before the sandbox and never parses model input as code.
_LIMITS = """
import os, resource, sys
os.nice(10)
for limit, value in [(resource.RLIMIT_CPU, 65), (resource.RLIMIT_FSIZE, 32<<20),
                     (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 256)]:
    resource.setrlimit(limit, (value, value))
if sys.platform.startswith('linux'):
    resource.setrlimit(resource.RLIMIT_AS, (1536<<20, 1536<<20))
os.execv(sys.argv[1], sys.argv[1:])
"""


def _isolate(stage: Path, deps: list[Path], program: Path) -> list[str]:
    if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").exists():
        readable = [stage, *deps, Path(sys.base_prefix), program.parent.parent,
                    Path("/usr/share/zoneinfo"), Path("/private/var/db/timezone"), Path("/System"), Path("/usr"), Path("/Library/Developer"),
                    Path("/opt/homebrew"), Path("/private/etc"), Path("/dev")]
        paths = " ".join(f"(subpath {json.dumps(str(p.resolve()))})" for p in readable)
        policy = f"""(version 1)
        (deny default)
        (allow file-read-metadata sysctl-read)
        (allow file-read* (literal "/"))
        (allow file-read* file-map-executable {paths})
        (allow file-write* (subpath {json.dumps(str(stage))}) (literal "/dev/null"))
        (allow process-exec (literal {json.dumps(str(program.resolve()))})
               (literal {json.dumps(str((Path(sys.base_prefix)/"Resources/Python.app/Contents/MacOS/Python").resolve()))}))
        """
        return ["/usr/bin/sandbox-exec", "-p", policy]
    if sys.platform.startswith("linux") and (bwrap := shutil.which("bwrap")):
        command = [bwrap, "--unshare-all", "--die-with-parent", "--new-session",
                   "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        for path in [Path("/usr"), Path("/bin"), Path("/lib"), Path("/lib64"),
                     Path("/etc/ld.so.cache"), *deps, program.parent.parent]:
            if path.exists():
                command.extend(["--ro-bind", str(path), str(path)])
        return [*command, "--bind", str(stage), str(stage), "--chdir", str(stage)]
    raise RuntimeError("Restricted runner unavailable. Install bubblewrap on Linux.")


def check(stage: Path, root: Path, name: str, argv: list[str]) -> dict:
    """Run one fixed command. Keep stdout off the heap and out of cloud prompts."""
    result = {"name": name, "passed": False, "detail": ""}
    deps = [root / "node_modules", root / "backend/.venv"]
    env = dict(HOME=str(stage), TMPDIR=str(stage), PATH="/usr/bin:/bin",
               PYTHONDONTWRITEBYTECODE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               GOMAXPROCS="1", GOPATH=str(stage / ".go"), GO111MODULE="off",
               NODE_OPTIONS="--max-old-space-size=384 --v8-pool-size=1")
    try:
        isolation = _isolate(stage, deps, Path(argv[0]))
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen([sys.executable, "-I", "-c", _LIMITS, *isolation, *argv],
                                    cwd=stage, env=env, stdout=log, stderr=log,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
            try:
                proc.wait(timeout=80)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise
            log.seek(max(0, log.tell() - 650))
            result.update(passed=proc.returncode == 0, detail=log.read().decode(errors="replace").strip() or
                          ("OK" if proc.returncode == 0 else f"Exited {proc.returncode}"))
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        result["detail"] = str(exc)[:200]
    return result


def run_checks(stage: Path, root: Path, changes: list[dict]):
    paths = [c["file"] for c in changes]
    if any(path.startswith("src/") for path in paths):
        node = shutil.which("node")
        if not node or not (root / "node_modules/typescript/bin/tsc").is_file():
            yield dict(name="typecheck", passed=False, detail="Install frontend dependencies first.")
            return
        (stage / "node_modules").symlink_to(root / "node_modules")
        yield check(stage, root, "typecheck", [node, "node_modules/typescript/bin/tsc", "--noEmit"])
        tests = sorted(str(t) for t in (stage / "tests").glob("*.test.mjs"))
        if tests:
            yield check(stage, root, "frontend_tests", [node, "--experimental-strip-types", "--test",
                                                      "--experimental-test-isolation=none", *tests])
    if any(path.startswith("backend/") for path in paths):
        python = root / "backend/.venv/bin/python"
        yield check(stage, root, "pytest", [str(python) if python.exists() else sys.executable,
                    "-m", "pytest", "backend/tests", "--basetemp=.pytest-temp", "-x", "-q", "-p", "pytest_asyncio.plugin",
                    "-o", "pythonpath=.", "-k", "not test_local_voice and not test_speaker_verification and not test_multilingual_tts and not test_phone_handoff_requires_live_pair_and_tap"])
    for change in changes:
        path = change["file"]
        native = {".rs": ["rustc", "--edition=2021", "--crate-type=lib", "--emit=metadata"],
                  ".go": ["go", "build", "-o", str(stage / "module.a")],
                  ".cpp": ["clang++", "-std=c++17", "-fsyntax-only"]}.get(Path(path).suffix)
        if native and change["action"] != "delete":
            compiler = shutil.which(native[0])
            if not compiler:
                yield dict(name=path, passed=False, detail=f"{native[0]} is missing.")
            else:
                yield check(stage, root, path, [compiler, *native[1:], path])
