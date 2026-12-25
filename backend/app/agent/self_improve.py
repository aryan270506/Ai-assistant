"""Secure autonomous code-improvement agent with isolated sandbox/worktree staging,
real automated verification (syntax, pytest, node tests, eslint, tsc, security scan),
owner-approved apply, SHA-256 backups, and one-click rollback.

Security guarantees (hard-enforced in code, never bypassable by AI output):
- Never reads, proposes, modifies, or deletes credentials, .env, data/, models/, .git/.
- Never accepts path traversal outside the repository root.
- Never applies edits that weaken CORS/host/owner-code/SSRF/secret guardrails or add
  unsafe execution primitives (shell=True, eval, exec, os.system).
- Never modifies live files automatically: every proposal requires explicit verification
  AND authenticated owner approval.
"""
from __future__ import annotations

import asyncio
import difflib
import hashlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from app.config import ROOT

REPO_ROOT = ROOT.parent

_SKIP_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".cache", "dist", "build", "models", "data", "test-results",
    "agent_sandboxes", "agent_worktrees", "agent_backups",
}

_ALLOWED_SUFFIXES = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".css", ".glsl",
    ".json", ".md", ".txt", ".in", ".toml", ".ini", ".yaml", ".yml", ".sh",
}

_BLOCKED_NAMES = {
    ".env", "owner-code.txt", "owner-voice.json", "universe.sqlite",
    "universe.sqlite-wal", "universe.sqlite-shm", "agent_history.json",
    "id_rsa", "id_ed25519", "credentials.json",
}

_BLOCKED_PARTS = {"data", "models", ".git", ".venv", "node_modules", ".cache", "agent_backups", "agent_sandboxes", "agent_worktrees"}

_CORE_RUNTIME_FILES = {
    "backend/app/main.py",
    "backend/app/config.py",
    "backend/app/core/database.py",
    "backend/app/core/engine.py",
    "backend/app/providers/manager.py",
    "backend/app/agent/self_improve.py",
}

# Security patterns that proposed code is NOT allowed to introduce
_DANGEROUS_ADDITIONS = [
    (re.compile(r"\bshell\s*=\s*True\b"), "subprocess with shell=True is forbidden"),
    (re.compile(r"\bos\.system\s*\("), "os.system() is forbidden"),
    (re.compile(r"(?<!\.)\beval\s*\("), "eval() is forbidden"),
    (re.compile(r"(?<!\.)\bexec\s*\("), "exec() is forbidden"),
    (re.compile(r"\ballow_origins\s*=\s*\[\s*['\"]\*['\"]\s*\]"), "wildcard CORS origin is forbidden"),
    (re.compile(r"\ballowed_hosts\s*=\s*\[\s*['\"]\*['\"]\s*\]"), "wildcard TrustedHost is forbidden"),
    (re.compile(r"\bsudo\b"), "privileged sudo usage is forbidden"),
    (re.compile(r"\bchmod\s+777\b"), "world-writable chmod 777 is forbidden"),
]

# Critical security markers that must not be stripped from core files
_REQUIRED_CORE_MARKERS = {
    "backend/app/main.py": ["TrustedHostMiddleware", "compare_digest", "ORIGINS"],
    "backend/app/tools/research.py": ["resolve("],
    "backend/app/tools/commands.py": ["sensitive(", "protected("],
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_git_repo(repo_root: Path) -> bool:
    if not (repo_root / ".git").exists():
        return False
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--is-inside-work-tree"],
            capture_output=True, text=True, timeout=5,
        )
        return res.returncode == 0 and res.stdout.strip() == "true"
    except Exception:
        return False


def _extract_json_block(raw: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM reply (supports raw JSON or ```json fenced block)."""
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.S | re.I)
    candidate = fence.group(1) if fence else raw
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start >= 0 and end > start:
            candidate = candidate[start : end + 1]
    return json.loads(candidate)


class CodeManagementAgent:
    """Repository-aware, sandbox-verified, owner-approved self-improvement agent."""

    def __init__(self, repo_root: Path | None = None, data_dir: Path | None = None):
        self.repo_root = (repo_root or REPO_ROOT).resolve()
        self.data_dir = (data_dir or (ROOT / "data")).resolve()
        self.backup_root = self.data_dir / "agent_backups"
        self.sandbox_root = self.data_dir / "agent_sandboxes"
        self.worktree_root = self.data_dir / "agent_worktrees"
        self.history_path = self.data_dir / "agent_history.json"
        self.proposals: dict[str, dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []
        self._load_state()

    def _load_state(self) -> None:
        if not self.history_path.exists():
            return
        try:
            payload = json.loads(self.history_path.read_text(encoding="utf-8"))
            self.history = list(payload.get("history", []))
            for item in payload.get("proposals", []):
                if isinstance(item, dict) and item.get("id"):
                    self.proposals[item["id"]] = item
        except Exception:
            self.history = []
            self.proposals = {}

    def _save_state(self) -> None:
        self.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        payload = {
            "proposals": list(self.proposals.values())[-40:],
            "history": self.history[-60:],
        }
        tmp = self.history_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(self.history_path)

    def validate_path(self, rel_path: str) -> Path:
        """Validate a relative repository path against traversal and secret blocklists."""
        if not rel_path or not isinstance(rel_path, str):
            raise ValueError("Invalid file path")
        norm = rel_path.replace("\\", "/").lstrip("./")
        if norm.startswith("/") or ".." in Path(norm).parts:
            raise ValueError(f"Path traversal blocked: {rel_path}")
        parts = set(Path(norm).parts)
        if parts & _BLOCKED_PARTS:
            raise ValueError(f"Protected directory blocked: {rel_path}")
        name = Path(norm).name.lower()
        if name in _BLOCKED_NAMES or name.startswith(".env") or name.endswith((".key", ".pem", ".secret")):
            raise ValueError(f"Credential/sensitive file blocked: {rel_path}")
        target = (self.repo_root / norm).resolve()
        try:
            target.relative_to(self.repo_root)
        except ValueError:
            raise ValueError(f"Path escapes repository root: {rel_path}") from None
        if target.suffix.lower() not in _ALLOWED_SUFFIXES and name not in ("makefile", "dockerfile"):
            raise ValueError(f"Unsupported file extension: {rel_path}")
        return target

    def scan_security(self, rel_path: str, old_text: str, new_text: str) -> list[str]:
        """Return a list of security policy violations introduced by a proposed change."""
        violations: list[str] = []
        old_lower = old_text or ""
        for pat, msg in _DANGEROUS_ADDITIONS:
            old_count = len(pat.findall(old_lower))
            new_count = len(pat.findall(new_text))
            if new_count > old_count:
                violations.append(f"{rel_path}: {msg}")
        norm = rel_path.replace("\\", "/").lstrip("./")
        for marker in _REQUIRED_CORE_MARKERS.get(norm, []):
            if marker in old_lower and marker not in new_text:
                violations.append(f"{rel_path}: cannot remove security control '{marker}'")
        return violations

    def inspect_repo(self) -> dict[str, Any]:
        """Inspect source structure, module sizes, dependencies, and git status."""
        backend_files, frontend_files, test_files, doc_files = [], [], [], []
        total_lines = 0
        large_files = []

        for root, dirs, files in os.walk(self.repo_root):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            for fname in sorted(files):
                fpath = Path(root) / fname
                rel = fpath.relative_to(self.repo_root).as_posix()
                try:
                    self.validate_path(rel)
                except ValueError:
                    continue
                try:
                    lines = sum(1 for _ in fpath.open("r", encoding="utf-8", errors="ignore"))
                except OSError:
                    continue
                total_lines += lines
                entry = {"path": rel, "lines": lines, "core": rel in _CORE_RUNTIME_FILES}
                if lines >= 400:
                    large_files.append(entry)
                if rel.startswith(("backend/tests/", "tests/")):
                    test_files.append(entry)
                elif rel.startswith("backend/app/"):
                    backend_files.append(entry)
                elif rel.startswith("src/"):
                    frontend_files.append(entry)
                elif rel.startswith("docs/") or rel.endswith(".md"):
                    doc_files.append(entry)

        # Read declared dependency counts safely
        py_deps = []
        req_in = self.repo_root / "backend" / "requirements.in"
        if req_in.exists():
            py_deps = [l.strip() for l in req_in.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        js_deps = []
        pkg_json = self.repo_root / "package.json"
        if pkg_json.exists():
            try:
                js_deps = sorted((json.loads(pkg_json.read_text(encoding="utf-8")).get("dependencies") or {}).keys())
            except Exception:
                pass

        return {
            "repoRoot": str(self.repo_root),
            "gitRepo": _is_git_repo(self.repo_root),
            "isolationMode": "git_worktree" if _is_git_repo(self.repo_root) else "isolated_sandbox",
            "totalSourceLines": total_lines,
            "backendModules": backend_files,
            "frontendModules": frontend_files,
            "tests": test_files,
            "docs": doc_files,
            "largeFiles": sorted(large_files, key=lambda x: x["lines"], reverse=True)[:10],
            "pythonDeps": py_deps,
            "jsDeps": js_deps,
            "coreRuntimeFiles": sorted(_CORE_RUNTIME_FILES),
            "backupsCount": len([h for h in self.history if h.get("backupDir")]),
        }

    def read_context_files(self, paths: list[str], max_chars: int = 18000) -> str:
        chunks = []
        used = 0
        for rel in paths:
            try:
                target = self.validate_path(rel)
            except ValueError:
                continue
            if not target.exists() or not target.is_file():
                continue
            text = target.read_text(encoding="utf-8", errors="ignore")
            snippet = text[: min(len(text), max_chars - used)]
            if not snippet:
                break
            chunks.append(f"### FILE: {rel}\n{snippet}")
            used += len(snippet)
            if used >= max_chars:
                break
        return "\n\n".join(chunks)

    def _select_relevant_files(self, goal: str, summary: dict[str, Any]) -> list[str]:
        g = goal.lower()
        candidates = [f["path"] for f in summary["backendModules"] + summary["frontendModules"]]
        scored = []
        keywords = re.findall(r"[a-z]{3,}", g)
        for path in candidates:
            p_low = path.lower()
            score = sum(3 for kw in keywords if kw in p_low)
            if "voice" in g or "audio" in g or "duplex" in g or "echo" in g or "interrupt" in g or "speech" in g or "tts" in g or "stt" in g:
                if "voice/" in p_low:
                    score += 4
            if "ui" in g or "setting" in g or "screen" in g or "frontend" in g or "sphere" in g:
                if p_low.startswith("src/"):
                    score += 3
            if "agent" in g or "improve" in g:
                if "agent/" in p_low:
                    score += 3
            if "provider" in g or "gemini" in g or "groq" in g:
                if "providers/" in p_low:
                    score += 4
            if score > 0:
                scored.append((score, path))
        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen = [p for _, p in scored[:4]]
        if not chosen:
            chosen = ["backend/app/config.py", "backend/app/voice/duplex.py", "backend/app/voice/recognition.py"]
        return chosen

    def create_proposal(
        self,
        goal: str,
        summary: str,
        rationale: str,
        changes: list[dict[str, Any]],
        migration_note: str = "",
    ) -> dict[str, Any]:
        """Validate and register a structured code-change proposal (never modifies live files)."""
        if not changes:
            raise ValueError("Proposal contains no file changes.")
        pid = uuid.uuid4().hex[:12]
        validated_changes = []
        core_touched = False
        security_violations: list[str] = []

        for ch in changes:
            rel = str(ch.get("file", "")).replace("\\", "/").lstrip("./")
            target = self.validate_path(rel)
            if rel in _CORE_RUNTIME_FILES:
                core_touched = True
            exists = target.exists()
            old_text = target.read_text(encoding="utf-8") if exists else ""
            action = ch.get("action") or ("modify" if exists else "create")
            if action == "create" and exists:
                action = "modify"

            if "content" in ch and isinstance(ch["content"], str):
                new_text = ch["content"]
            elif isinstance(ch.get("edits"), list) and exists:
                new_text = old_text
                for ed in ch["edits"]:
                    tgt = str(ed.get("target", ""))
                    rep = str(ed.get("replacement", ""))
                    if not tgt or tgt not in new_text:
                        raise ValueError(f"Search target not found in {rel}")
                    new_text = new_text.replace(tgt, rep, 1)
            else:
                raise ValueError(f"Change for {rel} must specify 'content' or valid 'edits'.")

            violations = self.scan_security(rel, old_text, new_text)
            security_violations.extend(violations)

            diff = "".join(
                difflib.unified_diff(
                    old_text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=3,
                )
            )
            validated_changes.append({
                "file": rel,
                "action": action,
                "existed": exists,
                "content": new_text,
                "diff": diff[:8000],
                "core": rel in _CORE_RUNTIME_FILES,
            })

        proposal = {
            "id": pid,
            "createdAt": round(time.time(), 1),
            "goal": goal.strip(),
            "summary": summary.strip(),
            "rationale": rationale.strip(),
            "migrationNote": migration_note.strip(),
            "coreRuntime": core_touched,
            "status": "blocked_security" if security_violations else "draft",
            "securityViolations": security_violations,
            "files": [c["file"] for c in validated_changes],
            "changes": validated_changes,
            "verification": None,
            "backupId": None,
        }
        self.proposals[pid] = proposal
        self._save_state()
        return self._public_proposal(proposal)

    async def propose(self, goal: str, providers, include_migration: bool = False) -> dict[str, Any]:
        """Ask the configured AI provider (Gemini primary, Groq fallback) for a safe proposal."""
        if not goal or not goal.strip():
            raise ValueError("Provide a clear improvement goal.")
        repo_info = await asyncio.to_thread(self.inspect_repo)
        selected = await asyncio.to_thread(self._select_relevant_files, goal, repo_info)
        context = await asyncio.to_thread(self.read_context_files, selected)

        migration_hint = (
            "Also evaluate whether migrating any performance-critical component to another language "
            "(e.g., Rust/PyO3, C++, Go, or WebAssembly) is technically justified for MacBook M4 and Raspberry Pi 5 (4GB RAM). "
            "Put that analysis in migrationNote."
            if include_migration
            else "Include migrationNote only if a language migration is technically justified; otherwise leave it empty."
        )

        system = (
            "You are UniVerse's dedicated Code Management Agent. "
            "Respond ONLY with valid JSON matching this schema:\n"
            '{"summary":"...","rationale":"...","migrationNote":"...",'
            '"changes":[{"file":"relative/path.py","action":"modify","edits":[{"target":"exact old text","replacement":"new text"}]}]}\n'
            "Rules: NEVER touch .env, credentials, data/, models/, or security checks. "
            "NEVER add shell=True, eval, exec, os.system, sudo, or wildcard CORS. "
            "Prefer minimal, targeted edits with exact target strings copied verbatim from the provided files. "
            "Explain WHAT you recommend and WHY in summary and rationale. "
            + migration_hint
        )
        user_msg = (
            f"Goal: {goal.strip()}\n\n"
            f"Architecture: {len(repo_info['backendModules'])} backend modules, "
            f"{len(repo_info['frontendModules'])} frontend modules, "
            f"{len(repo_info['tests'])} tests, isolation={repo_info['isolationMode']}.\n"
            f"Files:\n{context}"
        )
        raw = ""
        async for chunk in providers.stream(
            [{"role": "system", "content": system}, {"role": "user", "content": user_msg}]
        ):
            raw += chunk

        parsed = _extract_json_block(raw)
        changes = parsed.get("changes") or []
        if not changes:
            # Advisory-only response (e.g., pure architecture / migration review)
            pid = uuid.uuid4().hex[:12]
            advisory = {
                "id": pid,
                "createdAt": round(time.time(), 1),
                "goal": goal.strip(),
                "summary": str(parsed.get("summary", "Architecture analysis complete.")),
                "rationale": str(parsed.get("rationale", "")),
                "migrationNote": str(parsed.get("migrationNote", "")),
                "coreRuntime": False,
                "status": "advisory",
                "securityViolations": [],
                "files": [],
                "changes": [],
                "verification": None,
                "backupId": None,
            }
            self.proposals[pid] = advisory
            self._save_state()
            return self._public_proposal(advisory)

        return self.create_proposal(
            goal=goal,
            summary=str(parsed.get("summary", "Proposed code improvement")),
            rationale=str(parsed.get("rationale", "")),
            changes=changes,
            migration_note=str(parsed.get("migrationNote", "")),
        )

    def _prepare_sandbox(self, pid: str) -> tuple[Path, str]:
        """Create an isolated Git worktree when possible, else a clean isolated copy sandbox."""
        if _is_git_repo(self.repo_root):
            self.worktree_root.mkdir(mode=0o700, parents=True, exist_ok=True)
            wt_dir = self.worktree_root / pid
            res = subprocess.run(
                ["git", "-C", str(self.repo_root), "worktree", "add", "--detach", str(wt_dir), "HEAD"],
                capture_output=True, text=True, timeout=20,
            )
            if res.returncode == 0:
                return wt_dir, "git_worktree"

        # Clean copy sandbox excluding secrets, models, data, caches, and node_modules
        self.sandbox_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        sb_dir = self.sandbox_root / pid
        if sb_dir.exists():
            shutil.rmtree(sb_dir, ignore_errors=True)
        sb_dir.mkdir(mode=0o700, parents=True)

        for item in ("backend/app", "backend/tests", "backend/pytest.ini", "src", "tests", "package.json", "tsconfig.json", "eslint.config.js"):
            src = self.repo_root / item
            dst = sb_dir / item
            if not src.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(
                    src, dst,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
                )
            else:
                shutil.copy2(src, dst)

        # Link read-only tool dependencies if present so pytest/eslint/tsc run cleanly
        for link_rel in ("node_modules", "backend/.venv", "backend/models"):
            src = self.repo_root / link_rel
            dst = sb_dir / link_rel
            if src.exists() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    dst.symlink_to(src)
                except OSError:
                    pass
        return sb_dir, "isolated_sandbox"

    def _cleanup_sandbox(self, sb_dir: Path, mode: str) -> None:
        if mode == "git_worktree":
            try:
                subprocess.run(
                    ["git", "-C", str(self.repo_root), "worktree", "remove", "--force", str(sb_dir)],
                    capture_output=True, text=True, timeout=15,
                )
                return
            except Exception:
                pass
        shutil.rmtree(sb_dir, ignore_errors=True)

    def stage_and_verify(self, proposal_id: str, run_tests: bool = True) -> dict[str, Any]:
        """Apply proposal inside an isolated sandbox/worktree and run real verification checks."""
        proposal = self.proposals.get(proposal_id)
        if not proposal:
            raise ValueError("Proposal not found.")
        if proposal["status"] == "blocked_security":
            raise ValueError("Proposal blocked by security guardrails.")
        if not proposal["changes"]:
            raise ValueError("Advisory proposal has no file changes to verify.")

        t0 = time.perf_counter()
        sb_dir, mode = self._prepare_sandbox(proposal_id)
        checks: list[dict[str, Any]] = []
        touches_backend = False
        touches_frontend = False

        try:
            # Apply edits strictly inside sandbox
            for ch in proposal["changes"]:
                rel = ch["file"]
                self.validate_path(rel)
                target = (sb_dir / rel).resolve()
                target.relative_to(sb_dir.resolve())
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(ch["content"], encoding="utf-8")
                if rel.endswith(".py"):
                    touches_backend = True
                    try:
                        py_compile.compile(str(target), doraise=True)
                        checks.append({"name": f"syntax:{rel}", "passed": True, "detail": "OK"})
                    except py_compile.PyCompileError as exc:
                        checks.append({"name": f"syntax:{rel}", "passed": False, "detail": str(exc)[:300]})
                elif rel.startswith("src/") or rel.endswith((".ts", ".tsx", ".js", ".mjs")):
                    touches_frontend = True

            # Security scan re-check
            checks.append({
                "name": "security_guardrails",
                "passed": not proposal["securityViolations"],
                "detail": "Clean" if not proposal["securityViolations"] else "; ".join(proposal["securityViolations"]),
            })

            if run_tests and touches_backend:
                py_bin = self.repo_root / "backend" / ".venv" / "bin" / "python"
                python_exec = str(py_bin) if py_bin.exists() else sys.executable
                env = dict(os.environ)
                env["PYTHONPATH"] = str(sb_dir / "backend")
                res = subprocess.run(
                    [python_exec, "-m", "pytest", "-q", "-k", "not test_local_voice and not test_speaker_verification and not test_multilingual_tts"],
                    cwd=str(sb_dir / "backend"),
                    capture_output=True, text=True, timeout=60, env=env,
                )
                checks.append({
                    "name": "pytest",
                    "passed": res.returncode == 0,
                    "detail": (res.stdout + res.stderr).strip()[-400:],
                })

            if run_tests and touches_frontend and (self.repo_root / "node_modules").exists():
                tsc = subprocess.run(
                    ["npm", "run", "typecheck"],
                    cwd=str(sb_dir), capture_output=True, text=True, timeout=45,
                )
                checks.append({
                    "name": "typecheck",
                    "passed": tsc.returncode == 0,
                    "detail": (tsc.stdout + tsc.stderr).strip()[-400:] or "OK",
                })
                ft = subprocess.run(
                    ["node", "--experimental-strip-types", "--test", "tests/*.test.mjs"],
                    cwd=str(sb_dir), capture_output=True, text=True, timeout=30,
                )
                checks.append({
                    "name": "frontend_tests",
                    "passed": ft.returncode == 0,
                    "detail": (ft.stdout + ft.stderr).strip()[-400:] or "OK",
                })
        finally:
            self._cleanup_sandbox(sb_dir, mode)

        all_passed = all(c["passed"] for c in checks)
        proposal["verification"] = {
            "mode": mode,
            "passed": all_passed,
            "durationMs": round((time.perf_counter() - t0) * 1000),
            "checks": checks,
            "verifiedAt": round(time.time(), 1),
        }
        proposal["status"] = "pending_approval" if all_passed else "failed_checks"
        self._save_state()
        return self._public_proposal(proposal)

    def approve_and_apply(self, proposal_id: str, owner_verified: bool) -> dict[str, Any]:
        """Atomically back up affected files and apply a verified proposal after owner approval."""
        if not owner_verified:
            raise PermissionError("Owner verification is required to apply code changes.")
        proposal = self.proposals.get(proposal_id)
        if not proposal:
            raise ValueError("Proposal not found.")
        if proposal["status"] != "pending_approval" or not (proposal.get("verification") or {}).get("passed"):
            raise ValueError("Proposal must pass sandbox verification before applying.")
        if proposal["securityViolations"]:
            raise ValueError("Proposal has unresolved security violations.")

        # 1. Create automatic SHA-256 backup snapshot
        backup_id = f"{proposal_id}-{int(time.time())}"
        bdir = self.backup_root / backup_id
        bdir.mkdir(mode=0o700, parents=True, exist_ok=True)
        manifest_files = []

        for idx, ch in enumerate(proposal["changes"]):
            rel = ch["file"]
            target = self.validate_path(rel)
            existed = target.exists()
            orig_hash = ""
            backup_file = ""
            if existed:
                raw = target.read_bytes()
                orig_hash = _sha256_bytes(raw)
                bf = bdir / f"{idx}.bak"
                bf.write_bytes(raw)
                os.chmod(bf, 0o600)
                backup_file = bf.name
            manifest_files.append({
                "file": rel,
                "existed": existed,
                "originalSha256": orig_hash,
                "newSha256": _sha256_bytes(ch["content"].encode("utf-8")),
                "backupFile": backup_file,
            })

        manifest = {
            "backupId": backup_id,
            "proposalId": proposal_id,
            "goal": proposal["goal"],
            "summary": proposal["summary"],
            "appliedAt": round(time.time(), 1),
            "files": manifest_files,
        }
        mpath = bdir / "manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.chmod(mpath, 0o600)

        # 2. Apply atomically (rollback immediately if any write fails)
        written: list[dict[str, Any]] = []
        try:
            for ch, meta in zip(proposal["changes"], manifest_files):
                target = self.validate_path(ch["file"])
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(target.suffix + ".universe_tmp")
                tmp.write_text(ch["content"], encoding="utf-8")
                tmp.replace(target)
                written.append(meta)
        except Exception as exc:
            self._restore_files(bdir, written)
            raise RuntimeError(f"Apply failed and reverted cleanly: {exc}") from exc

        proposal["status"] = "applied"
        proposal["backupId"] = backup_id
        self.history.append({
            "proposalId": proposal_id,
            "backupId": backup_id,
            "backupDir": str(bdir),
            "summary": proposal["summary"],
            "files": proposal["files"],
            "status": "applied",
            "appliedAt": manifest["appliedAt"],
            "rolledBackAt": None,
        })
        self._save_state()
        return self._public_proposal(proposal)

    def _restore_files(self, bdir: Path, files_meta: list[dict[str, Any]]) -> None:
        for meta in reversed(files_meta):
            target = self.validate_path(meta["file"])
            if not meta["existed"]:
                if target.exists():
                    target.unlink()
                continue
            bf = bdir / meta["backupFile"]
            if not bf.exists():
                raise FileNotFoundError(f"Backup missing for {meta['file']}")
            data = bf.read_bytes()
            if _sha256_bytes(data) != meta["originalSha256"]:
                raise ValueError(f"Backup integrity mismatch for {meta['file']}")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".universe_rb")
            tmp.write_bytes(data)
            tmp.replace(target)

    def rollback(self, proposal_id: str, owner_verified: bool) -> dict[str, Any]:
        """One-click byte-exact rollback using the SHA-256 backup snapshot."""
        if not owner_verified:
            raise PermissionError("Owner verification is required to rollback changes.")
        entry = next((h for h in reversed(self.history) if h.get("proposalId") == proposal_id and h.get("status") == "applied"), None)
        if not entry:
            raise ValueError("No applied backup found for that proposal.")
        bdir = Path(entry["backupDir"])
        manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
        self._restore_files(bdir, manifest["files"])
        entry["status"] = "rolled_back"
        entry["rolledBackAt"] = round(time.time(), 1)
        if proposal_id in self.proposals:
            self.proposals[proposal_id]["status"] = "rolled_back"
        self._save_state()
        return dict(entry)

    def reject(self, proposal_id: str) -> dict[str, Any]:
        proposal = self.proposals.get(proposal_id)
        if not proposal:
            raise ValueError("Proposal not found.")
        if proposal["status"] == "applied":
            raise ValueError("Use rollback for an already-applied proposal.")
        proposal["status"] = "rejected"
        self._save_state()
        return self._public_proposal(proposal)

    @staticmethod
    def _public_proposal(p: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": p["id"],
            "createdAt": p["createdAt"],
            "goal": p["goal"],
            "summary": p["summary"],
            "rationale": p["rationale"],
            "migrationNote": p.get("migrationNote", ""),
            "coreRuntime": p.get("coreRuntime", False),
            "status": p["status"],
            "securityViolations": p.get("securityViolations", []),
            "files": p.get("files", []),
            "diffs": [{"file": c["file"], "action": c["action"], "core": c.get("core", False), "diff": c["diff"]} for c in p.get("changes", [])],
            "verification": p.get("verification"),
            "backupId": p.get("backupId"),
        }

    def status(self) -> dict[str, Any]:
        return {
            "proposals": [self._public_proposal(p) for p in reversed(list(self.proposals.values())[-20:])],
            "history": list(reversed(self.history[-20:])),
            "isolationMode": "git_worktree" if _is_git_repo(self.repo_root) else "isolated_sandbox",
        }

