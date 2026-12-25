"""Voice and touchscreen entry points share a single, bounded proposal worker."""
import asyncio
import re
import time

import psutil

from app.tools.commands import sensitive

COLORS = {
    "red": "#ff4040", "blue": "#287aff", "green": "#35e888", "purple": "#a875ff",
    "cyan": "#35e5ff", "white": "#fafcff", "pink": "#ff7ac7", "gold": "#ffcb55",
    "orange": "#ff8a40", "yellow": "#ffe465", "violet": "#9966ff",
    "लाल": "#ff4040", "नीला": "#287aff", "निळा": "#287aff", "हरा": "#35e888", "हिरवा": "#35e888",
}
SPHERE = re.compile(r"particle|sphere|orb\b|गोला|गोलाचा|गोल्याचा|कणांचा", re.I)
GOAL = re.compile(
    r"^(?:(?:hello )?uni[ -]?verse[, ]+)?(?:please |can you |could you )?"
    r"(?:change|make|update|improve|fix|refactor|optimi[sz]e|migrate|port|add|build|create|remove|"
    r"diagnose|inspect|analyse|analyze|debug|reduce|rewrite|implement)\b.*"
    r"(?:your (?:own |marathi |hindi |english |audio[- ])?(?:memory consumption|ram|cpu|speech|recognition|"
    r"voice|code|architecture|audio|source|app|screen|ui|frontend|backend|performance|particle|sphere|orb|"
    r"device integration|dependenc)|(?:particle )?sphere|audio[- ]processing|a new feature|codebase|source code|"
    r"backend module|frontend module|yourself)", re.I)
MIGRATION = re.compile(r"migrat|\bport\b|rust|c\+\+|golang|typescript|rewrite", re.I)


def intent(text):
    q = text.lower().strip(" ?!.,।")
    if re.fullmatch(r"(?:universe[, ]+)?(?:restore (?:your |the )?previous version|roll[ ]?back(?: (?:the |your )?last (?:change|update))?)", q):
        return "restore"
    if re.fullmatch(r"(?:universe[, ]+)?(?:inspect|check|describe) (?:your |the )?(?:architecture|codebase|repository)", q):
        return "inspect"
    if re.fullmatch(r"(?:code|update|proposal|coding task) status", q):
        return "status"
    if GOAL.search(q) or (SPHERE.search(q) and re.search(r"बदल|करो|कर", q)):
        return "propose"
    return None


class CodeJobs:
    def __init__(self, engine):
        self.engine = engine
        self.task = None
        self.message = ""
        self.color_until = self.feature_until = 0
        self.review = None
        self.mutating = False

    @property
    def running(self):
        return self.mutating or bool(self.task and not self.task.done())

    def view(self):
        return dict(**self.engine.agent.status(), message=self.message,
                    running=self.running, review=self.review, supervised=self.engine.agent.supervised)

    def report(self, message):
        self.message = message
        if self.engine.verified:
            self.engine.send("agent.status", **self.view())

    def request(self, operation, goal="", migration=False):
        e = self.engine
        if not e.verified:
            return "Unlock owner controls in Settings first."
        if operation == "status":
            return self.message or "There are no active coding tasks."
        if self.running:
            return "One update is in progress. Check its status in Settings."
        if operation == "restore":
            entry = next((h for h in reversed(e.agent.history) if h["status"] == "applied"), None)
            if not entry:
                return "There is no applied update to restore."
            self.review = entry["proposalId"]
            self.report("Review the backup and confirm Rollback to restore it.")
            return self.message
        if operation not in ("inspect", "propose", "verify"):
            raise ValueError("Invalid coding operation")
        if operation == "propose" and (sensitive(goal) or len(goal) > 600):
            return "Use a short programming request without private details."
        if operation == "propose" and SPHERE.search(goal) and re.search(r"colou?r|रंग", goal, re.I):
            if not re.search(r"#[0-9a-f]{6}|(?<!\w)(?:" + "|".join(COLORS) + r")(?!\w)", goal, re.I):
                self.color_until = time.monotonic() + 30
                return "Which colour would you like for the sphere?"
        if re.fullmatch(r"(?:universe[, ]+)?create a new feature[.?!]*", goal, re.I):
            self.feature_until = time.monotonic() + 30
            return "What should the new feature do?"
        self.review = None
        self.task = e.spawn(self._run(operation, goal, migration or bool(MIGRATION.search(goal))))
        self.report("Inspecting the project…")
        return "I'll check the project in the background. You can review the result in Settings."

    async def _run(self, operation, goal, migration):
        e = self.engine
        agent = e.agent
        result = "The update could not be prepared. No changes were applied."
        try:
            if operation == "inspect":
                info = await asyncio.to_thread(agent.inspect_repo)
                if e.verified:
                    e.send("agent.inspected", **info)
                result = (f"I found {len(info['backendModules'])} backend modules, "
                          f"{len(info['frontendModules'])} frontend modules and {len(info['tests'])} test files.")
                return
            if operation == "verify":
                pid = goal
            else:
                if not e.verified:
                    return
                match = re.search(r"#[0-9a-f]{6}|(?<!\w)(?:" + "|".join(COLORS) + r")(?!\w)", goal.lower())
                if SPHERE.search(goal) and match:
                    color = COLORS.get(match[0], match[0])
                    prop = await asyncio.to_thread(self._color, color, goal)
                else:
                    self.report("Preparing a code proposal…")
                    agent.metrics = dict(profile=e.cfg.device_profile, cpuPercent=e.hardware.get("cpu"),
                                         memoryMiB=e.hardware.get("processMB"), recognitionMs=e.recognition.stt_ms,
                                         synthesisMs=e.speech.tts_ms, droppedFrames=e.recognition.dropped_frames,
                                         underruns=e.speech.player.underruns)
                    prop = await agent.propose(goal, e.providers, include_migration=migration)
                pid = prop["id"]
                if prop["status"] != "draft":
                    result = "Review the analysis in Settings." if prop["status"] == "advisory" else "Blocked by the update policy."
                    return
            self.review = pid
            # On small machines, wait for speech and pressure to subside before compiling.
            if e.cfg.device_profile == "raspberry_pi":
                for _ in range(60):
                    if not e.busy and psutil.virtual_memory().available > 750 * 2**20 and psutil.cpu_percent() < 80:
                        break
                    self.report("Waiting for voice processing or memory pressure to ease…")
                    await asyncio.sleep(2)
                else:
                    result = "Verification deferred. Retry from Settings when the device is idle."
                    return
            self.report("Running restricted checks…")
            prop = await asyncio.to_thread(agent.stage_and_verify, pid)
            result = ("Checks passed. Review the changes and approve them in Settings."
                      if prop["status"] == "pending_approval" else "Verification failed. Open Settings for details.")
        except (ValueError, OSError, RuntimeError) as exc:
            result = f"Proposal failed ({type(exc).__name__}). Check the request and try again."
        except Exception as exc:
            result = f"Code assistant unavailable ({type(exc).__name__}). No changes applied."
        finally:
            self.task = None
            self.report(result)

    def _color(self, color, goal):
        agent = self.engine.agent
        path = "src/store/useDeviceStore.ts"
        source = agent.validate_path(path).read_text()
        old = re.search(r"color: '#[0-9a-fA-F]{6}'", source)
        if not old:
            raise ValueError("Unknown sphere theme")
        return agent.create_proposal(goal, f"Set sphere colour to {color}",
                                     "Update the shared base colour for both sphere renderers.",
                                     [{"file": path, "edits": [{"target": old[0], "replacement": f"color: '{color}'"}]}])
