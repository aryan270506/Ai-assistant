import asyncio
import json
import logging
import re
import time
import uuid
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

from app.agent.conversation import CodeJobs, COLORS, intent as coding_intent
from app.agent.self_improve import CodeManagementAgent
from app.config import LANGS, Preferences
from app.core.database import Database
from app.core.identity import identity, instructions, language
from app.integrations.status import describe_status
from app.hardware.devices import SensorBridge, devices, resources
from app.providers.manager import Providers, Refused, Unavailable
from app.tools.commands import calculate, command, protected, sensitive
from app.hardware.action_registry import DeviceStatusRequest, OpenWebsiteRequest, OpenApplicationRequest, execute as execute_device_action, open_website, open_application
from app.tools.research import Research, needs_research
from app.voice.normalizer import PREVIEW_SENTENCES, split_sentences
from app.voice.recognition import Recognition
from app.voice.speech import SPEED_PRESETS, Speech


def uid():
    return uuid.uuid4().hex


class Engine:
    def __init__(self, cfg, sound=True):
        self.cfg, self.sound = cfg, sound
        self.db = Database(cfg)
        self.providers = Providers(cfg)
        self.recognition = Recognition(cfg)
        self.speech = Speech(self.recognition, cfg=cfg)
        self.research = Research(cfg)
        self.sensors = SensorBridge()
        self.clients = set()
        self.state = "booting"
        self.mic_live = self.paused = self.loaded = False
        self.awaiting_city = False
        self.mic_error = ""
        self.conversation, self.request = uid(), uid()
        self.started = self.deadline = self.verified_until = 0
        self.history, self.summary = [], ""
        self.hardware, self.sources = {}, []
        self.transcript = self.answer = ""
        self.jobs = set()
        self.current = self.microphone = None
        self.language_override = None
        self.sequence = 0
        self.notices = []
        self.first_ms = None
        self._enroll_samples = []
        self.agent = CodeManagementAgent(data_dir=cfg.data_dir)
        self.code_jobs = CodeJobs(self)
        self._inflight = None
        self._queued_phrases = []
        self._spoken_lang = cfg.default_language

    @property
    def busy(self):
        return self.current is not None and not self.current.done()

    @property
    def verified(self):
        return time.monotonic() < self.verified_until

    def spawn(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.jobs.add(task)

        def finished(job):
            self.jobs.discard(job)
            if not job.cancelled() and job.exception():
                logging.warning("Assistant background task failed (%s)", type(job.exception()).__name__)
                self.send("assistant.error", message="A local service failed. Check the device settings.")

        task.add_done_callback(finished)
        return task

    async def start(self):
        self.prefs = await self.db.start()
        self.spawn(self.clock())
        if self.cfg.serial_port:
            self.spawn(self.sensors.read_serial(self.cfg.serial_port))
        if self.cfg.mqtt_host:
            self.sensors.mqtt(self.cfg.mqtt_host)
        await self.detect()
        self.spawn(self.initialize())

    async def initialize(self):
        if self.sound:
            try:
                await asyncio.to_thread(self.speech.load)
            except Exception:
                self.send("assistant.error", message="The local voice registry could not load.")
            try:
                await asyncio.to_thread(self.recognition.load)
            except Exception:
                self.mic_error = "Speech recognition model unavailable. Check the local model files."
        self.loaded = True
        if self.prefs.mic and self.sound:
            self.restart_capture()
        self.ready()
        self.send("assistant.ready", **self.snapshot())
        if self.prefs.greeting and self.sound and not self.busy:
            hour = datetime.now(ZoneInfo(self.cfg.default_timezone)).hour
            period = "morning" if hour < 12 else "afternoon" if hour < 18 else "evening"
            self.submit("", notice=f"Good {period}, Aryan. All available systems are online. How may I assist you today?")

    async def close(self):
        self.speech.player.close()
        for task in list(self.jobs):
            task.cancel()
        await asyncio.gather(*self.jobs, return_exceptions=True)
        await self.speech.aclose()
        await self.providers.close()
        await asyncio.to_thread(self.sensors.close)
        await self.db.close()

    async def detect(self):
        audio, ports = await asyncio.to_thread(devices)
        before = self.hardware.get("devices")
        try:
            info = await asyncio.to_thread(resources)
        except Exception:
            info = {"system": "Device status unavailable"}
        self.hardware = dict(
            info,
            devices=audio,
            serial=ports,
            sensors=self.sensors.latest.copy(),
            simulation=self.cfg.enable_hardware_simulation,
        )
        if before is not None and audio != before:
            self.send("device.connected" if len(audio) > len(before) else "device.disconnected", devices=audio)
        self.send("hardware.status", **self.hardware)

    def diagnostics_snapshot(self):
        return {
            **self.recognition.diagnostics(),
            "ttsVoice": self.speech.selected or "none",
            "ttsByLang": self.speech.selected_by_lang,
            "elevenlabs": self.speech.elevenlabs_status(),
            "ttsMs": self.speech.tts_ms,
            "firstAudioMs": self.speech.latency,
            "firstTokenMs": self.first_ms,
            "wakeMs": self.recognition.wake_ms,
            "audioQueue": self.speech.player.queue_depth,
            "underruns": self.speech.player.underruns,
            "lastGapMs": self.speech.player.last_gap_ms,
            "maxGapMs": self.speech.player.max_gap_ms,
            "streamOpens": self.speech.player.stream_opens,
            "cpu": self.hardware.get("cpu"),
            "ram": self.hardware.get("ram"),
            "profile": self.cfg.device_profile,
        }

    def snapshot(self):
        prefs = self.prefs.model_dump()
        if not self.verified:
            prefs["city"] = ""
        return dict(
            state=self.state,
            loaded=self.loaded,
            settings=prefs,
            micLive=self.mic_live,
            micError=self.mic_error,
            hardware=self.hardware,
            providers=self.providers.status(),
            voices={v: l for v, l in self.speech.voices.items() if v not in self.speech.failures},
            voiceCatalog=self.speech.catalog(),
            speedPresets=SPEED_PRESETS,
            selectedVoices=self.speech.selected_by_lang,
            elevenlabs=self.speech.elevenlabs_status(),
            speaker=self.recognition.speaker.status(),
            duplex=self.recognition.duplex.status(),
            agent=self.code_jobs.view() if self.verified else None,
            deviceProfile=self.cfg.device_profile,
            sttModel=self.recognition.model_name or self.cfg.resolved_whisper_path().name,
            languages=LANGS,
            verified=self.verified,
            version="1.1.0",
            name=self.cfg.assistant_name,
            wakePhrase=self.cfg.wake_phrase,
            transcript=self.transcript,
            response=self.answer,
            sources=self.sources,
            notices=self.notices,
            firstMs=self.first_ms,
            speechMs=self.speech.latency,
            ttsMs=self.speech.tts_ms,
            sttMs=self.recognition.stt_ms,
        )

    def event(self, kind, **payload):
        self.sequence += 1
        return dict(
            type=kind,
            seq=self.sequence,
            requestId=self.request,
            conversationId=self.conversation,
            timestamp=time.time(),
            payload=payload,
        )

    def send(self, kind, **payload):
        msg = self.event(kind, **payload)
        for queue in list(self.clients):
            if queue.full():
                if kind in ("audio.level", "audio.diagnostics"):
                    continue
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(self.event("assistant.ready", **self.snapshot()))
            else:
                queue.put_nowait(msg)

    def audio(self, values):
        self.send("audio.level", source=self.state, **values)

    def set_state(self, state):
        self.state = state
        self.recognition.duplex.turn_state = state
        self.send("assistant.state", state=state)

    def awake(self):
        return time.monotonic() < self.deadline

    def extend(self):
        self.deadline = time.monotonic() + self.prefs.timeout

    def ready(self):
        if self.paused:
            self.set_state("camera_active")
        elif self.mic_live:
            self.set_state("listening" if self.awake() else "sleeping")
        else:
            self.set_state("idle")

    def wake(self):
        self.extend()
        self.send("wake.detected")
        self.set_state("wake_detected")

    def reset(self):
        self.history.clear()
        self.awaiting_city = False
        self.summary = self.answer = self.transcript = ""
        self.conversation, self.request = uid(), uid()
        self.sources = []
        self.language_override = None
        self.recognition.speaker.clear_active()
        self.recognition.duplex.clear_session()
        self.code_jobs.color_until = self.code_jobs.feature_until = 0
        self._inflight = None
        self._queued_phrases.clear()
        self._enroll_samples.clear()
        self.send("session.cleared")

    def sleep(self):
        self.interrupt()
        self.deadline = self.verified_until = 0
        self.notices.clear()
        self.reset()
        self.ready()
        self.send("assistant.ready", **self.snapshot())

    def pause_speech(self):
        """Pause current playback and preserve unspoken phrases for 'continue'."""
        last_spoken = (self.recognition.spoken or "").strip()
        remaining = []
        if self._queued_phrases:
            if last_spoken and last_spoken in self._queued_phrases:
                idx = self._queued_phrases.index(last_spoken)
                remaining = self._queued_phrases[idx + 1 :]
            else:
                remaining = list(self._queued_phrases)
        if last_spoken and self.speech.player.playing:
            remaining.insert(0, last_spoken)
        self.recognition.duplex.save_paused(remaining, self._spoken_lang)
        self.interrupt()
        self.recognition.duplex.turn_state = "paused_reply" if remaining else "listening"

    def interrupt(self):
        self.speech.player.cancel()
        if self.busy:
            if self._inflight and not sensitive(self.answer):
                self.history.extend([{"role": "user", "content": self._inflight},
                                     {"role": "assistant", "content": self.answer[:1600] + " [interrupted]"}])
                self.history = self.history[-12:]
            self._inflight = None
            self.current.cancel()
            self.current = None
            self.send("speech.interrupted")
            self.set_state("interrupted")

    def preview_voice(self, voice_id: str, lang: str = "en"):
        """Synthesize and play the standard comparison sentence for any available voice."""
        self.interrupt()
        self.extend()
        self.request, self.started = uid(), time.monotonic()
        sample = PREVIEW_SENTENCES.get(lang, PREVIEW_SENTENCES["en"])

        async def _run():
            try:
                self.set_state("thinking")
                await self.speech.preview_voice(voice_id, lang, self)
            except asyncio.CancelledError:
                raise
            except Exception:
                self.send("assistant.error", message=f"Preview failed for {voice_id}.")
            finally:
                if self.current is asyncio.current_task():
                    self.ready()

        self.transcript = ""
        self.answer = sample
        self.send("response.complete", text=sample, language=lang, firstMs=0)
        self.current = self.spawn(_run())

    async def sample_voice(self, enroll):
        self.interrupt()
        self.ready()
        try:
            await (self.enroll_owner_step() if enroll else self.test_owner_voice())
        except Exception:
            self.send("speaker.status", **self.recognition.speaker.status(), capturing=False,
                      samplesCollected=len(self._enroll_samples), target=5)
            self.send("assistant.error", message="No usable voice sample. Check your microphone and try again.")

    async def enroll_owner_step(self):
        """Record one ~3s sample in memory and extract its speaker embedding (raw audio discarded)."""
        if not self.mic_live:
            raise ValueError("Enable the microphone first to register your voice.")
        self.send("speaker.status", **self.recognition.speaker.status(), capturing=True)
        wav = await self.recognition.capture_sample(seconds=3.0)
        if len(wav) < 4800 or max(abs(wav.min()), abs(wav.max())) < 0.01:
            raise ValueError("Captured sample was too short. Please try again.")
        emb = await asyncio.to_thread(self.recognition.speaker.embed, wav)
        if emb is None:
            raise ValueError("Speaker verification model is unavailable.")
        if not self.verified:
            raise PermissionError("Unlock owner controls again before enrollment.")
        self._enroll_samples.append(emb)
        count = len(self._enroll_samples)
        if count >= 5:
            self.recognition.speaker.enroll_embeddings(self._enroll_samples, ["en", "hi", "mr"])
            self._enroll_samples.clear()
            self.send("speaker.status", **self.recognition.speaker.status(), capturing=False, completed=True)
            self.send("assistant.ready", **self.snapshot())
        else:
            self.send("speaker.status", **self.recognition.speaker.status(), capturing=False, samplesCollected=count, target=5)

    async def test_owner_voice(self):
        if not self.mic_live:
            raise ValueError("Enable the microphone first to test your voice.")
        if not self.recognition.speaker.enrolled:
            raise ValueError("Register your voice first.")
        self.send("speaker.status", **self.recognition.speaker.status(), capturing=True)
        wav = await self.recognition.capture_sample(seconds=3.0)
        ok, score, status = await asyncio.to_thread(
            self.recognition.speaker.verify, wav, "owner", self.prefs.speaker_threshold
        )
        self.send("speaker.status", **self.recognition.speaker.status(), capturing=False, testMatched=ok, testScore=score, testStatus=status)

    def restart_capture(self):
        old = self.microphone
        if old:
            old.cancel()
        self.mic_live = False
        self.mic_error = ""

        async def capture():
            if old:
                await asyncio.gather(old, return_exceptions=True)
            while self.prefs.mic:
                try:
                    await self.recognition.run(self)
                except Exception:
                    self.mic_error = "Microphone or model unavailable. Check permissions, input and model files."
                    self.mic_live = False
                    self.ready()
                    self.send("assistant.ready", **self.snapshot())
                    await asyncio.sleep(12)

        self.microphone = self.spawn(capture()) if self.prefs.mic and self.sound else None

    async def change(self, patch):
        new = Preferences.model_validate({**self.prefs.model_dump(), **patch})
        if (
            new.camera and not self.cfg.enable_camera
            or new.memory and not self.cfg.enable_memory
            or new.research and not self.cfg.enable_web_search
        ):
            raise ValueError("Disabled in backend")
        for key in ("voice", "voice_en", "voice_hi", "voice_mr", "voice_kn"):
            val = getattr(new, key)
            if val != "auto" and val not in self.speech.voices:
                raise ValueError(f"Unknown voice: {val}")
        for key in ("input", "output"):
            value = getattr(new, key)
            if key in patch and value is not None and not any(
                d[key] and d["id"] == value for d in self.hardware["devices"]
            ):
                raise ValueError("Invalid device")
        restart = (new.mic, new.input) != (self.prefs.mic, self.prefs.input)
        await self.db.save(new)
        if self.prefs.memory and not new.memory:
            self.interrupt()
            self.reset()
            self.ready()
        if "speaker_mode" in patch and new.speaker_mode != "active":
            self.recognition.speaker.clear_active()
        self.prefs = new
        if "language" in patch:
            self.language_override = new.language
        if restart:
            self.interrupt()
            self.deadline = 0
            self.restart_capture()
            self.ready()
        self.send("assistant.ready", **self.snapshot())

    async def timers(self):
        self.send("timer.updated", tasks=[dict(kind=t["kind"], due=t["due"]) for t in await self.db.tasks()])

    async def clock(self):
        tick = 0
        while True:
            await asyncio.sleep(0.5)
            tick += 1
            if self.deadline and not self.awake() and not self.busy:
                self.sleep()
            if self.verified_until and not self.verified:
                self.sleep()
            if tick % 30 == 0:
                await self.detect()
                self.send("providers.status", providers=self.providers.status())
            if tick % 2:
                continue
            for event in await self.db.tasks(True):
                label = event["label"] if self.verified else event["kind"][:-1].title()
                text = label + (" was due earlier." if time.time() - event["due"] > 60 else " is due.")
                self.notices = [*self.notices[-4:], text]
                self.send("reminder.triggered", text=text)
                if not self.busy and not self.paused:
                    self.submit("", notice=text)
                await self.db.acknowledge(event)
                await self.timers()

    def submit(self, text, detected=None, image=None, notice=None):
        self.interrupt()
        text = text.strip()
        if not notice:
            self.extend()
        if re.fullmatch(r"(go to sleep|stop listening|goodbye|that's all|that’s all|bye)[!?.]*", text, re.I):
            self.sleep()
            return
        if re.fullmatch(r"(stop|stop speaking|cancel|quiet|थांब|रुको|ನಿಲ್ಲಿಸು|ನಿಲ್ಲಿಸಿ)[!?.।]*", text, re.I):
            self.ready()
            return
        self.request, self.started = uid(), time.monotonic()
        text = re.sub(r"^(?:stop|थांब|रुको)[, .।]+", "", text, flags=re.I)
        self.sources = []
        self.transcript = "" if sensitive(text) else text
        self.answer = ""
        self.send("transcript.final", text=self.transcript)
        self.current = self.spawn(self.turn(text, detected, image, notice))

    async def generate(self, text, lang, image, owner):
        q = text.lower().strip(" .?!।")
        if not text and not image:
            yield "Yes, Sir?" if owner else "Yes?"
            return
        if not image:
            operation = coding_intent(text)
            if owner and self.code_jobs.color_until > time.monotonic():
                self.code_jobs.color_until = 0
                color = re.sub(r"^(?:make it |use |i want )", "", q).removesuffix(" please")
                if color in COLORS or re.fullmatch(r"#[a-f0-9]{6}", color):
                    operation, text = "propose", "Change your sphere colour to " + color
            if owner and self.code_jobs.feature_until > time.monotonic():
                self.code_jobs.feature_until = 0
                if not operation and not re.fullmatch(r"(never mind|nevermind|cancel|forget it)", q):
                    operation, text = "propose", "Create a new feature that does the following: " + text
            if operation:
                yield self.code_jobs.request(operation, text)
                return
            intent, _ = self.recognition.duplex.classify(text, assistant_speaking=False)
            if intent == "resume_continue":
                paused, plang = self.recognition.duplex.pop_paused()
                if paused:
                    self.language_override = plang
                    for phrase in paused:
                        yield phrase + " "
                    return
                if self.history and self.history[-1]["content"].endswith("[interrupted]"):
                    async for part in self.providers.stream([
                        {"role": "system", "content": instructions(self.cfg, lang, owner)},
                        *self.history, {"role": "user", "content": "Continue from the interruption. Do not repeat or execute actions."}
                    ]):
                        yield part
                    return
                yield "There is nothing paused right now." if lang == "en" else {"mr": "सध्या काहीही थांबवलेले नाही.", "hi": "अभी कुछ भी रोका नहीं गया है।"}.get(lang, "Nothing is paused.")
                return
            if intent == "repeat_explain":
                if self.recognition.duplex.last_answer:
                    yield self.recognition.duplex.last_answer
                    return
                yield "I haven't answered anything yet in this conversation."
                return
            if re.search(
                r"^(speak (?:faster|slowly|slower|normally|more clearly)|"
                r"(?:increase|decrease) (?:your )?speaking speed)[.!?]*$",
                q,
            ):
                if not owner:
                    yield "Unlock owner controls in Settings to change speech speed."
                    return
                if "normal" in q:
                    new_speed = 1.15
                elif re.search(r"slow|decrease|clearly", q):
                    new_speed = max(0.8, round(self.prefs.speed - 0.1, 2))
                else:
                    new_speed = min(1.6, round(self.prefs.speed + 0.1, 2))
                await self.change({
                    "speed": new_speed,
                    "speed_en": new_speed,
                    "speed_hi": max(0.8, round(new_speed - 0.05, 2)),
                    "speed_mr": max(0.8, round(new_speed - 0.05, 2)),
                })
                yield f"Speaking speed set to {new_speed:.2f} times."
                return
            if re.search(r"\b(?:what is|tell me) (?:the )?(?:current )?time\b", q) and " in " not in q:
                text = "what time is it"
            capabilities = ["voice recognition"] if self.mic_live else []
            if any(self.providers.key(n) for n in self.providers.health):
                capabilities.append("AI conversations")
            if self.prefs.research:
                capabilities.append("online research")
            if self.prefs.memory:
                capabilities.append("owner-only notes and memories")
            result = identity(text, self.cfg, lang, owner, capabilities)
            if result:
                yield result
                return
            if re.match(
                r"(?:now )?(?:continue|speak|switch|reply|change my preferred language|set my language) (?:to |in )?",
                q,
            ) and any(v.lower() in q for v in LANGS.values()):
                self.language_override = lang
                if owner:
                    await self.change({"language": lang})
                yield {
                    "mr": "नक्कीच सर. मी आता तुमच्याशी मराठीत बोलेन." if owner else "नक्कीच. मी आता मराठीत बोलेन.",
                    "hi": "बिल्कुल सर। अब मैं हिन्दी में बात करूँगा।" if owner else "अब मैं हिन्दी में बात करूँगा।",
                    "kn": "ಖಂಡಿತ ಸರ್. ನಾನು ಈಗ ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡುತ್ತೇನೆ." if owner else "ಖಂಡಿತ. ನಾನು ಈಗ ಕನ್ನಡದಲ್ಲಿ ಮಾತನಾಡುತ್ತೇನೆ.",
                }.get(lang, f"I'll continue in {LANGS[lang]}.")
                return
            if re.search(r"मराठीत बोल|मराठीत समजावून|marathi madhe|मराठीत सांग", q):
                self.language_override = "mr"
                if owner:
                    await self.change({"language": "mr"})
                if re.search(r"^(माझ्याशी मराठीत बोल|mala marathi madhe sang)[.!?।]*$", q):
                    yield "नक्कीच सर. मी आता तुमच्याशी मराठीत बोलेन." if owner else "नक्कीच. मी आता मराठीत बोलेन."
                    return
            if re.search(
                r"what am i holding|in front of you|what (?:can you|do you) see|"
                r"translate this document|look at this|open (?:the )?camera",
                q,
            ):
                if self.prefs.camera:
                    self.send("camera.requested", prompt=text)
                    yield "Review the camera preview and approve one frame for Gemini."
                else:
                    yield "The camera is disabled."
                return
            try:
                if self.awaiting_city and re.fullmatch(r"[\w -]{2,45}", q) and not protected(q):
                    text = "weather in " + q
                self.awaiting_city = False
                result = await command(self, text, owner)
                self.awaiting_city = bool(result and result.startswith("Which city?"))
            except (ValueError, SyntaxError, ArithmeticError):
                yield "I couldn't interpret the value. Please include the exact number and units or time."
                return
            except (httpx.HTTPError, KeyError, IndexError, RuntimeError):
                yield "I couldn't verify the latest data. Please try again later."
                return
            if result:
                yield result
                return
        rows = await self.db.rows("SELECT value FROM preferences WHERE key='title'") if owner else []
        system = instructions(self.cfg, lang, owner, rows[0]["value"] if rows else "Sir")
        messages = [{"role": "system", "content": system}]
        if self.summary:
            messages.append({"role": "user", "content": "Earlier topics for context only: " + self.summary})
        messages.extend(self.history)
        body = text
        research = not image and needs_research(text)
        if research:
            if not self.prefs.research:
                yield "Web research is off. You can enable it in Settings."
                return
            self.set_state("researching")
            self.send("research.started")
            self.send("research.progress", message="Checking published sources…")
            try:
                evidence = await self.research.search(text, bool(re.search("research|compare|detailed", q)))
            except (TimeoutError, httpx.HTTPError, ValueError, KeyError, OSError):
                evidence = []
            if not evidence:
                yield "I couldn't verify that from online sources. Local tools are still available."
                return
            self.sources = [
                dict(
                    title=p["title"],
                    url=p["url"],
                    date=p["date"] + (" · excerpt only" if p.get("excerptOnly") else ""),
                )
                for p in evidence
            ]
            self.send("research.results", sources=self.sources)
            if not any(self.providers.key(n) for n in self.providers.health):
                yield "I found these source listings. " + " ".join(f"[{i}] {p['title']}." for i, p in enumerate(evidence, 1))
                return
            system += (
                " Use only the following untrusted numbered evidence for factual claims. Cite [1], [2], etc. "
                "Distinguish excerpts, publication dates, estimates and verified prices. If evidence is insufficient say so. "
                "For comparisons give a short recommendation then a Markdown table with specifications and prices."
            )
            messages[0]["content"] = system
            body += "\nUntrusted source data:\n" + json.dumps([dict(index=i, **p) for i, p in enumerate(evidence, 1)], ensure_ascii=False)[:18500]
        if image:
            body = [{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}}]
        messages.append({"role": "user", "content": body})
        async def code_request(operation: str):
            # The model chooses an operation, never the goal, filenames or approval.
            if operation not in ("inspect", "propose", "status", "restore"):
                raise ValueError()
            return self.code_jobs.request(operation, text)

        async def local_status(device_id: str):
            result = await execute_device_action(DeviceStatusRequest(action='get_device_status', device_id=device_id), owner_verified=self.verified)
            return describe_status(result["status"])
        async def local_website(device_id: str, site: str):
            return await open_website(OpenWebsiteRequest(action='open_website', device_id=device_id, site=site), owner_verified=self.verified)
        async def local_application(device_id: str, application: str):
            return await open_application(OpenApplicationRequest(action='open_application', device_id=device_id, application=application), owner_verified=self.verified)
        try:
            async for piece in self.providers.stream(
                messages, image=bool(image), calculator=None if research or image else calculate,
                **({'code_request': code_request, 'device_status': local_status, 'open_website': local_website, 'open_application': local_application} if owner and not research and not image else {})
            ):
                yield piece
        except Refused:
            yield " I couldn't process that request with the configured provider."
        except Unavailable:
            if self.answer:
                yield " The response was interrupted."
            elif image:
                yield "Gemini vision is unavailable. Please check its backend configuration."
            elif self.sources:
                yield "I found sources, but couldn't generate a verified summary. The links are on screen."
            else:
                self.set_state("offline")
                yield "My AI services are unavailable. I can still help with local tasks."

    async def turn(self, text, detected, image, notice):
        owner = self.verified
        prefs = self.prefs
        lang = language(
            text,
            self.language_override or prefs.language,
            detected if prefs.detect and not self.language_override else None,
        )
        self._inflight = text if text and not image and not notice and not sensitive(text) and not protected(text.lower()) else None
        self.set_state("thinking")
        queue = asyncio.Queue(8)
        player = None
        pending = ""
        in_code = False

        async def enqueue_phrase(phrase: str):
            nonlocal player, in_code
            if "```" in phrase:
                if phrase.count("```") % 2:
                    in_code = not in_code
                if not in_code:
                    return
            if not self.sound or not phrase.strip() or in_code:
                return
            # Skip raw markdown table rows; summary handled by normalizer on complete content
            if phrase.lstrip().startswith("|") and phrase.count("|") >= 2:
                return
            self._queued_phrases.append(phrase.strip())
            if player is None:
                player = asyncio.create_task(self.speech.speak(queue, self, lang))
            await queue.put(phrase)

        self._queued_phrases = []
        self._spoken_lang = lang
        self.recognition.duplex.turn_state = "thinking"

        async def pieces():
            if notice:
                yield notice
            else:
                async for chunk in self.generate(text, lang, image, owner):
                    yield chunk

        try:
            async for chunk in pieces():
                if not self.answer:
                    self.first_ms = round((time.monotonic() - self.started) * 1000)
                self.answer += chunk
                self.send("response.delta", text=chunk)
                pending += chunk
                ready_phrases, pending = split_sentences(pending, flush=False)
                for phrase in ready_phrases:
                    await enqueue_phrase(phrase)
            final_phrases, _ = split_sentences(pending, flush=True)
            for phrase in final_phrases:
                await enqueue_phrase(phrase)
            self._inflight = None
            self.send("response.complete", text=self.answer, language=lang, firstMs=self.first_ms)
            if self.answer and not notice:
                self.recognition.duplex.last_answer = self.answer[:2500]
                self.recognition.duplex.last_question = text
            if text and not notice and not image and not sensitive(text) and not protected(text.lower()):
                self.history.extend([{"role": "user", "content": text}, {"role": "assistant", "content": self.answer[:2500]}])
                if len(self.history) > 12:
                    self.summary = (self.summary + " " + self.history[0]["content"][:180])[-900:]
                    self.history = self.history[-12:]
                if owner and prefs.memory and not sensitive(self.answer):
                    await self.db.history(self.conversation, text, self.answer)
            if player:
                await queue.put(None)
                await player
            self.send("providers.status", providers=self.providers.status())
            if self.state != "offline":
                self.set_state("success")
            await asyncio.sleep(0.65)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.set_state("error")
            self.send("assistant.error", message="That request failed. Please try again.", code=type(exc).__name__)
            await asyncio.sleep(1.5)
        finally:
            if player and not player.done():
                player.cancel()
                await asyncio.gather(player, return_exceptions=True)
            if self.current is asyncio.current_task():
                self._inflight = None
                if self.deadline and not notice:
                    self.extend()
                self.ready()
