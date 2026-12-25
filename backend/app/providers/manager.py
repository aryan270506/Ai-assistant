"""Shared, cancellable SSE transport with persistent HTTP connection pooling."""
import asyncio
import inspect
import json
import time

import httpx

from app.config import Config

ENDPOINTS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
}
CALCULATE = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "Evaluate a simple numeric arithmetic expression.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}


class Unavailable(Exception):
    pass


class Refused(Exception):
    pass


class Providers:
    def __init__(self, config: Config, transport=None):
        self.cfg = config
        self.transport = transport
        self.health = {name: "configured" if self.key(name) else "missing" for name in ENDPOINTS}
        self.retry_at = dict.fromkeys(ENDPOINTS, 0.0)
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            limits = httpx.Limits(max_keepalive_connections=6, max_connections=12, keepalive_expiry=60.0)
            self._client = httpx.AsyncClient(
                transport=self.transport,
                trust_env=False,
                timeout=self.cfg.provider_timeout,
                limits=limits,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def key(self, name):
        return getattr(self.cfg, name + "_api_key").get_secret_value().strip()

    def status(self):
        return {
            name: "retry ready" if self.retry_at[name] and time.monotonic() >= self.retry_at[name]
            else state
            for name, state in self.health.items()
        }

    async def stream(self, messages, *, image=False, calculator=None, device_status=None, open_website=None, open_application=None, code_request=None):
        cfg = self.cfg
        names = ["gemini"] if image else dict.fromkeys([cfg.primary_ai_provider, cfg.fallback_ai_provider])
        for name in names:
            if not self.key(name) or time.monotonic() < self.retry_at[name]:
                continue
            body = dict(
                model=getattr(cfg, name + "_model"),
                messages=messages,
                stream=True,
                temperature=cfg.temperature,
                max_completion_tokens=cfg.max_tokens,
            )
            if calculator:
                body["tools"] = [CALCULATE]
            if code_request:
                body.setdefault("tools", []).append({"type": "function", "function": {
                    "name": "code_request",
                    "description": "Only when the current user asks to inspect or change UniVerse itself, "
                                   "prepare a programming proposal, review its status or request rollback review. "
                                   "Never deploy. Do not use for generic programming questions.",
                    "parameters": {"type": "object", "properties": {
                        "operation": {"type": "string", "enum": ["inspect", "propose", "restore", "status"]}
                    }, "required": ["operation"], "additionalProperties": False}
                }})
            if device_status:
                body.setdefault("tools", []).append({"type": "function", "function": {
                    "name": "get_device_status", "description": "Get the current status of the local controller. No remote devices are paired.",
                    "parameters": {"type": "object", "properties": {"device_id": {"type": "string", "enum": ["controller"]}}, "required": ["device_id"], "additionalProperties": False}}})
            if open_website:
                body.setdefault('tools', []).append({'type': 'function', 'function': {'name': 'open_website', 'description': 'Open a supported website on this local device only when the user explicitly requests it. Do not use for other devices.', 'parameters': {'type': 'object', 'properties': {'device_id': {'type': 'string', 'enum': ['controller']}, 'site': {'type': 'string', 'enum': ['youtube', 'youtube_music', 'spotify']}}, 'required': ['device_id', 'site'], 'additionalProperties': False}}})
            if open_application:
                body.setdefault('tools', []).append({'type': 'function', 'function': {'name': 'open_application', 'description': 'Open WhatsApp on this Mac only when explicitly requested. Never claim it opened before the tool returns.', 'parameters': {'type': 'object', 'properties': {'device_id': {'type': 'string', 'enum': ['controller']}, 'application': {'type': 'string', 'enum': ['whatsapp']}}, 'required': ['device_id', 'application'], 'additionalProperties': False}}})
            if name == "groq" and body["model"].startswith("openai/gpt-oss"):
                body.update(reasoning_effort="low", reasoning_format="hidden")
            emitted = False
            for attempt in range(3):
                status = 0
                try:
                    async with asyncio.timeout(cfg.provider_timeout):
                        async for part in self._send(name, body):
                            if isinstance(part, dict):
                                emitted = True
                                function = {'calculate': calculator, 'code_request': code_request, 'get_device_status': device_status, 'open_website': open_website, 'open_application': open_application}.get(part.get('name'))
                                if not function:
                                    raise Refused()
                                try:
                                    args = json.loads(part["arguments"])
                                    if not isinstance(args, dict):
                                        raise ValueError()
                                    answer = function(**args)
                                    if inspect.isawaitable(answer):
                                        answer = await answer
                                except (TypeError, ValueError, ArithmeticError, SyntaxError, PermissionError, RuntimeError, OSError):
                                    answer = "I couldn't complete that request."
                                self.health[name], self.retry_at[name] = "online", 0
                                yield str(answer)
                                return
                            emitted = True
                            yield part
                    if not emitted:
                        raise Refused()
                    self.health[name], self.retry_at[name] = "online", 0
                    return
                except httpx.HTTPStatusError as error:
                    status = error.response.status_code
                    if status not in (408, 429, 500, 502, 503, 504):
                        self.health[name] = "check configuration"
                        raise Refused() from None
                except (httpx.TransportError, TimeoutError, Unavailable, KeyError, ValueError, IndexError):
                    pass
                self.health[name] = "rate limited" if status == 429 else "unavailable"
                self.retry_at[name] = time.monotonic() + (60 if status == 429 else 15)
                if emitted:
                    raise Unavailable()
                if status in (408, 429) or attempt == 2 or not status:
                    break
                await asyncio.sleep(0.2 * 2**attempt)
        raise Unavailable()

    async def _send(self, name, body):
        headers = {"Authorization": "Bearer " + self.key(name)}
        function = {}
        client = self._get_client()
        async with client.stream("POST", ENDPOINTS[name], headers=headers, json=body) as response:
            if response.is_error:
                data = (await response.aread()).lower()
                if any(s in data for s in (b"safety", b"blocked", b"content_filter", b"policy", b"prohibited")):
                    raise Refused()
                response.raise_for_status()
            ended = False
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    ended = True
                    break
                chunk = json.loads(payload)
                if chunk.get("error") or chunk.get("promptFeedback", {}).get("blockReason"):
                    raise Refused()
                if not chunk.get("choices"):
                    if "usage" not in chunk:
                        raise Refused()
                    continue
                choice = chunk["choices"][0]
                delta = choice.get("delta") or {}
                reason = choice.get("finish_reason")
                if delta.get("refusal") or reason not in (None, "stop", "length", "tool_calls"):
                    raise Refused()
                if reason:
                    ended = True
                for call in delta.get("tool_calls") or []:
                    if call.get("index", 0) != 0:
                        raise Refused()
                    for k, v in call.get("function", {}).items():
                        function[k] = function.get(k, "") + (v or "")
                if delta.get("content"):
                    yield delta["content"]
            if not ended:
                raise Unavailable()
            if function:
                yield function
