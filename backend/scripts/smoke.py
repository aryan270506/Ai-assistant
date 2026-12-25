"""Check readiness, device discovery and reconnect without opening the microphone."""
import asyncio
import json
import time

import httpx
from websockets.asyncio.client import connect
from app.config import Config


async def main():
    port = Config().backend_port
    async with httpx.AsyncClient(trust_env=False) as client:
        health = (await client.get(f"http://127.0.0.1:{port}/health")).raise_for_status().json()
        assert health["ready"]
        print("Ready", health["state"], "configured providers", health["configured"])
    for _ in range(2):
        started = time.perf_counter()
        async with connect(f"ws://127.0.0.1:{port}/ws/assistant", origin="http://127.0.0.1:5173",
                           proxy=None) as ws:
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), 4))
                if event["type"] == "assistant.ready":
                    view=event["payload"]
                    break
            hw=view["hardware"]
            print("Initial sync (ms)",round((time.perf_counter()-started)*1000),
                  "process MB",hw.get("processMB"),"audio devices",len(hw["devices"]),
                  "registered voices",len(view["voices"]))
            await ws.send(json.dumps({"type":"ping","id":"health"}))
            while json.loads(await asyncio.wait_for(ws.recv(), 4))["type"]!="pong":
                pass
            print("Heartbeat OK")


if __name__=="__main__":
    asyncio.run(main())
