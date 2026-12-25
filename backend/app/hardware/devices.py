import asyncio
import json
import platform
import time

import psutil
import serial
from serial.tools import list_ports


def devices():
    import sounddevice as sd
    try:
        audio = [dict(id=i, name=d["name"], input=bool(d["max_input_channels"]),
                      output=bool(d["max_output_channels"])) for i, d in enumerate(sd.query_devices())]
    except Exception:
        audio = []
    try:
        ports = [p.device for p in list_ports.comports()]
    except Exception:
        ports = []
    return audio, ports


def resources():
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    memory = psutil.virtual_memory()
    return dict(system=f"{platform.system()} {platform.machine()}", cpu=psutil.cpu_percent(),
                ram=memory.percent, ramGB=round(memory.total/2**30, 1),
                processMB=round(psutil.Process().memory_info().rss/2**20),
                battery=round(battery.percent) if battery else None,
                charging=battery.power_plugged if battery else False,
                network=any(d.isup and not n.startswith(("lo","utun")) for n,d in psutil.net_if_stats().items()))


async def connected():
    try:
        _, writer = await asyncio.wait_for(asyncio.open_connection("www.google.com", 443), 2)
        writer.close()
        await writer.wait_closed()
        return True
    except (OSError, TimeoutError):
        return False


async def system_volume(percent):
    if platform.system() != "Darwin" or not isinstance(percent, int) or not 0 <= percent <= 100:
        return False
    proc = await asyncio.create_subprocess_exec("/usr/bin/osascript", "-e", f"set volume output volume {percent}",
                                                stderr=asyncio.subprocess.DEVNULL)
    return await proc.wait() == 0


class SensorBridge:
    """Opt-in read-only telemetry for ESP32 gateways. No actuator commands."""
    sensors = {"BME280", "BH1750", "LD2410", "NEO-M8N", "INA226", "BMS", "ESP32-S3", "Bluetooth", "Wi-Fi"}

    def __init__(self):
        self.latest = {}
        self.client = None

    def accept(self, packet):
        if len(packet) > 2048:
            return
        obj = json.loads(packet)
        if not isinstance(obj, dict) or obj.get("sensor") not in self.sensors:
            return
        values = {k: v for k, v in obj.items() if isinstance(v, (float, int)) and abs(v) < 1e10}
        if obj["sensor"] != "BMS":
            values.pop("battery", None)
        self.latest[obj["sensor"]] = dict(values=values, timestamp=time.time())

    async def read_serial(self, path):
        with serial.Serial(path, 115200, timeout=1) as stream:
            while True:
                packet = await asyncio.to_thread(stream.read_until, b"\n", 2048)
                try:
                    if packet:
                        self.accept(packet)
                except (ValueError, TypeError):
                    continue

    def mqtt(self, host):
        import paho.mqtt.client as mqtt
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.on_connect = lambda c, *_: c.subscribe("universe/telemetry")

        def received(_, __, msg):
            try:
                self.accept(msg.payload)
            except (ValueError, TypeError):
                pass
        client.on_message = received
        client.connect_async(host)
        client.loop_start()
        self.client = client

    def close(self):
        if self.client:
            self.client.disconnect()
            self.client.loop_stop()
