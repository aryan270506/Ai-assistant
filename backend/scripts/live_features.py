"""Opt-in public news and synthetic OCR smoke tests. Never use real camera input."""
import asyncio
import base64
import io
import re
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from app.config import Config
from app.core.engine import Engine
from app.main import validate_frame


async def main():
    with tempfile.TemporaryDirectory() as temp:
        cfg = Config(data_dir=Path(temp), microphone_enabled=False, mqtt_host="", serial_port="",
                     searxng_url="",max_tokens=512)
        e = Engine(cfg,sound=False)
        await e.start()
        await asyncio.sleep(0.02)
        try:
            e.submit("Search the internet for today's technology news. Summarise two items in under 50 words. Cite sources by number.")
            await e.current
            print("News sources",len(e.sources),"citations",sorted(set(re.findall(r"\[(\d+)\]",e.answer))),
                  "first response ms",e.first_ms,"provider status",e.providers.status())
            e.reset()
            image=Image.new("RGB",(600,180),"white")
            ImageDraw.Draw(image).text((40,55),"ORBIT 725",fill="black",font=ImageFont.load_default(size=58))
            f=io.BytesIO()
            image.save(f,"JPEG")
            frame=validate_frame(base64.b64encode(f.getvalue()).decode())
            e.submit("Read only the text in this synthetic test image.",image=frame)
            await e.current
            print("Synthetic OCR matched","ORBIT 725" in e.answer.upper(),"first response ms",e.first_ms,
                  "provider status",e.providers.status())
        finally:
            await e.close()


if __name__=="__main__":
    asyncio.run(main())
