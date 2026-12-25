"""Read-only model discovery by default. Generation requires explicit selection."""
import argparse
import asyncio
import re

import httpx
from app.config import Config
from app.providers.manager import Providers
from app.core.identity import instructions
from app.tools.commands import calculate


async def check(name, generate=False):
    cfg = Config()
    provider = Providers(cfg)
    model = getattr(cfg, name+"_model")
    if not provider.key(name):
        print(name,"missing")
        return
    if not re.fullmatch(r"[\w./-]+",model):
        print(name,"invalid model name")
        return
    if name=="gemini":
        url = "https://generativelanguage.googleapis.com/v1beta/models/"+model
        headers = {"x-goog-api-key":provider.key(name)}
    else:
        url = "https://api.groq.com/openai/v1/models"
        headers = {"Authorization":"Bearer "+provider.key(name)}
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=12) as client:
            res=await client.get(url,headers=headers)
            if res.status_code!=200:
                print(name,"model discovery HTTP",res.status_code)
                return
            data=res.json()
            listed = (data.get("name")=="models/"+model if name=="gemini" else
                      any(m.get("id")==model for m in data["data"]))
            print(name,"model listed",listed)
        if not generate or not listed:
            return
        cfg.primary_ai_provider=cfg.fallback_ai_provider=name
        messages=[{"role":"system","content":instructions(cfg,"hi")},
                  {"role":"user","content":"In one short sentence in Hindi, explain artificial intelligence."}]
        for lang,prompt,pattern in [("hi",None,r"[\u0900-\u097f]"),("mr","Now explain it in one short sentence in Marathi.",r"[\u0900-\u097f]")]:
            if prompt:
                messages[0]["content"]=instructions(cfg,lang)
                messages.append({"role":"user","content":prompt})
            chunks=[c async for c in provider.stream(messages,calculator=calculate)]
            output="".join(chunks)
            print(name,lang,"text received",bool(output),"chunks",len(chunks),"Devanagari",bool(re.search(pattern,output)))
            messages.append({"role":"assistant","content":output})
    except Exception as exc:
        print(name,"check failed", type(exc).__name__,provider.status()[name])


async def run():
    parser=argparse.ArgumentParser()
    parser.add_argument("--generate", choices=["gemini","groq","both"])
    args=parser.parse_args()
    for name in ("gemini","groq"):
        await check(name,args.generate in (name,"both"))


if __name__=="__main__":
    asyncio.run(run())
