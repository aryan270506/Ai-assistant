import asyncio
from app.config import Config
from app.tools.research import Research
from app.tools.commands import weather, convert

async def check():
    results = await asyncio.gather(Research(Config()).search("today's technology news"),
                                   weather("Pune"), convert(100,"usd","inr"),return_exceptions=True)
    for result in results:
        if isinstance(result, list):
            print([(p["title"],p["url"],len(p["body"])) for p in result])
        else:
            print(result if isinstance(result,str) else type(result).__name__)

asyncio.run(check())
