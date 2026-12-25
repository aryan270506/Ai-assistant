import ast
import operator
import math
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx

from app.hardware.devices import connected, resources, system_volume
from app.hardware.action_registry import DeviceStatusRequest, OpenWebsiteRequest, OpenApplicationRequest, execute as execute_device_action, open_website, open_application, request_phone_whatsapp

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}
NUMS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def calculate(expression):
    if not isinstance(expression, str) or len(expression) > 120:
        raise ValueError()
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (abs(b) > 12 or int(b) != b):
                raise ValueError()
            value = OPS[type(node.op)](a, b)
        else:
            raise ValueError()
        if not math.isfinite(value) or abs(value) > 1e15:
            raise ValueError()
        return value
    return f"{visit(ast.parse(expression.strip().replace('^','**'), mode='eval').body):.12g}"


def duration(q):
    match = re.search(r"\b(\d+|[a-z]+) (seconds?|minutes?|hours?|days?)\b", q)
    if not match:
        return None
    value = match[1]
    n = NUMS.index(value) if value in NUMS else int(value) if value.isdigit() else 0
    seconds = n * {"s":1, "m":60, "h":3600, "d":86400}[match[2][0]]
    if not 1 <= seconds <= 31536000:
        raise ValueError()
    return seconds


def alarm_time(q, now):
    q = re.sub(r"kal subah (\d+) baje.*", r"tomorrow at \1 am", q)
    match = re.search(r"(?:(tomorrow|today) )?(?:at |for )?(\d{1,2})(?::(\d\d))?\s*([ap]\.?m\.?)?\b", q)
    if not match:
        raise ValueError()
    hour = int(match[2])
    if match[4]:
        if hour not in range(1,13):
            raise ValueError()
        hour = hour % 12 + 12 * (match[4][0] == "p")
    result = now.replace(hour=hour, minute=int(match[3] or 0), second=0, microsecond=0)
    if "tomorrow" in q or result <= now:
        result += timedelta(days=1)
    return result


def protected(q):
    return bool(re.search(r"remember|forget|memor(y|ies)|\bmy name|who am i|call me |(?:note|to.do|task list)\b|"
                          r"history|delete|remind me|my reminders|my notes|my project|my preferences|volume", q))


def sensitive(text):
    return bool(re.search(r"password|passcode|secret|api.?key|pin number|credit card|otp|bank account|"
                          r"[\w.-]+@[\w.-]+|\b(?:\d[ -]?){9,}\b", text, re.I))


async def personal(engine, text, q):
    db = engine.db
    if re.search(r"delete|forget|clear (?:my |all )", q):
        kind = "history" if "history" in q else "memories" if "memor" in q else "all" if "all" in q else "last"
        engine.send("confirmation.required", action=kind)
        return "Please confirm the deletion on the touchscreen."
    if not engine.prefs.memory:
        return "Personal memory is turned off."
    match = re.match(r"remember (?:that )?(.+)", text, re.I)
    if match:
        content = match[1]
        if content.lower() == "this":
            content = engine.history[-1]["content"] if engine.history else ""
        if not content or sensitive(content):
            return "Please give me a non-sensitive fact to remember."
        await db.db.execute("INSERT OR IGNORE INTO memories(content) VALUES(?)", (content,))
        engine.send("memory.updated")
        return "I'll remember that, Sir."
    if q.startswith("call me "):
        title = text[8:].strip()
        if re.fullmatch(r"[\w -]{1,28}", title):
            await db.db.execute("INSERT OR REPLACE INTO preferences VALUES('title',?)", (title,))
            return f"Of course, {title}."
        return "Please use a short name."
    match = re.search(r"(?:create|take|make|add|save) (?:a )?(note|to.do|task)(?: called| to| saying)?[: ]+(.+)", text, re.I)
    if match:
        await db.db.execute("INSERT INTO notes(content,todo) VALUES (?,?)", (match[2], int(match[1].lower()!="note")))
        return "Saved."
    if "note" in q or "todo" in q or "to-do" in q or "task list" in q:
        rows = await db.rows("SELECT content FROM notes WHERE todo=? ORDER BY id DESC LIMIT 30", (int("note" not in q),))
        return "\n".join(r["content"] for r in rows) or "There are no items yet."
    if "history" in q:
        rows = await db.rows("SELECT content FROM messages ORDER BY id DESC LIMIT 10")
        return "\n".join(r["content"] for r in reversed(rows)) or "No saved conversations."
    if "my reminders" in q:
        return ", ".join(t["label"] for t in await db.tasks() if t["kind"]=="reminders") or "No reminders."
    rows = await db.rows("SELECT content FROM memories ORDER BY id DESC LIMIT 50")
    if "project" in q:
        for row in rows:
            match = re.search(r"my project(?: name)? is (?:called )?(.+)", row["content"], re.I)
            if match:
                return "Your project name is " + match[1].rstrip(".") + "."
    return "\n".join(row["content"] for row in rows) or "I have no saved memories."


UNITS = {"km":("length",1000), "m":("length",1), "cm":("length",.01), "mm":("length",.001),
         "miles":("length",1609.344), "feet":("length",.3048), "inches":("length",.0254),
         "kg":("mass",1), "g":("mass",.001), "lb":("mass",.45359237)}
MONEY = {"dollars":"USD","us dollars":"USD","rupees":"INR","indian rupees":"INR","euros":"EUR",
         "pounds":"GBP","usd":"USD","inr":"INR","eur":"EUR","gbp":"GBP","jpy":"JPY","aed":"AED"}


async def convert(value, src, dest):
    if src in MONEY and dest in MONEY:
        async with httpx.AsyncClient(timeout=7) as client:
            res = await client.get("https://api.frankfurter.dev/v2/rates", params={"base":MONEY[src],"quotes":MONEY[dest]})
            rows = res.raise_for_status().json()
            rate = next(r for r in rows if r["quote"] == MONEY[dest] and r["base"] == MONEY[src])
            return f"{value:g} {MONEY[src]} is {value*rate['rate']:,.2f} {MONEY[dest]} at Frankfurter's {rate['date']} reference rate."
    if src in ("c", "celsius") and dest in ("f","fahrenheit"):
        return f"{value*1.8+32:g} degrees Fahrenheit"
    if src in ("f", "fahrenheit") and dest in ("c","celsius"):
        return f"{(value-32)/1.8:g} degrees Celsius"
    if src not in UNITS or dest not in UNITS or UNITS[src][0]!=UNITS[dest][0]:
        return "I can't convert those units locally."
    return f"{value*UNITS[src][1]/UNITS[dest][1]:.6g} {dest}"


async def weather(city):
    if not city:
        return "Which city? Say weather in Pune, or set your city in Settings."
    async with httpx.AsyncClient(timeout=7) as client:
        place = await client.get("https://geocoding-api.open-meteo.com/v1/search", params={"name":city,"count":1})
        rows = place.raise_for_status().json().get("results")
        if not rows:
            return "I couldn't locate that city."
        row = rows[0]
        res = await client.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude":row["latitude"], "longitude":row["longitude"],
            "current":"temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation","timezone":"auto"})
        w = res.raise_for_status().json()["current"]
        return (f"{row['name']}, {row.get('country','')} · {w['temperature_2m']}°C, "
                f"{w['relative_humidity_2m']}% humidity, wind {w['wind_speed_10m']} km/h, "
                f"precipitation {w['precipitation']} mm. Open-Meteo, {w['time'].replace('T',' ')} local time.")


async def command(engine, text, verified):
    q = text.lower().strip(" .?!।")
    now = datetime.now(ZoneInfo(engine.cfg.default_timezone))
    if re.fullmatch(r'(?:please )?(?:open|launch|start) whatsapp on (?:my |the )?(?:phone|mobile|android)(?: please)?', q):
        if not verified:
            return 'Unlock owner access in Settings before sending a request to your phone.'
        return await request_phone_whatsapp(owner_verified=engine.verified)
    if re.fullmatch(r'(?:please )?(?:open|launch|start) whatsapp(?: on (?:this device|this computer|my macbook|my mac))?(?: please)?', q):
        if not verified:
            return 'Unlock owner access in Settings before opening WhatsApp.'
        return await open_application(OpenApplicationRequest(action='open_application', device_id='controller', application='whatsapp'), owner_verified=engine.verified)
    match = re.fullmatch(r'(?:please )?open (youtube|youtube music|spotify)(?: on (?:this device|this computer|my macbook))?(?: please)?', q)
    if match:
        if not verified:
            return 'Unlock owner access in Settings before opening a website.'
        return await open_website(OpenWebsiteRequest(action='open_website', device_id='controller', site=match[1].replace(' ', '_')), owner_verified=engine.verified)
    if re.search(r'\b(?:connected devices|devices are connected|battery (?:percentage |status )?of all (?:my )?devices)\b', q):
        if not verified:
            return 'Unlock owner access in Settings to view device status.'
        result = await execute_device_action(DeviceStatusRequest(action='get_device_status', device_id='controller'), owner_verified=verified)
        battery = result['status']['battery']
        value = f'{battery} percent' if battery is not None else 'unavailable'
        return f'The local controller is online. Its battery is {value}. Remote device pairing is not available yet.'
    if protected(q) and not verified:
        return "Unlock owner access in Settings, then repeat that request."
    if sensitive(text):
        return "I won't store or send that sensitive information."
    if re.search(r"^(?:what |what(?:'s| is) (?:the )?(?:current )?|tell me (?:the )?)?(?:time(?: now)?|time is it|date(?: today)?|today's date|day is it(?: today)?)$", q):
        return now.strftime("%A, %d %B %Y, %I:%M %p %Z")
    if re.search(r"\b(timer|alarm|remind me|wake me up)\b", q) and not re.search(r"cancel|delete|list|show", q):
        table = "reminders" if "remind me" in q else "timers" if "timer" in q else "alarms"
        secs = duration(q)
        if not secs and table == "timers":
            return "How long should the timer run?"
        due = now + timedelta(seconds=secs) if secs else alarm_time(q, now)
        label = re.split(r"\s+(?:at|in|tomorrow|today)\s+", re.sub("remind me (to )?", "", text, flags=re.I))[0]
        await engine.db.schedule(table, due.timestamp(), label if table == "reminders" else table[:-1].title())
        await engine.timers()
        return f"{table[:-1].title()} set for {due:%A at %I:%M:%S %p}."
    if "volume" in q:
        m = re.search(r"\b(\d{1,3})\b", q)
        if not m or int(m[1]) > 100:
            return "Choose a volume from zero to one hundred."
        if "system" in q:
            return "System volume updated." if await system_volume(int(m[1])) else "System volume unavailable."
        await engine.change({"volume":int(m[1])/100})
        return "Assistant volume updated."
    if protected(q):
        return await personal(engine, text, q)
    if re.search(r"\b(ram|cpu|battery|device information|system status)\b", q):
        info = resources()
        battery = f"Battery {info['battery']}%." if info["battery"] is not None else "No battery data."
        return f"{info['system']}. CPU {info['cpu']}%. RAM {info['ram']}% of {info['ramGB']} GB. {battery}"
    if re.search("internet (status|connection)|are you online", q):
        return "Internet reachable." if await connected() else "I couldn't reach the internet."
    if re.search("weather|हवामान|मौसम", q):
        match = re.search(r"\b(?:in|for) ([\w -]+?)(?: today| now)?$", q)
        return await weather(match[1] if match else engine.prefs.city if verified else "")
    match = re.fullmatch(r"(?:convert |how much is )?(-?\d+(?:\.\d+)?)\s*([a-z ]+?) (?:in|into|to) ([a-z ]+)", q)
    if match:
        return await convert(float(match[1]), match[2], match[3])
    expression = re.sub(r"^(what is|what's|calculate|compute|solve) ", "", q)
    for before, after in [("plus","+"),("minus","-"),("times","*"),("divided by","/"),("multiplied by","*"),("×","*"),("÷","/")]:
        expression = expression.replace(before, after)
    if re.fullmatch(r"[-+*/%().\d ^]+", expression) and re.search(r"\d", expression):
        return calculate(expression)
    return None
