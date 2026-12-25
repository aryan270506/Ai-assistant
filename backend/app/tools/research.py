import asyncio
import ipaddress
import re
import socket
import time
from urllib.parse import quote
from xml.etree import ElementTree

import httpx
from bs4 import BeautifulSoup


def needs_research(text):
    return bool(re.search(r"\b(search|research|compare|comparison|latest|current|today|news|prices?|verify|"
                          r"live|score|best|recent|online|versus|vs|this week|look up|sources)\b", text, re.I))


async def resolve(link):
    url = httpx.URL(link)
    if (url.scheme not in {"http","https"} or not url.host or url.userinfo or url.port is not None
            or "\\" in link or "%" in url.host or len(link) > 1800):
        raise ValueError("Invalid source")
    addrs = await asyncio.get_running_loop().getaddrinfo(url.host, None, type=socket.SOCK_STREAM)
    ips = [ipaddress.ip_address(a[4][0]) for a in addrs]
    if not ips or any(not ip.is_global or ip.is_multicast or ip.is_reserved or
                      (ip.version == 6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo or
                                            ip in ipaddress.ip_network("64:ff9b::/96"))) for ip in ips):
        raise ValueError("Nonpublic address")
    return url, str(min(ips, key=lambda ip: ip.version))


def extract(raw):
    soup = BeautifulSoup(raw, "html.parser")
    date = soup.find("meta", property="article:published_time") or soup.find("time")
    published = (date.get("content") or date.get("datetime") or "")[:25] if date else ""
    for node in soup.select("script,style,nav,aside,footer,header,form,iframe,noscript"):
        node.decompose()
    article = soup.find("article") or soup.find("main") or soup
    return " ".join(article.stripped_strings)[:3500], published


async def read_page(client, result):
    try:
        async with asyncio.timeout(6):
            url, address = await resolve(result["url"])
            # Pin the validated address, retaining hostname verification. Never follow a redirect.
            async with client.stream("GET", url.copy_with(host=address),
                                     headers={"host":url.raw_host.decode(), "accept-encoding":"identity"},
                                     extensions={"sni_hostname":url.host}, follow_redirects=False) as res:
                if res.status_code == 200 and res.headers.get("content-type","").startswith("text/html") and res.headers.get("content-encoding","identity") == "identity":
                    raw = bytearray()
                    async for chunk in res.aiter_raw(16384):
                        if len(raw)+len(chunk) > 900000:
                            break
                        raw.extend(chunk)
                    body, date = await asyncio.to_thread(extract, raw.decode("utf8","replace"))
                    if body:
                        result.update(body=body, date=date or result["date"])
            return result
    except (OSError, TimeoutError, httpx.HTTPError, ValueError, httpx.InvalidURL):
        return None


class Research:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cache = {}

    async def search(self, query, detailed=False):
        query = re.sub(r"^(?:please )?(?:research |look up |search (?:the internet |online )?(?:for )?)",
                       "", query, flags=re.I).strip(" ?.")[:260]
        if not query:
            return []
        key = (query.lower(), detailed)
        if key in self.cache and time.monotonic()-self.cache[key][0] < 180:
            return self.cache[key][1]
        async with httpx.AsyncClient(timeout=7, trust_env=False,
                                     headers={"User-Agent":"UniVersePersonalAssistant/1.0 (local research)"}) as client:
            rows = await self.sources(client, query)
            unique = list({r["url"]:r for r in rows if r["url"].startswith(("https://","http://"))}.values())
            terms = set(re.findall(r"\w{4,}", query.lower()))
            def score(row):
                return (len(terms.intersection(re.findall(r"\w+",row["title"].lower()))),
                        bool(row["date"]), bool(re.search(r"\.(edu|gov|ac\.in)/",row["url"])))
            unique.sort(key=score, reverse=True)
            pages = await asyncio.gather(*(read_page(client, r) for r in unique[:6 if detailed else 3]))
            pages = [p for p in pages if p and (p["body"] or p["title"])]
            # A managed DNS resolver may prevent direct article downloads. Only
            # cite known publisher metadata in that case. Never bypass IP checks.
            if not pages and not self.cfg.searxng_url:
                pages = [dict(r, excerptOnly=True) for r in unique if
                         re.match(r"^https://(?:www\.bbc\.(?:co\.uk|com)/news/|en\.wikipedia\.org/wiki/)",r["url"])][:4]
            if pages:
                if len(self.cache) >= 24:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[key] = (time.monotonic(), pages)
            return pages

    async def sources(self, client, query):
        if self.cfg.searxng_url:
            res = await client.get(self.cfg.searxng_url.rstrip("/")+"/search", params={"q":query,"format":"json"})
            return [dict(title=r["title"][:200],url=r["url"],body=r.get("content","")[:1200],
                         date=r.get("publishedDate") or "") for r in res.raise_for_status().json()["results"][:15]]
        if re.search(r"\bnews\b", query, re.I):
            section = "technology/" if re.search(r"\b(tech|technology|ai)\b",query,re.I) else "world/"
            res = await client.get("https://feeds.bbci.co.uk/news/"+section+"rss.xml")
            xml = res.raise_for_status().content
            if len(xml)>800000 or b"<!DOCTYPE" in xml:
                return []
            return [dict(title=item.findtext("title",""), url=item.findtext("link",""),
                         body=item.findtext("description",""), date=item.findtext("pubDate",""))
                    for item in ElementTree.fromstring(xml).findall(".//item")[:15]]
        res = await client.get("https://en.wikipedia.org/w/api.php",
                               params=dict(action="query",list="search",srsearch=query,format="json",srlimit=8))
        return [dict(title=r["title"],url="https://en.wikipedia.org/wiki/"+quote(r["title"].replace(" ","_")),
                     body=re.sub("<[^>]+>","",r["snippet"]),date="")
                for r in res.raise_for_status().json()["query"]["search"]]
