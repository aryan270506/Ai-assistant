"""Read-only local-network dashboard, isolated from the owner-control API."""
import asyncio
from contextlib import asynccontextmanager
import ipaddress
import json
import os
from pathlib import Path
import secrets
import socket
import ssl
import subprocess
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]
PORT = 8443
PAGE = (Path(__file__).parent / 'index.html').read_text()


class PairRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    code: str = Field(pattern=r'^\d{8}$')


def create_gateway(code: str, address: str, *, now=time.monotonic, health_url='http://127.0.0.1:8000/health', socket_path=None):
    ipaddress.ip_address(address)
    pending = {}
    last_seen = [0.0]

    async def local_request(reader, writer):
        try:
            raw = await asyncio.wait_for(reader.readline(), 2)
            request = json.loads(raw) if len(raw) <= 128 else {}
            if request != {'action': 'open_whatsapp'}:
                reply = {'ok': False, 'reason': 'unsupported'}
            elif not any(expiry > now() for expiry in sessions.values()) or now() - last_seen[0] > 20:
                reply = {'ok': False, 'reason': 'offline'}
            else:
                pending.clear()
                pending.update(action='open_whatsapp', expires=now() + 60)
                reply = {'ok': True}
            writer.write((json.dumps(reply) + '\n').encode())
            await writer.drain()
        except (ValueError, TimeoutError, ConnectionError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    @asynccontextmanager
    async def lifespan(app):
        server = None
        if socket_path is not None:
            # The enclosing directory is private to the macOS account.
            socket_path.unlink(missing_ok=True)
            server = await asyncio.start_unix_server(local_request, path=str(socket_path), limit=256)
            os.chmod(socket_path, 0o600)
        try:
            yield
        finally:
            if server:
                server.close()
                await server.wait_closed()
                socket_path.unlink(missing_ok=True)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    expires = now() + 600
    sessions = {}
    attempts = []
    app.state.sessions = sessions
    origin = f'https://{address}:{PORT}'

    @app.middleware('http')
    async def headers(request, call_next):
        if request.headers.get('host') != f'{address}:{PORT}':
            return JSONResponse({'error':'Invalid host'}, status_code=400)
        if request.method == 'POST' and request.headers.get('origin') != origin:
            return JSONResponse({'error':'Invalid origin'}, status_code=403)
        if request.headers.get('content-length') and int(request.headers['content-length']) > 1024:
            return JSONResponse({'error':'Request too large'}, status_code=413)
        response = await call_next(request)
        response.headers.update({'Cache-Control':'no-store', 'X-Content-Type-Options':'nosniff',
                                 'Referrer-Policy':'no-referrer', 'X-Frame-Options':'DENY',
                                 'Content-Security-Policy':"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'"})
        return response

    def authenticated(request):
        token = request.cookies.get('universe_mobile', '')
        expiry = sessions.get(token, 0)
        if expiry <= now():
            sessions.pop(token, None)
            return False
        return True

    @app.get('/', response_class=HTMLResponse)
    async def index():
        return PAGE

    @app.post('/pair')
    async def pair(data: PairRequest):
        nonlocal code
        attempts[:] = [t for t in attempts if now() - t < 60]
        if len(attempts) >= 5:
            return JSONResponse({'error':'Too many attempts. Wait a minute.'}, status_code=429)
        attempts.append(now())
        if not code or now() >= expires or not secrets.compare_digest(data.code, code):
            return JSONResponse({'error':'Invalid or expired pairing code.'}, status_code=401)
        code = ''
        token = secrets.token_urlsafe(32)
        sessions.clear()
        sessions[token] = now() + 8 * 3600
        response = JSONResponse({'ok': True})
        response.set_cookie('universe_mobile', token, secure=True, httponly=True, samesite='strict', max_age=8*3600)
        return response

    @app.get('/status')
    async def status(request: Request):
        if not authenticated(request):
            return JSONResponse({'error':'Pair this phone first.'}, status_code=401)
        last_seen[0] = now()
        if pending and pending['expires'] <= now():
            pending.clear()
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
                health = (await client.get(health_url)).raise_for_status().json()
            return {'connected': True, 'ready': bool(health.get('ready')), 'state': health.get('state'),
                    'microphone': bool(health.get('microphone')), 'pending': pending.get('action')}
        except (httpx.HTTPError, ValueError):
            return {'connected': False, 'ready': False, 'state': 'offline', 'microphone': False, 'pending': pending.get('action')}

    @app.post('/ack')
    async def acknowledge(request: Request):
        if not authenticated(request):
            return JSONResponse({'error':'Pair this phone first.'}, status_code=401)
        pending.clear()
        return {'ok': True}

    @app.post('/disconnect')
    async def disconnect(request: Request):
        token = request.cookies.get('universe_mobile', '')
        sessions.pop(token, None)
        pending.clear()
        last_seen[0] = 0
        response = JSONResponse({'ok': True})
        response.delete_cookie('universe_mobile', secure=True, httponly=True, samesite='strict')
        return response

    return app


def main():
    import uvicorn
    address = os.environ.get('UNIVERSE_MOBILE_ADDRESS', '')
    ip = ipaddress.ip_address(address)
    if not ip.is_private or ip.is_loopback or ip.is_link_local:
        raise SystemExit('Mobile dashboard requires a private Wi-Fi address.')
    listener = socket.socket(socket.AF_INET if ip.version == 4 else socket.AF_INET6, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind((address, PORT))
        listener.listen(128)
    except OSError as exc:
        listener.close()
        raise SystemExit(f'Unable to start mobile dashboard at {address}:{PORT}. The port may already be in use. Existing pairing files were not changed.') from exc
    folder = ROOT / 'data'
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    key, cert = folder/'mobile-key.pem', folder/'mobile-cert.pem'
    # Regenerate on every launch so the certificate always matches the current Wi-Fi address.
    subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-keyout',str(key),
                    '-out',str(cert),'-days','7','-subj','/CN=UniVerse local',
                    '-addext',f'subjectAltName=IP:{address}'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.chmod(key, 0o600)
    code = f'{secrets.randbelow(100_000_000):08d}'
    codefile = folder/'mobile-pairing-code.txt'
    codefile.write_text(code+'\n')
    os.chmod(codefile, 0o600)
    print(f'Mobile dashboard https://{address}:{PORT}/ — pairing code in backend/data/mobile-pairing-code.txt (10 minutes)', flush=True)
    try:
        config = uvicorn.Config(create_gateway(code, address, socket_path=folder/'mobile-gateway.sock'), host=address, port=PORT, ssl_keyfile=str(key), ssl_certfile=str(cert),
                                ssl_version=ssl.PROTOCOL_TLS_SERVER, access_log=False, limit_concurrency=16)
        uvicorn.Server(config).run(sockets=[listener])
    finally:
        listener.close()
        codefile.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
