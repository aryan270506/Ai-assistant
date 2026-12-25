import httpx
import pytest
from fastapi.testclient import TestClient
from app.mobile.gateway import create_gateway

ADDRESS='192.168.1.8'
BASE=f'https://{ADDRESS}:8443'
ORIGIN={'origin':BASE}


def test_pairing_status_disconnect_and_expiry(monkeypatch):
    clock=[0.0]
    app=create_gateway('12345678',ADDRESS,now=lambda:clock[0])
    class Response:
        def raise_for_status(self): return self
        def json(self): return {'ready':True,'state':'sleeping','microphone':True,'configured':{'secret':'must not leak'}}
    class Client:
        def __init__(self,**kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        async def get(self,url): return Response()
    monkeypatch.setattr(httpx,'AsyncClient',Client)
    with TestClient(app,base_url=BASE) as client:
        assert client.get('/status').status_code==401
        assert client.post('/pair',json={'code':'12345678'}).status_code==403
        assert client.post('/pair',headers=ORIGIN,json={'code':'00000000'}).status_code==401
        result=client.post('/pair',headers=ORIGIN,json={'code':'12345678'})
        assert result.status_code==200
        assert 'HttpOnly' in result.headers['set-cookie'] and 'Secure' in result.headers['set-cookie']
        assert client.post('/pair',headers=ORIGIN,json={'code':'12345678'}).status_code==401
        assert client.get('/status').json()=={'connected':True,'ready':True,'state':'sleeping','microphone':True,'pending':None}
        assert client.post('/disconnect',headers={'origin':'https://evil.example'}).status_code==403
        assert client.post('/disconnect',headers=ORIGIN).status_code==200
        assert client.get('/status').status_code==401
    clock[0]=601
    app=create_gateway('12345678',ADDRESS,now=lambda:clock[0])
    clock[0]=1202
    with TestClient(app,base_url=BASE) as client:
        assert client.post('/pair',headers=ORIGIN,json={'code':'12345678'}).status_code==401


def test_rate_limit_and_host():
    app=create_gateway('12345678',ADDRESS)
    with TestClient(app,base_url=BASE) as client:
        assert client.get('/',headers={'host':'evil.example'}).status_code==400
        for _ in range(5):
            assert client.post('/pair',headers=ORIGIN,json={'code':'00000000'}).status_code==401
        assert client.post('/pair',headers=ORIGIN,json={'code':'12345678'}).status_code==429


def test_phone_handoff_requires_live_pair_and_tap(tmp_path, monkeypatch):
    import asyncio, json
    import tempfile
    temporary = tempfile.TemporaryDirectory(prefix='uv-', dir='/private/tmp')
    from pathlib import Path
    address=Path(temporary.name)/'gateway.sock'
    app=create_gateway('12345678',ADDRESS,socket_path=address)
    class Response:
        def raise_for_status(self): return self
        def json(self): return {'ready':True,'state':'idle','microphone':False}
    class Client:
        def __init__(self,**kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        async def get(self,url): return Response()
    monkeypatch.setattr(httpx,'AsyncClient',Client)
    async def request(action):
        reader,writer=await asyncio.open_unix_connection(str(address))
        writer.write((json.dumps({'action':action})+'\n').encode())
        await writer.drain()
        result=json.loads(await reader.readline())
        writer.close()
        await writer.wait_closed()
        return result
    with TestClient(app,base_url=BASE) as client:
        assert asyncio.run(request('open_whatsapp'))['reason']=='offline'
        assert client.post('/pair',headers=ORIGIN,json={'code':'12345678'}).status_code==200
        assert client.get('/status').status_code==200
        assert asyncio.run(request('delete_all'))['reason']=='unsupported'
        assert asyncio.run(request('open_whatsapp'))['ok']
        assert client.get('/status').json()['pending']=='open_whatsapp'
        assert client.post('/ack',headers={'origin':'https://evil.example'}).status_code==403
        assert client.post('/ack',headers=ORIGIN).status_code==200
        assert client.get('/status').json()['pending'] is None
        assert client.post('/disconnect',headers=ORIGIN).status_code==200
        assert asyncio.run(request('open_whatsapp'))['reason']=='offline'
    assert not address.exists()
    temporary.cleanup()
