import pytest
from pydantic import ValidationError

from app.hardware.action_registry import DeviceStatusRequest, execute


async def test_local_status_requires_owner():
    request = DeviceStatusRequest(action='get_device_status', device_id='controller')
    with pytest.raises(PermissionError):
        await execute(request, owner_verified=False)
    result = await execute(request, owner_verified=True)
    assert result['device_id'] == 'controller'
    assert 'system' in result['status']


def test_unknown_actions_and_devices_rejected():
    with pytest.raises(ValidationError):
        DeviceStatusRequest(action='restart_device', device_id='controller')
    with pytest.raises(ValidationError):
        DeviceStatusRequest(action='get_device_status', device_id='../remote')


async def test_provider_tool_uses_authenticated_registry(tmp_path):
    import json
    import httpx
    from app.config import Config
    from app.providers.manager import Providers

    def handler(request):
        body = json.loads(request.content)
        assert body['tools'][0]['function']['name'] == 'get_device_status'
        event = {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'get_device_status', 'arguments': '{"device_id":"controller"}'}}]}}]}
        return httpx.Response(200, text='data: ' + json.dumps(event) + '\n\ndata: [DONE]\n\n')

    provider = Providers(Config(_env_file=None, data_dir=tmp_path, gemini_api_key='test', groq_api_key=''), httpx.MockTransport(handler))
    async def status(device_id):
        result = await execute(DeviceStatusRequest(action='get_device_status', device_id=device_id), owner_verified=True)
        return result['device_id']
    try:
        output = ''.join([part async for part in provider.stream([{'role':'user','content':'status'}], device_status=status)])
        assert output == 'controller'
    finally:
        await provider.close()


async def test_website_authorization_and_launch(monkeypatch):
    from app.hardware import action_registry as registry
    calls=[]
    class Process:
        async def wait(self): return 0
    async def launch(*args, **kwargs):
        calls.append(args)
        return Process()
    monkeypatch.setattr(registry.sys, 'platform', 'darwin')
    monkeypatch.setattr(registry.asyncio, 'create_subprocess_exec', launch)
    request=registry.OpenWebsiteRequest(action='open_website',device_id='controller',site='youtube')
    with pytest.raises(PermissionError):
        await registry.open_website(request, owner_verified=False)
    assert calls == []
    result=await registry.open_website(request, owner_verified=True)
    assert calls == [('/usr/bin/open', 'https://www.youtube.com/')]
    assert 'default browser' in result
    with pytest.raises(ValidationError):
        registry.OpenWebsiteRequest(action='open_website',device_id='controller',site='file:///etc/passwd')


async def test_open_whatsapp_checks_permission_and_result(monkeypatch, tmp_path):
    from app.hardware import action_registry as registry
    app=tmp_path/'WhatsApp.app'
    app.mkdir()
    monkeypatch.setattr(registry.sys,'platform','darwin')
    monkeypatch.setitem(registry.APPLICATIONS,'whatsapp',app)
    calls=[]
    class Process:
        async def wait(self): return 0
    async def launch(*args, **kwargs):
        calls.append(args)
        return Process()
    monkeypatch.setattr(registry.asyncio,'create_subprocess_exec',launch)
    request=registry.OpenApplicationRequest(action='open_application',device_id='controller',application='whatsapp')
    with pytest.raises(PermissionError):
        await registry.open_application(request,owner_verified=False)
    assert not calls
    assert 'accepted' in await registry.open_application(request,owner_verified=True)
    assert calls == [('/usr/bin/open','-a',str(app))]
    with pytest.raises(ValidationError):
        registry.OpenApplicationRequest(action='open_application',device_id='controller',application='anything')


async def test_open_whatsapp_command(monkeypatch):
    from app.tools import commands
    from types import SimpleNamespace
    engine = SimpleNamespace(cfg=SimpleNamespace(default_timezone='Asia/Kolkata'), verified=True)
    calls=[]
    async def launch(request, *, owner_verified):
        calls.append((request.application,owner_verified))
        return 'macOS accepted the request to open WhatsApp.'
    monkeypatch.setattr(commands,'open_application',launch)
    assert 'Unlock' in await commands.command(engine,'Open WhatsApp.',False)
    assert 'accepted' in await commands.command(engine,'Open WhatsApp.',True)
    assert calls == [('whatsapp',True)]


async def test_phone_handoff_requires_owner(monkeypatch):
    from app.hardware.action_registry import request_phone_whatsapp
    with pytest.raises(PermissionError):
        await request_phone_whatsapp(owner_verified=False)


async def test_phone_command_does_not_target_mac(monkeypatch):
    from app.tools import commands
    from types import SimpleNamespace
    engine=SimpleNamespace(cfg=SimpleNamespace(default_timezone='Asia/Kolkata'),verified=True)
    calls=[]
    async def send(*,owner_verified):
        calls.append(owner_verified)
        return 'Tap Open WhatsApp on your phone to continue.'
    monkeypatch.setattr(commands,'request_phone_whatsapp',send)
    assert 'Unlock' in await commands.command(engine,'Open WhatsApp on my mobile.',False)
    assert not calls
    assert 'Tap Open WhatsApp' in await commands.command(engine,'Open WhatsApp on my mobile.',True)
    assert calls==[True]
