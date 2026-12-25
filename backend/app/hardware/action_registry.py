"""Validated local action registry. Remote device transport is not enabled."""
import asyncio
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.hardware.devices import resources
from app.config import ROOT


class DeviceStatusRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    action: Literal['get_device_status']
    device_id: Literal['controller']


class OpenWebsiteRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    action: Literal['open_website']
    device_id: Literal['controller']
    site: Literal['youtube', 'youtube_music', 'spotify']


SITES = {'youtube': 'https://www.youtube.com/', 'youtube_music': 'https://music.youtube.com/', 'spotify': 'https://open.spotify.com/'}


class OpenApplicationRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    action: Literal['open_application']
    device_id: Literal['controller']
    application: Literal['whatsapp']


APPLICATIONS = {'whatsapp': Path('/Applications/WhatsApp.app')}


async def request_phone_whatsapp(*, owner_verified: bool):
    if not owner_verified:
        raise PermissionError('Owner authentication required')
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(ROOT / 'data/mobile-gateway.sock')), 2)
        try:
            writer.write(b'{"action":"open_whatsapp"}\n')
            await writer.drain()
            import json
            result = json.loads(await asyncio.wait_for(reader.readline(), 2))
        finally:
            writer.close()
            await writer.wait_closed()
    except (OSError, TimeoutError, ValueError):
        return 'The mobile dashboard is unavailable. Start it and connect your phone first.'
    if result.get('ok') is True:
        return 'Tap Open WhatsApp on your phone to continue.'
    return 'Your phone is not currently connected to the mobile dashboard.'


async def open_application(request: OpenApplicationRequest, *, owner_verified: bool):
    if not owner_verified:
        raise PermissionError('Owner authentication required')
    if sys.platform != 'darwin':
        raise RuntimeError('Opening applications is currently supported on macOS only')
    path = APPLICATIONS[request.application]
    if not path.is_dir():
        return 'WhatsApp is not installed in the Applications folder on this Mac.'
    process = await asyncio.create_subprocess_exec('/usr/bin/open', '-a', str(path), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    try:
        code = await asyncio.wait_for(process.wait(), 10)
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()
        raise RuntimeError('Application launch timed out') from None
    if code != 0:
        raise RuntimeError('macOS could not open WhatsApp')
    return 'macOS accepted the request to open WhatsApp.'


async def open_website(request: OpenWebsiteRequest, *, owner_verified: bool):
    if not owner_verified:
        raise PermissionError('Owner authentication required')
    if sys.platform != 'darwin':
        raise RuntimeError('Opening sites is currently supported on macOS only')
    process = await asyncio.create_subprocess_exec('/usr/bin/open', SITES[request.site], stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    try:
        code = await asyncio.wait_for(process.wait(), 10)
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()
        raise RuntimeError('Browser launch timed out') from None
    if code != 0:
        raise RuntimeError('The operating system could not open the website')
    return f'Requested {request.site.replace("_", " ")} in the default browser.'


async def execute(request: DeviceStatusRequest, *, owner_verified: bool):
    if not owner_verified:
        raise PermissionError('Owner authentication required')
    if request.action == 'get_device_status':
        status = await asyncio.to_thread(resources)
        return {'device_id': 'controller', 'status': status}
    raise ValueError('Unsupported action')
