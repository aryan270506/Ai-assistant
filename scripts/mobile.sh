#!/bin/bash
set -eu
cd "$(dirname "$0")/../backend"
address="$(ipconfig getifaddr en0 2>/dev/null || true)"
if [ -z "$address" ]; then
  echo 'No Wi-Fi address found on en0. Connect the Mac to Wi-Fi first.' >&2
  exit 1
fi
export UNIVERSE_MOBILE_ADDRESS="$address"
exec .venv/bin/python -m app.mobile.gateway
