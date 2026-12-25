#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then
    uv --cache-dir .cache venv --python python3.12 .venv
  else
    python3.12 -m venv .venv
  fi
fi
if command -v uv >/dev/null; then
  uv --cache-dir .cache pip install -r requirements.txt
else
  .venv/bin/python -m pip install -r requirements.txt
fi
[ -e .env ] || (umask 077; cp .env.example .env)
bash scripts/models.sh
