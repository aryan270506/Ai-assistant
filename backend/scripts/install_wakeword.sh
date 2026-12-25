#!/bin/bash
# Install only the ONNX path. The upstream tflite-runtime Linux wheel is not needed.
set -eu
cd "$(dirname "$0")/.."
test -s "$1" || { echo "Supply an exported, trusted Hello UniVerse ONNX classifier."; exit 1; }
uv --cache-dir .cache pip install --no-deps openwakeword==0.6.0
uv --cache-dir .cache pip install 'scipy>=1.13,<2' 'requests>=2.32,<3'
for model in embedding_model melspectrogram; do
  curl -fsSL --retry 2 "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/$model.onnx" -o "models/$model.onnx"
done
.venv/bin/python - "$1" <<'PY'
from pathlib import Path
import sys
import numpy as np
from openwakeword.model import Model
model = Model(wakeword_models=[sys.argv[1]], inference_framework="onnx",
              melspec_model_path="models/melspectrogram.onnx",embedding_model_path="models/embedding_model.onnx")
for _ in range(16):
    model.predict(np.zeros(1280,np.int16))
print("Model loads. Set WAKE_WORD_MODEL_PATH in backend/.env to",Path(sys.argv[1]).resolve())
PY
