#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p models/whisper-base
fetch() {
  if [ ! -s "models/$2" ]; then
    curl -fLsS --retry 3 --max-time 600 -o "models/$2.part" "$1"
    mv "models/$2.part" "models/$2"
  fi
}
for name in config.json tokenizer.json vocabulary.txt model.bin; do
  fetch "https://huggingface.co/Systran/faster-whisper-base/resolve/main/$name" "whisper-base/$name"
done
for name in voices-v1.0.bin kokoro-v1.0.int8.onnx; do
  fetch "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$name" "$name"
done
