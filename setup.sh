#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
for tool in python3 ffmpeg whisper-cli ollama say curl shasum; do
  command -v "$tool" >/dev/null || { echo "Missing $tool. See README.md."; exit 1; }
done
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
digest=394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2
if [[ ! -f whisper.bin ]]; then
  curl -fL --retry 3 https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin -o whisper.bin.part
  echo "$digest  whisper.bin.part" | shasum -a 256 -c -
  mv whisper.bin.part whisper.bin
fi
echo "$digest  whisper.bin" | shasum -a 256 -c -
echo "Install gemma3:4b with Ollama as described in README.md, then run .venv/bin/python server.py --exam"
