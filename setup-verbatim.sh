#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv verbatim/env
verbatim/env/bin/python -m pip install --only-binary=:all: torch==2.11.0 torchaudio==2.11.0 transformers==5.27.1 scipy soundfile
mkdir -p verbatim/model/alignment_tokenizer
repo=https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/bb5db01cc62986c11ea68c7e141ca95a262cc35b
for f in config.json processor_config.json tokenizer.json tokenizer_config.json generation_config.json special_tokens_map.json chat_template.jinja alignment_tokenizer/tokenizer.json alignment_tokenizer/tokenizer_config.json model.safetensors; do
  curl -fsSL --retry 2 "$repo/$f" -o "verbatim/model/$f.part"
  mv "verbatim/model/$f.part" "verbatim/model/$f"
done
