#!/usr/bin/env bash
# Resumable download of Qwen2.5-1.5B-Instruct into models/ (survives flaky connections).
set -u
cd "$(dirname "$0")/.."
REPO="${HF_MODEL_ID:-Qwen/Qwen2.5-1.5B-Instruct}"
DEST="models/$(basename "$REPO")"
mkdir -p "$DEST"
FILES="config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt LICENSE model.safetensors"
for f in $FILES; do
  for attempt in $(seq 1 200); do
    curl -fL -C - --retry 5 --retry-delay 5 --speed-time 60 --speed-limit 1000 \
         -o "$DEST/$f" "https://huggingface.co/$REPO/resolve/main/$f" && break
    echo "retrying $f (attempt $attempt)"; sleep 10
  done
done
ls -la "$DEST"
echo DOWNLOAD_DONE
