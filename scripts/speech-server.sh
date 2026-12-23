#!/bin/sh
# Serves the two speech models Stoop hears and speaks with, and nothing else.
# OMLX is the omlx command; MODELS holds the folders of the two models.
set -e
models="${MODELS:-$HOME/.omlx/models}"
only="$HOME/.omlx/speech"
mkdir -p "$only"
for m in Qwen3-ASR-1.7B-8bit Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit; do
  [ -d "$models/$m" ] || { echo "missing: $models/$m" >&2; exit 1; }
  ln -sfn "$models/$m" "$only/$m"
done
exec "${OMLX:-omlx}" serve --model-dir "$only" --host 127.0.0.1 --port "${PORT:-8000}"
