#!/usr/bin/env bash
set -euo pipefail

LLAMA_BIN="<your path to llama.cpp>"
MODEL_PATH="<your path to Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

exec "$LLAMA_BIN" \
  -m "$MODEL_PATH" \
  --alias "Qwen4-35B-A3B-UD-IQ4_XS" \
  --host 0.0.0.0 \
  --port 8081 \
  --gpu-layers 999 \
  --split-mode layer \
  --tensor-split 50,50 \
  --load-mode mmap \
  --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  --fit off \
  --ctx-size 131072 \
  -fa on \
  --cache-type-k q4_0 \
  --cache-type-v q4_0 \
  --batch-size 1024 \
  --ubatch-size 512 \
  --threads 12 \
  --parallel 1 \
  --cache-prompt \
  --metrics \
  --spec-type draft-mtp \
  --spec-draft-n-max 2 \
  --reasoning-format deepseek \
  --reasoning-budget -1 \
  --temp 1.0 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0 \
  --presence-penalty 0 \
  --repeat-penalty 1.0