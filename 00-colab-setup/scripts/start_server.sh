#!/usr/bin/env bash
set -euo pipefail

pkill -f "llama-server" 2>/dev/null || true
sleep 1

MODEL="${MODEL:-/content/models/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf}"
MMPROJ="${MMPROJ:-/content/models/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf}"
PORT="${PORT:-18080}"
CTX="${CTX:-204800}"
EXTRA_ARGS="${1:-}"

MMPROJ_FLAG=()
if [ -f "$MMPROJ" ]; then
  MMPROJ_FLAG=(--mmproj "$MMPROJ")
fi

nohup llama-server \
  -m "$MODEL" \
  "${MMPROJ_FLAG[@]}" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --jinja \
  --fit on \
  -np 1 \
  -c "$CTX" \
  --flash-attn on \
  -ctk q8_0 -ctv q8_0 \
  ${EXTRA_ARGS} \
  > /content/llama_server.log 2>&1 < /dev/null &

echo "llama-server started (PID $!) on http://127.0.0.1:${PORT}"
