#!/usr/bin/env bash
# 启动 vLLM（ShizhenGPT-7B-VL）。用法：bash start_vllm.sh /opt/models/ShizhenGPT-7B-VL
set -euo pipefail
MODEL_PATH="${1:-${MODEL_PATH:-/opt/models/ShizhenGPT-7B-VL}}"
SERVED_NAME="${SERVED_MODEL_NAME:-shizhengpt-vl}"
PORT="${VLLM_PORT:-8000}"
MAX_LEN="${MAX_MODEL_LEN:-8192}"
GPU_UTIL="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_IMAGES="${MAX_IMAGES:-2}"
MAX_PIXELS="${MAX_PIXELS:-151200}"

if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  echo "❌ $MODEL_PATH 下没有 config.json，先跑 deploy/download_weights.sh" >&2; exit 1
fi

# 关键：Qwen2.5-VL 默认按 1280*28*28 像素切图，单图可上千 token；必须压到 360*420
exec vllm serve "$MODEL_PATH" \
  --served-model-name "$SERVED_NAME" \
  --host "${VLLM_HOST:-127.0.0.1}" \
  --port "$PORT" \
  --dtype bfloat16 \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --limit-mm-per-prompt "{\"image\": $MAX_IMAGES, \"video\": 0}" \
  --mm-processor-kwargs "{\"max_pixels\": $MAX_PIXELS}" \
  --enable-prefix-caching \
  --disable-log-requests
