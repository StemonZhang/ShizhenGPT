#!/usr/bin/env bash
# 下载 ShizhenGPT-7B-VL 权重（约 16.6GB）。国内默认走 hf-mirror；可切 ModelScope。
set -euo pipefail
DEST="${1:-/opt/models/ShizhenGPT-7B-VL}"
MODE="${2:-hf}"   # hf | modelscope
mkdir -p "$DEST"

if [[ "$MODE" == "modelscope" ]]; then
  pip install -U modelscope
  python - <<PY
from modelscope import snapshot_download
snapshot_download("FreedomIntelligence/ShizhenGPT-7B-VL", local_dir="$DEST")
PY
else
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  # 多线程下载 + 断点续传
  pip install -U "huggingface_hub[cli,hf_transfer]"
  export HF_HUB_ENABLE_HF_TRANSFER=1
  hf download FreedomIntelligence/ShizhenGPT-7B-VL --local-dir "$DEST"
fi

echo "---- 校验 ----"
ls -1 "$DEST" | head -20
du -sh "$DEST"
python - <<PY
import json, os
cfg = json.load(open("$DEST/config.json"))
print("arch:", cfg["architectures"], "| dtype:", cfg.get("torch_dtype"))
PY
