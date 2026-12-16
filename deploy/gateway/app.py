# -*- coding: utf-8 -*-
"""ShizhenGPT-7B-VL 网关：OpenAI 兼容 + 中医任务接口。

职责（这些都不该塞进推理引擎里）：
  · API Key 鉴权、按 key 限流（RPS + 日配额）
  · 图片规范化：EXIF 方向、格式、尺寸（上限 360*420 等价像素）、张数
  · 中医任务模板与免责声明注入
  · JSON 模式校验与一次修复重试
  · 审计日志（只记元数据，不落图）
  · Prometheus 指标 / 健康探针
"""
import asyncio
import base64
import hashlib
import io
import json
import os
import time
import uuid
from collections import defaultdict
from typing import Any

import httpx
from PIL import Image, ImageOps
from fastapi import FastAPI, Header, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

try:  # metrics 可选：没装 prometheus_client 也不影响主流程
    from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
    REQ = Counter("shizhengpt_requests_total", "requests", ["task", "status"])
    LAT = Histogram("shizhengpt_latency_seconds", "latency", ["task"],
                    buckets=(0.5, 1, 2, 5, 10, 20, 40, 90))
    TOK = Counter("shizhengpt_tokens_total", "tokens", ["kind"])
    METRICS = True
except Exception:  # pragma: no cover
    METRICS = False

from prompts import TASKS, DISCLAIMER, build_messages, strip_fences

# ---------------------------------------------------------------- 配置
VLLM_BASE = os.getenv("VLLM_BASE", "http://127.0.0.1:8000/v1").rstrip("/")
MODEL_NAME = os.getenv("SERVED_MODEL_NAME", "shizhengpt-vl")
_raw_keys = os.getenv("SHIZHENGPT_API_KEYS", "").strip()
if not _raw_keys:
    if os.getenv("SHIZHENGPT_ALLOW_INSECURE_DEFAULT", "").lower() == "true":
        print("[gateway] WARNING: SHIZHENGPT_API_KEYS 未设置，回落到演示 key sk-demo-123（仅限本机调试）", flush=True)
        _raw_keys = "sk-demo-123"
    else:
        raise SystemExit(
            "[gateway] 拒绝启动：环境变量 SHIZHENGPT_API_KEYS 未设置。\n"
            "  生产：在 /etc/shizhengpt/gateway.env 填 1..N 个自造 key（逗号分隔）后重启；\n"
            "  本机调试临时放行：SHIZHENGPT_ALLOW_INSECURE_DEFAULT=true"
        )
API_KEYS = {k.strip() for k in _raw_keys.split(",") if k.strip()}
UPSTREAM_TIMEOUT = float(os.getenv("UPSTREAM_TIMEOUT", "90"))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(8 * 1024 * 1024)))
MAX_PIXELS = int(os.getenv("MAX_PIXELS", "151200"))
MAX_IMAGES = int(os.getenv("MAX_IMAGES", "2"))
RPS = float(os.getenv("RATE_LIMIT_RPS", "2"))
DAILY = int(os.getenv("RATE_LIMIT_DAILY", "1000"))
AUDIT_LOG = os.getenv("AUDIT_LOG", "")
REQUIRE_DISCLAIMER = os.getenv("REQUIRE_DISCLAIMER", "true").lower() == "true"

Image.MAX_IMAGE_PIXELS = 50_000_000          # 防解压炸弹
app = FastAPI(title="ShizhenGPT VL Gateway", version="1.0")
client = httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT)

_rps_state: dict[str, list[float]] = defaultdict(list)
_daily_state: dict[str, tuple[str, int]] = {}    # key_hash -> (yyyymmdd, count)


def key_hash(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def auth(x_api_key: str | None, authorization: str | None) -> str:
    raw = (x_api_key or (authorization or "").removeprefix("Bearer ").strip())
    if not raw or raw not in API_KEYS:
        raise HTTPException(401, "invalid api key (use X-API-Key or Authorization: Bearer)")
    return key_hash(raw)


def rate_limit(kid: str) -> None:
    now = time.time()
    win = _rps_state[kid]
    while win and now - win[0] > 1.0:
        win.pop(0)
    if len(win) >= RPS:
        raise HTTPException(429, "rate limit exceeded (requests per second)")
    win.append(now)
    day = time.strftime("%Y%m%d")
    d, n = _daily_state.get(kid, (day, 0))
    if d != day:
        n = 0
    if n >= DAILY:
        raise HTTPException(429, "daily quota exceeded")
    _daily_state[kid] = (day, n + 1)


def audit(entry: dict) -> None:
    if not AUDIT_LOG:
        return
    try:
        os.makedirs(os.path.dirname(AUDIT_LOG), exist_ok=True)
        with open(AUDIT_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def normalize_image(raw: bytes) -> tuple[bytes, dict]:
    """EXIF 方向 + 转 RGB + 缩放到 max_pixels 以内 + 重编码 JPEG。"""
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, f"image too large (> {MAX_IMAGE_BYTES // 1024} KB)")
    try:
        im = Image.open(io.BytesIO(raw))
        im = ImageOps.exif_transpose(im)
        w, h = im.size
        scale = min(1.0, (MAX_PIXELS / (w * h)) ** 0.5) if w * h > MAX_PIXELS else 1.0
        if scale < 1.0:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        if im.mode != "RGB":
            im = im.convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88, optimize=True)
        out = buf.getvalue()
        if len(out) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "image too large after re-encode")
        return out, {"w": im.size[0], "h": im.size[1], "scale": round(scale, 3),
                     "bytes": len(out)}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"invalid image: {e}")


def to_data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


async def call_upstream(messages: list[dict], *, temperature: float = 0.2,
                        max_tokens: int = 1200, json_mode: bool = False) -> dict:
    body: dict[str, Any] = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.8,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    t0 = time.time()
    try:
        r = await client.post(f"{VLLM_BASE}/chat/completions", json=body)
    except httpx.TimeoutException:
        raise HTTPException(504, f"upstream timeout after {UPSTREAM_TIMEOUT}s")
    except httpx.HTTPError as e:
        raise HTTPException(502, f"upstream error: {e}")
    if r.status_code >= 500:
        raise HTTPException(502, f"upstream {r.status_code}: {r.text[:300]}")
    if r.status_code >= 400:
        raise HTTPException(400, f"bad request to model: {r.text[:300]}")
    data = r.json()
    data["_latency_ms"] = int((time.time() - t0) * 1000)
    return data


def ensure_disclaimer(text: str) -> str:
    if not REQUIRE_DISCLAIMER or DISCLAIMER[:12] in text:
        return text
    return text.rstrip() + "\n\n" + DISCLAIMER


def parse_json_loose(text: str) -> dict | None:
    t = strip_fences(text)
    try:
        return json.loads(t)
    except Exception:
        pass
    a, b = t.find("{"), t.rfind("}")
    if 0 <= a < b:
        try:
            return json.loads(t[a:b + 1])
        except Exception:
            return None
    return None


# ---------------------------------------------------------------- 探针 / 指标
@app.get("/healthz")
async def healthz():
    return {"ok": True, "ts": int(time.time())}


@app.get("/readyz")
async def readyz():
    try:
        r = await client.get(f"{VLLM_BASE}/models", timeout=10)
        ok = r.status_code == 200
        ids = [m.get("id") for m in r.json().get("data", [])] if ok else []
        return {"ok": ok, "models": ids, "expected": MODEL_NAME}
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=503)


@app.get("/metrics")
async def metrics():
    if not METRICS:
        return PlainTextResponse("# prometheus_client not installed\n")
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ---------------------------------------------------------------- 业务接口
@app.post("/v1/shizheng/vision")
async def vision(
    image: UploadFile = File(...),
    question: str = Form(""),
    task: str = Form("tongue"),
    json_mode: bool = Form(False),
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
):
    kid = auth(x_api_key, authorization)
    rate_limit(kid)
    if task not in TASKS:
        raise HTTPException(400, f"unknown task, choose from {list(TASKS)}")
    if not TASKS[task]["with_image"]:
        raise HTTPException(400, f"task '{task}' does not take an image; use /v1/chat/completions")

    raw = await image.read()
    jpeg, meta = normalize_image(raw)
    sys_and_user = build_messages(task, question or "请分析这张图片", json_mode)

    # Qwen2.5-VL 要求图文交错：同一条 user 消息里 image_url + text
    msgs = [
        sys_and_user[0],
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": to_data_url(jpeg)}},
            {"type": "text", "text": sys_and_user[1]["content"]},
        ]},
    ]

    req_id = uuid.uuid4().hex[:12]
    data = await call_upstream(msgs, json_mode=json_mode)
    answer = data["choices"][0]["message"]["content"]
    structured = parse_json_loose(answer) if json_mode else None

    if json_mode and structured is None:   # 一次修复重试：把模型输出回灌让它修 JSON
        fix = msgs + [{"role": "assistant", "content": answer},
                      {"role": "user", "content": "上面的输出不是合法 JSON。请只输出合法 JSON，不要解释。"}]
        data = await call_upstream(fix, json_mode=True)
        answer = data["choices"][0]["message"]["content"]
        structured = parse_json_loose(answer)

    answer = ensure_disclaimer(answer)
    usage = data.get("usage", {})
    if METRICS:
        REQ.labels(task, "ok").inc()
        LAT.labels(task).observe(data["_latency_ms"] / 1000)
        TOK.labels("prompt").inc(usage.get("prompt_tokens", 0))
        TOK.labels("completion").inc(usage.get("completion_tokens", 0))
    audit({"ts": time.time(), "request_id": req_id, "key": kid, "task": task,
           "image": meta, "json_mode": json_mode, "usage": usage,
           "latency_ms": data["_latency_ms"], "status": "ok",
           "question_len": len(question)})
    return {"request_id": req_id, "task": task, "answer": answer,
            "structured": structured, "usage": usage,
            "latency_ms": data["_latency_ms"], "disclaimer": DISCLAIMER}


class ChatReq(BaseModel):
    model: str | None = None
    messages: list[dict] = Field(...)
    temperature: float = 0.2
    top_p: float = 0.8
    max_tokens: int = 1200
    stream: bool = False
    tcm_task: str | None = None      # 扩展字段：让网关注入任务模板（tongue/face/...）

    class Config:
        extra = "allow"


@app.post("/v1/chat/completions")
async def chat(req: ChatReq, request: Request,
               x_api_key: str | None = Header(default=None),
               authorization: str | None = Header(default=None)):
    kid = auth(x_api_key, authorization)
    rate_limit(kid)
    if req.stream:
        raise HTTPException(400, "stream=true 请直连 vLLM，或改用非流式（网关暂不支持 SSE 转发）")
    msgs = list(req.messages)
    imgs = 0
    for m in msgs:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "image_url":
                    imgs += 1
                    url = part["image_url"]["url"]
                    if url.startswith("data:image"):
                        try:
                            raw = base64.b64decode(url.split(",", 1)[1])
                            jpeg, _ = normalize_image(raw)
                            part["image_url"]["url"] = to_data_url(jpeg)
                        except HTTPException:
                            raise
                        except Exception as e:
                            raise HTTPException(400, f"invalid image_url: {e}")
            if imgs > MAX_IMAGES:
                raise HTTPException(413, f"too many images (max {MAX_IMAGES})")

    if req.tcm_task:
        spec = TASKS.get(req.tcm_task)
        if not spec:
            raise HTTPException(400, f"unknown tcm_task: {req.tcm_task}")
        sys_msg = {"role": "system", "content": spec["system"] + "\n\n最后必须附免责声明：" + DISCLAIMER}
        if not (msgs and msgs[0].get("role") == "system"):
            msgs.insert(0, sys_msg)

    body = {"model": MODEL_NAME, **req.model_dump(exclude={"tcm_task", "model"},
                                                  exclude_none=True)}
    body["messages"] = msgs
    t0 = time.time()
    try:
        r = await client.post(f"{VLLM_BASE}/chat/completions", json=body)
    except httpx.TimeoutException:
        raise HTTPException(504, "upstream timeout")
    except httpx.HTTPError as e:
        raise HTTPException(502, f"upstream error: {e}")
    if r.status_code >= 400:
        return JSONResponse(r.json() if r.headers.get("content-type", "").startswith("application/json")
                            else {"error": r.text}, status_code=r.status_code)
    out = r.json()
    out["_latency_ms"] = int((time.time() - t0) * 1000)
    if METRICS:
        REQ.labels(req.tcm_task or "passthrough", "ok").inc()
        LAT.labels(req.tcm_task or "passthrough").observe(out["_latency_ms"] / 1000)
    audit({"ts": time.time(), "key": kid, "task": req.tcm_task or "passthrough",
           "images": imgs, "usage": out.get("usage", {}),
           "latency_ms": out["_latency_ms"], "status": "ok"})
    return out


@app.on_event("shutdown")
async def _shutdown():
    await client.aclose()
