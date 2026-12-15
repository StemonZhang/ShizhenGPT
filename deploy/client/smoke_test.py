# -*- coding: utf-8 -*-
"""全链路自检：/healthz → /readyz → /metrics → 一次真实图文推理。无第三方依赖。

python client/smoke_test.py --base http://127.0.0.1:8080 --key sk-demo-123 --image samples/tongue.jpg
"""
import argparse
import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request
import uuid


def _build_multipart(fields: dict, file_field: str, file_path: str) -> tuple[bytes, str]:
    boundary = "----dsh" + uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n"
        )
    ctype = mimetypes.guess_type(file_path)[0] or "application/octet-stream"
    with open(file_path, "rb") as f:
        data = f.read()
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; "
        f"filename=\"{os.path.basename(file_path)}\"\r\nContent-Type: {ctype}\r\n\r\n"
    )
    body = b"".join(p.encode() if isinstance(p, str) else p for p in parts) + data + \
        f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def post(base: str, path: str, body: bytes, ctype: str, key: str) -> tuple[int, str]:
    req = urllib.request.Request(base.rstrip("/") + path, data=body, method="POST")
    req.add_header("Content-Type", ctype)
    req.add_header("X-API-Key", key)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def get(base: str, path: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(base.rstrip("/") + path, timeout=10) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.getenv("BASE_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--key", default=os.getenv("API_KEY", "sk-demo-123"))
    ap.add_argument("--image", required=True)
    ap.add_argument("--question", default="请分析这张舌象照片，给出调护建议。")
    args = ap.parse_args()

    ok = 0
    for path in ("/healthz", "/readyz"):
        code, body = get(args.base, path)
        print(f"{path:>9} -> {code} {body[:120]}")
        ok += code == 200

    body, ctype = _build_multipart(
        {"question": args.question, "task": "tongue", "json_mode": "false"},
        "image", args.image)
    code, resp = post(args.base, "/v1/shizheng/vision", body, ctype, args.key)
    print(f"/v1/shizheng/vision -> {code}")
    if code == 200:
        data = json.loads(resp)
        print("request_id:", data["request_id"], "| latency_ms:", data["latency_ms"])
        print("answer:", data["answer"][:400].replace("\n", " "))
        ok += 1
    else:
        print(resp[:500])

    code, body = get(args.base, "/metrics")
    print(f"{'metrics':>9} -> {code} ({len(body)} bytes)")

    print("\n结论：", "PASS" if ok >= 3 else "FAIL（引擎/网关/鉴权/图片链路至少一处不通）")


if __name__ == "__main__":
    main()
