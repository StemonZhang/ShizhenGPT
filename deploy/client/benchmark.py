# -*- coding: utf-8 -*-
"""并发压测：总延迟分布 + 吞吐（无第三方依赖）。

python client/benchmark.py --base http://127.0.0.1:8000/v1 --model shizhengpt-vl --n 20 --concurrency 4
"""
import argparse
import json
import os
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


def one(base: str, model: str, prompt: str, key: str) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2, "max_tokens": 400, "stream": False,
    }).encode()
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.load(r)
    return {"latency": time.time() - t0, "usage": data.get("usage", {})}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.getenv("VLLM_BASE", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default="shizhengpt-vl")
    ap.add_argument("--key", default="")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--prompt", default="请用 150 字说明脾虚湿盛的主要表现与调护要点。")
    args = ap.parse_args()

    results, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(one, args.base, args.model, args.prompt, args.key) for _ in range(args.n)]
        for f in as_completed(futs):
            try:
                results.append(f.result())
            except Exception as e:
                print("ERR", e)
    wall = time.time() - t0
    if not results:
        print("全部失败，检查 base/model/端口"); return

    lat = sorted(r["latency"] for r in results)
    comp = sum(r["usage"].get("completion_tokens", 0) for r in results)
    p = lambda q: lat[min(len(lat) - 1, int(len(lat) * q))]
    print(f"成功 {len(results)}/{args.n} | 墙钟 {wall:.2f}s | 吞吐 {len(results)/wall:.2f} req/s")
    print(f"延迟  P50 {p(0.5):.2f}s  P90 {p(0.9):.2f}s  P95 {p(0.95):.2f}s  max {lat[-1]:.2f}s")
    print(f"output tokens/s = {comp / wall:.1f}")


if __name__ == "__main__":
    main()
