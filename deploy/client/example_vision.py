# -*- coding: utf-8 -*-
"""openai SDK 图片调用示例（最贴近业务代码的写法）。

pip install openai
python client/example_vision.py --image samples/tongue.jpg --question "我舌苔厚吗？"
"""
import argparse
import base64
import json
import os

from openai import OpenAI


def b64(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.getenv("BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--key", default=os.getenv("API_KEY", "sk-demo-123"))
    ap.add_argument("--model", default="shizhengpt-vl")
    ap.add_argument("--image", required=True)
    ap.add_argument("--question", default="我舌苔厚吗？需要怎么调护？")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base, api_key=args.key, timeout=90)
    resp = client.chat.completions.create(
        model=args.model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": b64(args.image)}},
                {"type": "text", "text": args.question},
            ],
        }],
        temperature=0.2,
        max_tokens=1200,
        extra_body={"tcm_task": "tongue"},   # 网关扩展：注入中医提示词模板
    )
    print(resp.choices[0].message.content)
    print("\n--- usage ---")
    print(json.dumps(resp.usage.model_dump() if hasattr(resp.usage, "model_dump") else {},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
