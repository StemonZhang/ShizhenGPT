# -*- coding: utf-8 -*-
"""纯文本调用示例（体质辨识 / 报告解读 / 问答）。

pip install openai
python client/example_text.py --task constitution --text "怕冷、手脚冰凉、大便稀溏"
"""
import argparse
import os

from openai import OpenAI


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.getenv("BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--key", default=os.getenv("API_KEY", "sk-demo-123"))
    ap.add_argument("--model", default="shizhengpt-vl")
    ap.add_argument("--task", default="constitution",
                    choices=["constitution", "report", "tongue", "face"])
    ap.add_argument("--text", required=True)
    args = ap.parse_args()

    client = OpenAI(base_url=args.base, api_key=args.key, timeout=90)
    resp = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": args.text}],
        temperature=0.3,
        max_tokens=1000,
        extra_body={"tcm_task": args.task},
    )
    print(resp.choices[0].message.content)


if __name__ == "__main__":
    main()
