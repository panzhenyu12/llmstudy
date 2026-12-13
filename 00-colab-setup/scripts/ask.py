#!/usr/bin/env python3
"""Quick one-shot streaming CLI query against local Colab llama-server (port 18080).

Usage:
  python3 /content/ask.py "你的问题"
  python3 /content/ask.py --think "需要深度推理的问题"
"""
import argparse
import json
import urllib.request


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="+")
    p.add_argument("--think", action="store_true", help="Enable thinking mode")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    args = p.parse_args()

    payload = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": " ".join(args.prompt)}],
        "max_tokens": args.max_tokens,
        "stream": True,
        "temperature": 1.0 if args.think else 0.7,
        "top_p": 0.95 if args.think else 0.8,
        "top_k": 20,
        "reasoning_effort": "high" if args.think else "off",
    }
    if not args.think:
        payload["presence_penalty"] = 1.5

    req = urllib.request.Request(
        args.url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    in_reason = False
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            delta = json.loads(data)["choices"][0].get("delta", {})
            if delta.get("reasoning_content"):
                if not in_reason:
                    print("\033[90m<think>\n", end="", flush=True)
                    in_reason = True
                print(delta["reasoning_content"], end="", flush=True)
            if delta.get("content"):
                if in_reason:
                    print("\n</think>\033[0m\n", end="", flush=True)
                    in_reason = False
                print(delta["content"], end="", flush=True)
    print()


if __name__ == "__main__":
    main()
