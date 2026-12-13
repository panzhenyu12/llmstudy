#!/usr/bin/env python3
"""Interactive multi-turn CLI chat against local Colab llama-server (port 18080).

Usage:
  python3 /content/chat.py          # thinking off (fast)
  python3 /content/chat.py --think  # thinking on
"""
import argparse
import json
import urllib.request


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--think", action="store_true")
    p.add_argument("--system", default="")
    p.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    args = p.parse_args()

    messages = [{"role": "system", "content": args.system}] if args.system else []
    print(
        f"Qwen4-35B-A3B-Uncensored Chat (think={'on' if args.think else 'off'}). "
        "Type 'exit' to quit, '/clear' to reset.\n"
    )
    while True:
        try:
            user_msg = input("\033[1;32mYou>\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_msg:
            continue
        if user_msg.lower() in ("exit", "quit"):
            break
        if user_msg == "/clear":
            messages = [m for m in messages if m["role"] == "system"]
            print("(history cleared)\n")
            continue

        messages.append({"role": "user", "content": user_msg})
        payload = {
            "model": "qwen4",
            "messages": messages,
            "max_tokens": 4096,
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
        print("\033[1;36mQwen4>\033[0m ", end="", flush=True)
        full_reply, in_reason = [], False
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
                    full_reply.append(delta["content"])
        print("\n")
        messages.append({"role": "assistant", "content": "".join(full_reply)})


if __name__ == "__main__":
    main()
