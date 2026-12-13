import json
import os
import subprocess
import urllib.request

print("=== [1/3] Checking GPU & Disk ===", flush=True)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", shell=True, text=True, capture_output=True).stdout, flush=True)
print(subprocess.run("df -h /content | tail -n 1", shell=True, text=True, capture_output=True).stdout, flush=True)

print("=== [2/3] Installing prebuilt llama.cpp (Ubuntu CUDA 12.8 x64) ===", flush=True)
req = urllib.request.Request(
    "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=3",
    headers={"User-Agent": "colab-setup"},
)
with urllib.request.urlopen(req, timeout=20) as resp:
    rels = json.loads(resp.read().decode())

urls = []
tag_used = None
for rel in rels:
    assets = {a["name"]: a["browser_download_url"] for a in rel.get("assets", [])}
    matched = [
        (name, url)
        for name, url in sorted(assets.items())
        if "ubuntu" in name and "cuda-12.8" in name and "x64" in name
    ]
    if len(matched) >= 2:
        urls = matched
        tag_used = rel["tag_name"]
        break

if not urls:
    raise SystemExit("No Ubuntu CUDA 12.8 x64 llama.cpp release found!")

print(f"Release {tag_used}: {[u[0] for u in urls]}", flush=True)
os.makedirs("/content/llama", exist_ok=True)
os.chdir("/content/llama")
for name, url in urls:
    print(f"  downloading {name}...", flush=True)
    subprocess.run(["curl", "-fsSL", "-o", name, url], check=True)
    print(f"  extracting {name}...", flush=True)
    subprocess.run(["tar", "-xzf", name], check=True)
    os.remove(name)

p = subprocess.run("find /content/llama -maxdepth 3 -type f -name 'llama-server' | head -n 1", shell=True, text=True, capture_output=True)
bin_dir = os.path.dirname(p.stdout.strip())
if not bin_dir:
    raise SystemExit("llama-server binary not found!")

# Merge cudart .so files next to libggml-cuda.so (Colab ships CUDA 13.0)
subprocess.run(f"cp -af /content/llama/cudart-llama-*/*.so* {bin_dir}/", shell=True, check=True)
with open("/etc/ld.so.conf.d/llama.conf", "w") as f:
    f.write(bin_dir + "\n")
subprocess.run(["ldconfig"], check=True)

for b in os.listdir(bin_dir):
    full = os.path.join(bin_dir, b)
    if os.path.isfile(full) and os.access(full, os.X_OK) and not b.endswith(".so") and ".so." not in b:
        dst = os.path.join("/usr/local/bin", b)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(full, dst)

print("llama-server --version:", subprocess.run(["llama-server", "--version"], text=True, capture_output=True).stderr.strip() or subprocess.run(["llama-server", "--version"], text=True, capture_output=True).stdout.strip(), flush=True)
print("llama-server --list-devices:\n" + subprocess.run(["llama-server", "--list-devices"], text=True, capture_output=True).stdout.strip(), flush=True)

print("=== [3/3] Writing helper scripts (/content/ask.py, /content/chat.py) ===", flush=True)
ask_py = r'''#!/usr/bin/env python3
import argparse, json, urllib.request

p = argparse.ArgumentParser()
p.add_argument("prompt", nargs="+")
p.add_argument("--think", action="store_true")
p.add_argument("--max-tokens", type=int, default=2048)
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
    "http://127.0.0.1:18080/v1/chat/completions",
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
'''
chat_py = r'''#!/usr/bin/env python3
import argparse, json, urllib.request

p = argparse.ArgumentParser()
p.add_argument("--think", action="store_true")
p.add_argument("--system", default="")
args = p.parse_args()

messages = [{"role": "system", "content": args.system}] if args.system else []
print(f"Qwen4-35B-A3B-Uncensored Chat (think={'on' if args.think else 'off'}). 'exit' to quit, '/clear' to reset.\n")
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
        "http://127.0.0.1:18080/v1/chat/completions",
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
'''
for path, content in (("/content/ask.py", ask_py), ("/content/chat.py", chat_py)):
    with open(path, "w") as f:
        f.write(content)
    os.chmod(path, 0o755)
os.makedirs("/content/models", exist_ok=True)
print("=== READY FOR DRIVEMOUNT ===", flush=True)
