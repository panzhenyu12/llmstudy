# Colab CLI + Antigravity + 云端大模型（Qwen4-35B-A3B GGUF）完整实战手册

> 本目录沉淀了从零安装官方 `google-colab-cli`、与 Antigravity 协作、硬件/显存与 200 点额度选型、Google Drive 持久化模型、预编译 `llama.cpp` CUDA 踩坑实录，到 **SSH 端口隧道映射至 Mac 本机 WebUI 实测** 的端到端流程。

---

## 目录

1. [安装与登录 `google-colab-cli`](#1-安装与登录-google-colab-cli)
2. [在 Antigravity 中高效联动 Colab](#2-在-antigravity-中高效联动-colab)
3. [硬件选型、显存账与 200 点额度分析](#3-硬件选型显存账与-200-点额度分析)
4. [云端 L4 一键部署实战（Google Drive + `llama.cpp` CUDA）](#4-云端-l4-一键部署实战google-drive--llamacpp-cuda)
5. [三大关键踩坑与排查实录](#5-三大关键踩坑与排查实录)
6. [SSH 协作与本机 WebUI 端口隧道测试](#6-ssh-协作与本机-webui-端口隧道测试)
7. [关机停计费与收尾清单](#7-关机停计费与收尾清单)
8. [配套可复用脚本](#8-配套可复用脚本)

---

## 1. 安装与登录 `google-colab-cli`

官方 CLI 仓库为 `googlecolab/google-colab-cli`（支持 macOS / Linux），推荐用 `uv` 安装：

```bash
# 方式一：直连 PyPI
uv tool install google-colab-cli

# 方式二：国内网络若直连 PyPI 超时，切清华镜像源 + PyPI 回退
uv tool install google-colab-cli \
  --default-index https://pypi.tuna.tsinghua.edu.cn/simple \
  --index https://pypi.org/simple
```

安装完成后可执行文件位于 `~/.local/bin/colab`。在本地 Mac 终端运行一次额度检查，会弹出浏览器完成 Google OAuth2 授权（Token 缓存在 macOS Keychain，后续命令行和 Agent 均可免登调用）：

```bash
colab usage
```

正常输出示例：
```text
Current balance: 199.52 compute units
Usage rate: 0.00/hr
Active assignments: 0
```

---

## 2. 在 Antigravity 中高效联动 Colab

### 2.1 安装官方内置 `colab-operator` Skill
`google-colab-cli` 自带专门教 AI Agent 操作 Colab 的官方 Skill，导出到 `~/.agents/skills/` 后 Antigravity 会自动发现并按最佳实践调用：

```bash
mkdir -p ~/.agents/skills/colab-operator
colab skill > ~/.agents/skills/colab-operator/SKILL.md
```

> 后续升级 CLI（`colab update --install`）后可重新执行 `colab skill > ...` 同步。本机还额外沉淀了 `references/colab-llm-serving.md`（独立文件，不会被覆盖）。

### 2.2 沙箱权限与防断连要点
- **沙箱边界**：`colab` 启动时会写入 `~/.config/colab-cli/colab.log`、访问网络并读取 macOS Keychain，因此无法在 Antigravity 标准沙箱内运行，审批时选择 **Always Allow** 或在项目权限中放行即可。
- **长任务后台脱离**：代理环境下 `colab exec` 默认 30 秒无输出会 `TimeoutError`，长时间下载/拷贝也可能触发 WebSocket 闪断（`Connection was lost.`）。多分钟任务一律在 VM 侧用 `subprocess.Popen(..., start_new_session=True)` 写入 `/content/*.log` 后台运行，用短命令查日志；若断连导致 Kernel 卡死，用 `colab restart-kernel -s <name>` 恢复（不丢 VM 和磁盘文件）。
- **可选交互式 Notebook 联动**：如果习惯在浏览器里让 Agent 逐个编辑 `.ipynb` Cell，可在 MCP 配置中接入 `googlecolab/colab-mcp`（`uvx git+https://github.com/googlecolab/colab-mcp`）。

---

## 3. 硬件选型、显存账与 200 点额度分析

### 3.1 为什么 `Qwen4-35B-A3B` 实际比“35B”大？
以 [`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) 为例，底层 `Qwen4-35B-A3B` 的总参数量实际约 **57.5B**：
- **35B MoE 主干**（40 层、256 专家，每 token 仅激活 **~3B** 参数 + 3:1 混合线性/稀疏注意力）
- **20.5B N-gram 静态查表（PLE / Engram）**
- **2B MTP 预测头**

各格式体积对比：
- 全量 BF16：~114–121 GB（单卡 H100/G4 都装不下）
- 官方 FP8 + 138 MB `Uncensored-LoRA`：~60 GB（适合 A100 80GB / H100 / G4 跑 vLLM）
- **GGUF `Q4_K_M`**：**34 GiB（36.0 GB）** + 视觉编码器 `mmproj` **861 MiB** + 可选 `mtp` 1.3 GiB
  - 关键机制：新版 `llama.cpp` 默认**按需从磁盘读取 20B N-gram 查表**而不常驻显存，因此 35B MoE 主干 + `mmproj` + 32K 上下文在 L4 上实测仅需 **21.6 GiB VRAM**！

### 3.2 为什么“PC 8G 显存能跑”，但 Mac M1 Pro 16GB 跑不动？
- **PC（8G 显存 + 32–64G 系统内存 = 40–72 GB 总内存）**：把大部分 MoE 专家卸到 32–64 GB DDR 内存，只把注意力层与 KV Cache 放进 8G 显存（常配合 3-bit / IQ3 量化）。
- **Apple M1 Pro 16 GB（统一内存总共仅 16 GB）**：扣除 macOS 占用，实际可用仅 **~10–12 GB**，装不下 21.6 GB 主干，强行 `mmap` 会疯狂换页掉到 `< 1 tok/s` 并磨损 SSD。
- **最佳实践分工**：
  - **本机 M1 Pro 16 GB（0 点数）**：跑 **8B–14B 4-bit（MLX / GGUF）** 无审查或常规模型（占 5–9 GB，20–35 tok/s），以及全部代码编写、数据清洗和 Agent 调试。
  - **Colab GPU（按需开机）**：跑 ≥ 24B/35B 大模型推理、QLoRA 微调、生图/生视频。

### 3.3 Colab 各机型实测与 200 点额度对比

| 机型 | 显存 / 内存 / 临时盘 | 约消耗速率 | 200 点约可用时长 | 跑 Qwen4-35B Q4 实测评价 |
| :--- | :--- | :--- | :--- | :--- |
| **`T4` 标准版** | 15 GB / 12.7 GB / 112 GB | ~1.1 CU/h | ~180 h | 容易 OOM，仅适合 8B–14B 小模型 |
| **`T4 --high-mem`** | 15 GB / ~51 GB / 236 GB | ~1.6–1.7 CU/h | ~120 h | 约 1/3 层溢到 CPU，仅 ~8–15 tok/s，单价几乎与 L4 持平，**不划算** |
| **`L4`（强烈推荐）** | **24 GB / 52 GB / 236 GB** | **~1.5–2.5 CU/h** | **~80–130 h** | **性价比之王**：实测 32K+`mmproj` 占 21.6 GB（**36.8 tok/s**）；拉到 **200K（`204800`）+ `mmproj`** 占 21.2 GB（**30.0 tok/s**），零 OOM；整轮部署+测试仅耗 **1.47 CU** |
| **`A100` (40/80 GB)** | 40/80 GB / 84 GB+ / 236 GB | ~6.7–13+ CU/h | ~15–30 h | 适合超长上下文、FP8 vLLM 或大规模训练，跑完即关 |
| **`H100` / `G4`** | 80 GB / 96 GB | ~18 CU/h | ~11 h | 极限算力/NVFP4 场景按需开启 |

> **4 条省额度铁律**：
> 1. 写代码、调试先在本地 Mac 或 CPU 会话跑通再换 GPU。
> 2. 一次性批处理优先用 `colab run --gpu L4 script.py`（脚本结束或报错都会自动销毁 VM）。
> 3. 交互式长驻会话结束后立刻 `colab stop -s <name>`，并用 `colab sessions` 复核。
> 4. 不要拼错 `--gpu` 参数（合法值：`T4` / `L4` / `G4` / `A100` / `H100`），拼错会静默回退申请 A100！

---

## 4. 云端 L4 一键部署实战（Google Drive + `llama.cpp` CUDA）

### Step 1：开启 L4 会话
```bash
colab new -s qwen4 --gpu L4
```

### Step 2：10 秒装好预编译 `llama.cpp`（免编译）+ 验证 CUDA0
```bash
colab exec -s qwen4 -f 00-colab-setup/scripts/prep_l4_llama.py
```
确认输出包含：
```text
Available devices:
  CUDA0: NVIDIA L4 (22563 MiB, 22369 MiB free)
```

### Step 3：挂载 Google Drive（复用已存模型，免重复下载）
在本地 Mac 终端运行（需交互确认一次 OAuth 授权）：
```bash
colab drivemount -s qwen4
```

### Step 4：把模型从 Drive 拷到本地高速 SSD 并启动 `llama-server`
> **为什么不能直接从 `/content/drive/MyDrive/...` 原地加载？**
> 因为 Qwen4-35B-A3B 的 20B N-gram 表需要按需高频随机读盘，FUSE 挂载的 Google Drive 随机读很慢；先 `cp` 到 Colab 本地 236 GB NVMe SSD（`/content/models/`）再加载，才能跑出满血 36+ tok/s。

在 Colab VM（或通过 `colab exec`）执行：
```bash
SRC="/content/drive/MyDrive/HF_Models/Qwen4-35B-A3B-Uncensored-GGUF"
mkdir -p /content/models
cp -v "$SRC/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf" /content/models/
cp -v "$SRC/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf" /content/models/

# 启动常驻服务（端口 18080）
bash /content/start_server.sh
```

验证服务健康与显存：
```bash
curl -s http://127.0.0.1:18080/health
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
```

> 若 Google Drive 尚未存模型，也可直接在 Colab 上用 `hf download OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf --local-dir /content/models` 高速拉取（GCP 带宽约 200–500 MB/s，约 2–3 分钟）。

---

## 5. 三大关键踩坑与排查实录

1. **预编译 `llama.cpp` 静默回退到 CPU（7 tok/s，显存 0 MiB）**
   - **原因**：Colab 预装 CUDA 13.0，而 `ggml-org/llama.cpp` 的 `ubuntu-cuda-12.8` 发行版把 `cudart-llama-*`（含 `libcudart.so.12`、`libcublas.so.12`）和 `llama-b*` 解压在两个目录。`libggml-cuda.so` 找不到 CUDA 12 动态库时会直接忽略 GPU。
   - **解法**：把 `cudart-llama-*/*.so*` 复制到 `llama` 二进制目录，写入 `/etc/ld.so.conf.d/llama.conf` 并 `ldconfig`，再用 `llama-server --list-devices` 确认出现 `CUDA0`。速度立刻从 7.0 tok/s 飙升至 **36.8 tok/s**。
2. **绑定 `127.0.0.1:8080` 失败退出**
   - **原因**：Google Colab 系统代理自身已占用 `8080` 端口。
   - **解法**：所有自建 `llama-server` / Web 服务改用 `18080`（或其他高位端口）。
3. **L4 加载 `Q4_K_M + mmproj` 报 `cudaMalloc failed`（差 248 MiB）**
   - **原因**：同时传入 `-ngl 99` 与 `--fit on` 时，`-ngl 99` 会直接中止自动适配；且 `llama-server` 默认 `n_slots = 4` 会分配 4 份 KV Cache。
   - **解法**：去掉硬编码 `-ngl 99`，使用 `--fit on -np 1 -c 32768 --flash-attn on -ctk q8_0 -ctv q8_0`，显存稳定在 **21.6 / 23.0 GiB**，零报错。

---

## 6. SSH 协作与本机 WebUI 端口隧道测试

`colab` CLI 的会话记录存放在本机 `~/.config/colab-cli/sessions.json`，Antigravity 与用户终端共享同一台机器。

### 6.1 方式一：SSH 进入远程终端直接命令行提问
```bash
colab ssh -s qwen4
# 若遇 HTTP 429（旧会话残留），加 --force 接管：
# colab ssh -s qwen4 --force
```

连入 `/content` 后即可零等待提问（模型已常驻显存）：
```bash
# 单次快速提问（关闭思考，默认按 Qwen4 推荐采样参数）
python3 /content/ask.py "你的问题"

# 开启思考模式（Thinking ON）
python3 /content/ask.py --think "需要推理的复杂问题"

# 多轮交互式命令行对话（/clear 清空上下文，exit 退出）
python3 /content/chat.py
python3 /content/chat.py --think
```

### 6.2 方式二：SSH 端口隧道 → Mac 本机浏览器 WebUI 实测（最推荐）
利用 `colab ssh --proxy-mode` 作为 OpenSSH `ProxyCommand`，将云端 `127.0.0.1:18080` 转发到本机 `127.0.0.1:18080`：

```bash
# 端口转发 + 同时打开远程 Shell（去掉 -N）
ssh -L 18080:127.0.0.1:18080 \
  -o ProxyCommand="colab ssh --proxy-mode -s qwen4" \
  -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null \
  root@colab-runtime

# 纯端口转发（后台挂着看网页，加 -N；若旧 SSH 冲突可在 ProxyCommand 末尾加 --force）
ssh -N -L 18080:127.0.0.1:18080 \
  -o ProxyCommand="colab ssh --proxy-mode -s qwen4" \
  -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null \
  root@colab-runtime
```

> **进阶便利**：可将以下配置加入本机 `~/.ssh/config`，以后一行 `ssh -L 18080:127.0.0.1:18080 colab-qwen4` 即可直连：
> ```sshconfig
> Host colab-qwen4
>   User root
>   StrictHostKeyChecking no
>   UserKnownHostsFile /dev/null
>   ProxyCommand colab ssh --proxy-mode -s qwen4
> ```

### 6.3 本机浏览器与 API 验证
隧道建立后，在 Mac 本机即可直接访问：
- **网页聊天界面（内置 WebUI）**：打开浏览器访问 **http://127.0.0.1:18080**
  - 支持流式对话、开启/关闭 Thinking、直接拖拽图片测试 `mmproj` 多模态理解。
- **OpenAI 兼容 API**：Base URL 填 `http://127.0.0.1:18080/v1`（可直接接入 Cherry Studio、Chatbox 或本地 Python 脚本）。
- **本机终端快速 API 测试**：
  ```bash
  curl http://127.0.0.1:18080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
      "model": "qwen4",
      "messages": [{"role": "user", "content": "你好，简单自我介绍一下"}],
      "reasoning_effort": "off"
    }'
  ```

---

## 7. 关机停计费与收尾清单

测试结束后**务必停掉 GPU 实例**，确认消耗归零：

```bash
colab stop -s qwen4
colab sessions   # 确认输出 No active sessions found on server.
colab usage      # 确认 Usage rate: 0.00/hr 及剩余 compute units
```

---

## 8. 配套可复用脚本

- [scripts/prep_l4_llama.py](./scripts/prep_l4_llama.py)：在 Colab L4 上自动拉取最新预编译 CUDA 12.8 `llama.cpp`、合并 `cudart`、配置 `ldconfig`、验证 `CUDA0` 并写入提问脚本
- [scripts/start_server.sh](./scripts/start_server.sh)：L4 最优参数启动 `llama-server`（18080 端口、`--fit on -np 1 -c 204800`、`mmproj` 多模态）
- [scripts/ask.py](./scripts/ask.py)：单次流式提问 CLI（支持 `--think`）
- [scripts/chat.py](./scripts/chat.py)：多轮交互式命令行对话 CLI（支持 `--think`、`/clear`）
- [models.md](./models.md)：M1 16GB 本地（0 点）与 Colab L4 备忘模型选型清单（MiniCPM5 / Qwen3.5-9B / Inkling-2-Mini 等）
