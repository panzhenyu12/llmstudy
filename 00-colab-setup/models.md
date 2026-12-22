# 备忘模型清单与硬件匹配笔记

> 结合 **Mac M1 Pro 16GB（本地 0 点）** 与 **Colab L4 24GB（按需计费）** 实测/核对过的模型选型备忘。

---

## 一、M1 Pro 16GB 本地可跑清单（0 点 · 不用 INT2）

> **内存铁律**：macOS 默认只给 GPU 分配约 2/3 统一内存（16GB 上限 ~`10.7 GiB`），扣掉系统开销后**建议模型权重 ≤ 9 GiB**，优先选 `MLX-4bit` 或 `Q4_K_M`～`Q6_K`。

### 1. 去审查版（Uncensored）
| 模型仓库 | 推荐文件 | 体积 | 说明 |
| :--- | :--- | :---: | :--- |
| [`AtomicChat/MiniCPM5-15B-A2.5B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/MiniCPM5-15B-A2.5B-Uncensored-GGUF) | `AD-Q4_K_M` | **8.66 GiB** | **16GB M1 去审查首选**：面壁智能（ModelBest）+ 清华 THUNLP / OpenBMB 出品，15B MoE 仅激活 2.5B，中英文与数理能力强；运行时建议关掉占内存大软件，去审查较温和（456 题中留 24 条拒绝） |
| [`AtomicChat/NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/NVIDIA-Nemotron-3.5-Bolt-E4B-Uncensored-GGUF) | `AD-Q4_K_M` / `AD-Q6_K` | **4.71 / 6.87 GiB** | 基于 `Gemma-4-E4B-it`，极省内存、工具调用快，但知识面与中文弱于 MiniCPM5 |
| [`AtomicChat/LFM3-1.7B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/LFM3-1.7B-Uncensored-GGUF) | `AD-Q4_K_M` / `AD-Q6_K` | **1.05 / 1.48 GiB** | 超轻量常驻测试模型 |
| [`AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF) | `PTQ1_0` | **5.58 GiB** | 1.76-bit 三值压缩自 `Qwen3.8-27B`（MMLU 81.2%、0/24 拒答），但**需 PrismML fork 版 `llama.cpp`** |

### 2. 常规开源版（综合能力主力）
| 模型仓库 | 推荐文件 | 体积 | 说明 |
| :--- | :--- | :---: | :--- |
| [`AtomicChat/Qwen3.5-9B-MLX-4bit`](https://huggingface.co/AtomicChat/Qwen3.5-9B-MLX-4bit) / [`Qwen3.5-9B-GGUF`](https://huggingface.co/AtomicChat/Qwen3.5-9B-GGUF) | `MLX-4bit` / `Q5_K_M` / `Q6_K` | **4.69 / 6.02 / 6.85 GiB** | **16GB M1 综合最强甜点**：多项文本/推理胜过 `Gemma-4-12B-it`，支持 262K 上下文、中文与代码稳 |
| [`AtomicChat/Ornith-9B-MLX-4bit`](https://huggingface.co/AtomicChat/Ornith-9B-MLX-4bit) / [`Ornith-9B-GGUF`](https://huggingface.co/AtomicChat/Ornith-9B-GGUF) | `MLX-4bit` / `Q5_K_M` | **4.69 / 6.02 GiB** | `Qwen3.5-9B` 的代码与 Agent RL 特化分支 |
| [`AtomicChat/gemma-4-12B-it-MLX-4bit`](https://huggingface.co/AtomicChat/gemma-4-12B-it-MLX-4bit) / [`GGUF`](https://huggingface.co/AtomicChat/gemma-4-12B-it-GGUF) | `MLX-4bit` / `Q4_K_M` | **6.27 / 6.87 GiB** | 支持图文+音频多模态、直觉快答响应快 |
| [`AtomicChat/Qwen2.5-14B-Instruct-GGUF`](https://huggingface.co/AtomicChat/Qwen2.5-14B-Instruct-GGUF) | `Q4_K_M` | **8.37 GiB** | 上一代 14B 稳健款（综合推理已被 `Qwen3.5-9B` 反超） |

---

## 二、Colab L4（24 GB VRAM）备选清单

> **注意**：`Qwen4-35B-A3B`、`Inkling-2-Mini` 等 26B–35B MoE 模型在 4-bit 下均超出 16GB M1 能力圈，统一放到 **Colab L4** 跑。

| 模型仓库 | 推荐量化 | 体积 | 适用场景与备注 |
| :--- | :--- | :---: | :--- |
| [`AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF)（原权重 [`OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored)） | `IQ4_XS` + `mmproj-BF16` | **15.22 GB + 3.85 GB**（L4 实测 `19.6 GB` VRAM） | **当前网安后训练指定主力**：Dense 29.6B（27.8B LM / 52 层 / 202K 词表 + 1.8B 视觉塔），原生 1M 上下文；L4 实测 `CTX=16K` 纯 GPU 解码 **`16.1–16.5 tok/s`**；Unsloth 支持动态 4-bit QLoRA + `offload_embedding=True`（24GB 最低门槛，长序列 SFT/DPO/GRPO 推荐切 A100） |
| `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF` | `Q4_K_M` + `mmproj` | **36 GB 盘 / 21.2 GB VRAM** | **已验证（200K 上下文 / 30 tok/s）**：中文、通用能力与长上下文备选；需先拷到 NVMe SSD |
| [`AtomicChat/Inkling-2-Mini-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF) | `AD-Q4_K` / `AD-Q5_K` | **16.53 / 19.16 GB**（+ `mmproj` 0.64 GB） | **对话去审查版**：26.4B Looped MoE（中间 12 层循环 3 次），推理/代码深、L4 显存宽松 |
| [`AtomicChat/Inkling-2-Mini-Base-GGUF`](https://huggingface.co/AtomicChat/Inkling-2-Mini-Base-GGUF) | `AD-Q4_K`（或 `AD-Q5_K`）+ `mmproj` | **16.61 GB（或 19.16 GB）+ 0.64 GB** | **基座续写版（无 Chat Template）**：仅用于测原始文本续写/Pretrain 对比，不适合直接聊天；推荐在 **Colab L4** 上用 `llama-completion` 跑 |
