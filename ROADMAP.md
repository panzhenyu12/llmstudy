# AI 工程实战学习路线（2 小时单元制 · 自动顺延）

> **使用方式**
> - 每个单元设计为 **~2 小时**（工作日碎片化友好），不绑定固定日期。
> - 完成后把对应子任务从 `- [ ]` 改为 `- [x]`；若消耗了 Colab 点数，在「点数账本」里顺手记一笔。
> - 每个工作日早上 9:00（Asia/Shanghai）会自动读取本文件与 [TODAY.md](./TODAY.md)：
>   - **未完成**：自动顺延剩余子项到当天，不堆新任务；
>   - **已完成**：自动推进到下一个未完成单元。

---

## Colab 200 点数账本

- **总预算**：200 点
- **已消耗**：4.22 点
- **剩余预算**：195.78 点

| 阶段 | 预算点数 | 实耗点数 | 推荐算力 |
| :--- | :---: | :---: | :--- |
| 阶段一：LLM 训练实战（U01–U05） | 45 | 0 | 本地 Mac + Colab L4 |
| 阶段二：Agent 工程实战（U06–U10） | 5 | 0 | 本地 Mac（基本 0 点） |
| 阶段三：视频生成实战（U11–U15） | 80 | 0 | Colab L4 / A100 |
| 阶段四：三合一综合项目（U16–U20） | 35 | 0 | 本地 Mac + Colab L4 |
| 机动缓冲（OOM/重跑/自由探索） | 35 | 4.22 | — |

> **省点铁律**：写代码、洗数据、调 Prompt 全在本地 Mac；Colab 连上 GPU 后只跑训练/推理，**跑完立刻断开 Runtime**；开卡前先看右上角实时费率。

---

## 阶段一：LLM 训练与微调实战（U01–U05 · 预算 ~45 点）

### U01 · 训练全景图、显存账本与数据准备
- **环境**：本地 Mac（0 点） | **状态**：`in_progress`
- [ ] 梳理 Pretrain / SFT / DPO / GRPO 各自的数据格式与适用场景（写 1 页笔记）
- [ ] 手算 7B 模型全量微调 vs LoRA vs QLoRA 的显存占用（参数 + 梯度 + 优化器 + 激活）
- [ ] 选定一个垂直微调小场景（建议：**视频生成英文运镜 Prompt 改写助手**，方便第 4 阶段复用）
- [ ] 在本地准备好 200~500 条 JSONL 格式（ChatML/Alpaca）SFT 数据并做基础去重校验
- **验收标准**：本地生成可直接喂给 Unsloth/TRL 的 `sft_train.jsonl` 与 `sft_val.jsonl`。

### U02 · 用 Unsloth 跑通 7B/8B 模型 QLoRA SFT
- **环境**：Colab L4（~10 点） | **状态**：`todo`
- [ ] 在本地写好训练脚本/Notebook（`Unsloth` + `FastLanguageModel` + `SFTTrainer`，4-bit 加载 Qwen2.5/Qwen3-7B/8B）
- [ ] 上传数据集到 Colab，用 L4 跑通 1~3 epoch SFT，观察 `train_loss` 与 `eval_loss`
- [ ] 对比微调前后 5 个验证样本的输出差异，保存 LoRA adapter 到 Google Drive
- [ ] 跑完立即断开 Runtime 并记录实际点数消耗
- **验收标准**：Drive 中保存可用 LoRA adapter，验证集输出风格明显向目标靠拢。

### U03 · LoRA 合并、量化导出 GGUF 与本地 `llama.cpp` 闭环
- **环境**：Colab L4（~10 点） + 本地 Mac | **状态**：`todo`
- [ ] 在 Colab 上将 U02 的 LoRA 权重 merge 回基座模型，并导出 `Q4_K_M` GGUF（Unsloth 内置 `save_pretrained_gguf` 或 `llama.cpp`）
- [ ] 下载 GGUF 到本地 `/Users/modao/work/llm/`，用现有 `llama.cpp` 跑通交互推理与 `llama-server`
- [ ] 对比本地微调版与原版基座在 10 个测试题上的响应速度、格式稳定性和质量
- **验收标准**：完成“Colab 训练 → GGUF 导出 → 本地 Mac 推理”全链路闭环。

### U04 · TRL 生态与 DPO 偏好对齐实战
- **环境**：Colab L4（~10 点） | **状态**：`todo`
- [ ] 构造 100~200 条偏好数据（`prompt / chosen / rejected`），重点区分“高质量输出”与“常见烂输出”
- [ ] 用 `TRL` 的 `DPOTrainer`（配合 LoRA）在 Colab L4 上跑通小规模偏好对齐
- [ ] 观察 `rewards/margins` 与 `rewards/accuracies` 曲线，抽测 5 个案例对比 SFT 与 DPO 差异
- **验收标准**：理解 DPO 核心超参（`beta`、学习率），并能根据奖励曲线判断是否过拟合。

### U05 · GRPO（可验证奖励强化学习）入门实战
- **环境**：Colab L4（~15 点） | **状态**：`todo`
- [ ] 理解 GRPO 与 PPO 的核心区别（去掉 Critic 模型、组内相对优势）及 Reward Function 设计
- [ ] 使用 Unsloth/TRL 官方 GRPO 模板，针对可验证规则（如严格 JSON/XML 格式 + 长度/关键词规则或数学题）定义 2~3 个奖励函数
- [ ] 在 Colab L4 上跑通 100~300 steps，观察 reward 曲线变化并保存 checkpoint
- **验收标准**：亲手写过可运行的 Reward Function 并看到模型输出随 GRPO 步数收敛。

---

## 阶段二：Agent 工程与系统实战（U06–U10 · 预算 ~5 点）

### U06 · Function Calling 与结构化输出底座
- **环境**：本地 Mac（0 点，用本地 `llama-server` 或 API） | **状态**：`todo`
- [ ] 用 Python 直接调用 OpenAI-compatible 接口（不依赖框架），实现多工具 JSON Schema 定义与 Tool Calling 解析
- [ ] 实现 Pydantic 校验 + 失败自动回传错误信息让模型自我修正（Retry Loop）
- [ ] 对比本地小模型与云端 API 在工具调用准确率上的差异
- **验收标准**：写出一个可复用的 `llm_client.py`，支持稳定工具调用与结构化输出。

### U07 · 手写 ReAct / Plan-and-Execute Agent 核心循环
- **环境**：本地 Mac（0 点） | **状态**：`todo`
- [ ] 不借助 LangChain 等重框架，手写 150 行以内的 ReAct 循环（Thought → Tool Call → Observation → Final Answer）
- [ ] 加入工程护栏：最大步数限制、重复工具调用检测、超时控制与 Token 上下文截断
- [ ] 接入 3 个本地工具（文件读写、Shell 查询、网页/文档搜索）完成一个多步任务
- **验收标准**：Agent 能自主拆解并完成至少 3 步串联的工具调用任务，且不会死循环。

### U08 · MCP（Model Context Protocol）开发与接入
- **环境**：本地 Mac（0 点） | **状态**：`todo`
- [ ] 学习 MCP 架构（Host / Client / Server、Tools / Resources / Prompts）
- [ ] 用官方 Python `mcp` SDK 写一个自定义本地 MCP Server（例如封装本地任务管理或视频素材目录管理）
- [ ] 在自己 U07 的 Agent 或客户端中连接该 MCP Server 并完成端到端调用
- **验收标准**：独立写出并调通 1 个自定义 MCP Server。

### U09 · Agent 记忆、RAG 与状态持久化
- **环境**：本地 Mac（0 点） | **状态**：`todo`
- [ ] 给 Agent 加上会话历史持久化（SQLite/JSON）与摘要压缩（超出窗口自动总结早期对话）
- [ ] 实现轻量本地知识检索（BM25 + 向量检索混合，例如用于检索“视频生成优秀 Prompt 库”）
- [ ] 验证 Agent 在跨会话场景下能记住用户偏好并召回正确知识片段
- **验收标准**：重启程序后能恢复任务状态，并能基于检索结果提升回答质量。

### U10 · Agent 评测（Eval）与可观测性
- **环境**：本地 Mac（0 点） | **状态**：`todo`
- [ ] 为你的 Agent 写一套 15~20 条自动化评测集（涵盖正常路径、参数缺失、工具报错、越界请求）
- [ ] 记录每次运行的 Trace（每步耗时、Token 数、工具调用序列、成败原因）
- [ ] 针对评测中暴露的 2~3 个失败案例优化 System Prompt 或工具描述，重跑对比通过率
- **验收标准**：产出可重复运行的评测脚本与优化前后对比表。

---

## 阶段三：视频生成原理与实战（U11–U15 · 预算 ~80 点）

### U11 · 视频生成技术栈与原理地图
- **环境**：本地 Mac（0 点） | **状态**：`todo`
- [ ] 梳理现代视频生成核心组件：3D VAE（时空压缩）、DiT（Diffusion Transformer）、Flow Matching、文本编码器（T5/UMT5）
- [ ] 对比主流开源视频模型（Wan 2.1 / LTX-Video / CogVideoX / HunyuanVideo）的显存需求与擅长场景
- [ ] 准备好 U12 要用的 Colab Diffusers 推理脚本与 5 组英文运镜测试 Prompt
- **验收标准**：明确 24GB（L4）与 40/80GB（A100）分别能跑哪些模型与分辨率。

### U12 · Diffusers 上手开源视频模型推理（T2V & I2V）
- **环境**：Colab L4（~15 点） | **状态**：`todo`
- [ ] 在 Colab L4 上用 `diffusers` 跑通轻量开源视频模型（推荐 **LTX-Video** 或 **Wan 2.1 1.3B**）文生视频（T2V）
- [ ] 跑通图生视频（I2V），准备 2 张参考图测试首帧保持与运动自然度
- [ ] 系统对比不同步数（steps）、引导系数（guidance scale）、帧数与分辨率对耗时、显存和画质的影响
- **验收标准**：导出至少 4 段本地可播放的 MP4 对比样本并记录最佳参数组合。

### U13 · ComfyUI 视频工作流与推理加速（量化 / TeaCache）
- **环境**：Colab L4（~20 点） | **状态**：`todo`
- [ ] 在 Colab 部署 ComfyUI（或 Headless API 模式）并加载主流视频工作流（如 Wan 2.1 / LTX-Video 工作流）
- [ ] 实战推理加速技巧：FP8/GGUF 量化加载、CPU Offload、**TeaCache / SageAttention** 等加速方案对比
- [ ] 测试可控生成能力：首尾帧控制（First-Last Frame）或提示词增强节点
- **验收标准**：保存一份可复用的 ComfyUI Workflow JSON，并测出加速前后的单条生成耗时。

### U14 · 大尺寸视频模型对比实验（A100 专场）
- **环境**：Colab A100（~25 点，严格控制在 2 小时内） | **状态**：`todo`
- [ ] 在 A100 上跑通更高画质模型（如 **Wan 2.1 14B 量化版** 或 **CogVideoX-5B**）
- [ ] 用与 U12 相同的 5 组测试 Prompt 生成对比视频，评估物理规律、运镜稳定性与人物一致性
- [ ] 将生成的视频与参数归档回本地/Google Drive，立刻断开 A100
- **验收标准**：形成一套小模型（L4）vs 大模型（A100）的画质/成本选型结论。

### U15 · 视频模型 LoRA 微调初体验
- **环境**：Colab L4/A100（~20 点） | **状态**：`todo`
- [ ] 准备 10~15 段短素材（或特定画风图/视频片段）并做好自动打标（Captioning）
- [ ] 使用开源训练框架（如 `diffusion-pipe` / `musubi-tuner` / `finetrainers`）跑通一次小步数（如 200~500 steps）视频 LoRA 训练
- [ ] 加载训练好的 LoRA 生成 2 段测试视频，验证风格/主体迁移效果
- **验收标准**：完整走通“素材准备 → 打标 → LoRA 训练 → 推理挂载”全流程。

---

## 阶段四：三合一综合实战 Capstone（U16–U20 · 预算 ~35 点）

> **项目目标**：打造一个 **「自动化短视频分镜与生成 Agent」**——输入一句话创意，Agent 自动规划分镜、调用你微调的 LLM 生成专业运镜 Prompt、触发 Colab 视频模型批量出片并拼接成片。

### U16 · 系统架构设计与接口联调
- **环境**：本地 Mac（0 点） | **状态**：`todo`
- [ ] 设计端到端数据流：`用户创意 → 分镜 Agent → 微调 Prompt LLM → 视频生成后端 → FFmpeg 拼接`
- [ ] 定义分镜 JSON Schema（镜头号、景别、运镜、英文 Prompt、时长、首帧参考）
- [ ] 搭好本地项目骨架与配置文件
- **验收标准**：架构图与 JSON Schema 落地，模块间可用 Mock 数据跑通。

### U17 · 串联本地微调 LLM + 分镜规划 Agent
- **环境**：本地 Mac（0 点） | **状态**：`todo`
- [ ] 将 U03 导出的本地 GGUF 模型通过 `llama-server` 接入 Agent，专门承担“中文创意 → 视频模型英文运镜 Prompt”改写
- [ ] 让 Agent 支持将一句话扩写为 3~4 个连贯分镜，并自动校验 Prompt 规范性
- [ ] 跑通本地端到端脚本，输出完整 `storyboard.json`
- **验收标准**：输入任意主题，30 秒内生成高质量、结构化的 3~4 镜分镜表。

### U18 · 封装 Colab 视频生成推理接口
- **环境**：Colab L4（~15 点） + 本地 Mac | **状态**：`todo`
- [ ] 在 Colab 上启动轻量视频生成服务（ComfyUI API 或 FastAPI 包装 `diffusers`）
- [ ] 实现本地 Agent 向 Colab 提交分镜生成任务、轮询状态并自动拉回 MP4 文件
- [ ] 跑通单镜头端到端远程调用并做好异常重试
- **验收标准**：本地一条命令可触发 Colab 生成视频并自动下载到本地目录。

### U19 · 批量出片、自动化质检与成片拼接
- **环境**：Colab L4（~15 点） + 本地 Mac | **状态**：`todo`
- [ ] 跑通完整的 3~4 镜头批量生成，支持前镜尾帧作为后镜首帧（I2V 衔接）提升连贯性
- [ ] 用本地 `ffmpeg` 自动将多段镜头拼接、统一帧率/分辨率并输出最终短片
- [ ] 给 Agent 加上基础质检逻辑（检查文件完整性、时长、分辨率，失败镜头支持单镜重生成）
- **验收标准**：生成至少 1 条完整的 15~20 秒多镜头 AI 短片。

### U20 · 复盘整理、文档沉淀与下一步规划
- **环境**：本地 Mac（0 点） + 可选 Colab（~5 点） | **状态**：`todo`
- [ ] 整理项目 README、运行步骤、演示成片与踩坑笔记
- [ ] 核算 200 点 Colab 实际消耗情况，总结各卡型最佳使用姿势
- [ ] 规划下一阶段深造方向（如更大规模 RLHF/Agentic RL、长视频一致性、或个人产品化）
- **验收标准**：拥有一套可展示、可复现的完整作品集仓库。
