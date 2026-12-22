# U01 知识点笔记：AI 训练全景图、30B 显存账本与网安 SFT 数据规范

> 对应单元：`U01 · AI 训练全景图、30B 显存账本与网安 SFT 数据规范`（预计 2 小时 · 本地 Mac 0 点数）
> 主力目标模型：**`Muse-Glimmer-1.5-30B-Uncensored`**（结合本地 [`pagent` + `cmd/rsi`](../../02-agent/pagent/docs/RSI_BLUEPRINT.md) 双飞轮体系）

---

## 1. AI / LLM 训练四阶段全景图

现代大模型的训练不是“把资料喂进去就变强”，而是四个分工明确、层层递进的阶段：

| 阶段 | 核心目标 | 数据格式 | 核心算法 / Loss | 典型算力 | 在我们网安项目里怎么用 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Pretrain（预训练）** | 学世界知识、编程语言、协议与基础逻辑 | 海量无标注纯文本（TB 级） | Next-Token Prediction（交叉熵 Cross-Entropy） | 数百~数千卡 GPU | **不自己从零训**，直接复用已具备强代码与多步推理底座的 `Muse-Glimmer-1.5-30B-Uncensored` |
| **SFT（监督微调）** | 学领域思维模板、工具调用规范、结构化审计输出 | `messages` 对话/轨迹（几百~几千条高纯度样本） | 只对 `assistant` 回复算 Cross-Entropy Loss | 单卡 L4 (24GB) 或 A100 + QLoRA | **核心起手式**：教会模型按“证据收集 → Source-to-Sink 分析 → 验证与修复”输出推理链 |
| **DPO（直接偏好优化）** | 拉大“好分析/正确验证路径”与“误报/臆测/跳步”的概率差距 | 三元组 `(prompt, chosen, rejected)` | 对比损失（隐式奖励 + KL 约束 `beta`） | 单卡 A100 + LoRA（小规模 L4 可试） | 用 `pagent` 真实轨迹里的 **Step-DPO** 偏好对，压低白盒误报与黑盒盲猜 |
| **GRPO（组相对策略优化）** | 针对可自动验证的任务，用强化学习激发多步深度推理 | 只需 `prompt` + **Reward Function（确定性判分代码）** | 同一 prompt 采样 $G$ 条回答，组内算相对优势更新策略 | 单卡 A100 + Unsloth/TRL | 面向 **CTF 校验、授权靶场单测断言、白盒根因定位** 等可客观验分的任务 |

### 四种数据格式在网安后训练里长什么样？

- **SFT（ChatML / OpenAI `messages` 格式，Unsloth/TRL 原生支持）**：
  ```json
  {
    "messages": [
      {"role": "system", "content": "你是一名严谨的安全代码审计与 CTF 推理助手..."},
      {"role": "user", "content": "[白盒审计] 请分析以下 Python Flask 路由是否存在 SQL 注入风险，并给出数据流追踪与修复建议..."},
      {"role": "assistant", "content": "<think>1. 识别输入源（Source）... 2. 追踪数据流到执行点（Sink）... 3. 验证过滤是否缺失...</think>\n**结论**：存在 CWE-89 SQL 注入风险..."}
    ]
  }
  ```
- **Step-DPO（成对偏好）**：
  ```json
  {
    "prompt": "（审计某 Go HTTP 接口的鉴权逻辑）...",
    "chosen": "先用 rg 定位中间件注册与资源归属校验，发现 handler 仅校验登录态未校验 resource.OwnerID == user.ID，给出复现单测思路与修复补丁。",
    "rejected": "只看文件名就臆断存在任意文件读取，未读取关键路由文件且结论与源码不符。"
  }
  ```
- **GRPO（Prompt + 确定性 Reward Function）**：
  - 不需要硬写死唯一标准答案文本，只需要给题目 `prompt` + 本地 Python 判分器（例如：白盒是否正确命中目标文件/行号/CWE、靶场验证单测是否通过、CTF 解题输出是否匹配预期 Flag）。模型每次采样 $G$ 条解题路径，答对且推理规范的拿高分、误报或跳步的扣分。

---

## 1.5 大模型「RL（强化学习）」核心概念速查

### 一句话讲透：Pretrain / SFT / RL 的本质区别
- **Pretrain（预训练）**：读海量语料，学会语言、代码与世界知识（**打地基**）。
- **SFT（监督微调）**：老师给完整示范，学生照着模仿（**学规范与套路**）。
  - **局限**：SFT 只见“正例”，**不知道哪种误判最致命**，遇到陌生架构容易照猫画虎产生幻觉或误报。
- **RL（强化学习）**：**不给死答案，只给“可验证的评分标准（Reward）”**。让模型自己尝试多条排查路线，验证成功就加分、误报或走偏就扣分——模型因此能学会**自我质疑、二次核查证据、回溯修正假设**（这正是代码审计和 CTF 最稀缺的能力）。

### 大模型 RL 高频 10 个核心概念

| 概念 | 大白话解释 | 在我们工程里怎么对应 |
| :--- | :--- | :--- |
| **Policy（策略模型 $\pi_\theta$）** | 正在被训练的 **LLM 本身**（输入上下文，输出 token 概率分布）。 | 加载并更新 LoRA 权重的 `Muse-Glimmer-1.5-30B-Uncensored`。 |
| **Reference Model（参考模型 $\pi_{\text{ref}}$）** | 训练前冻结下来的**原始权重快照**，用来当锚点。 | 防止模型为了骗分把原本的代码与工具调用能力训崩。 |
| **Reward（奖励）** | 给整条回答打的标量分数（如 `+1.0` / `-0.5`）。 | 我们的安全判分器（CWE/定位命中、合法靶场断言通过、格式完整）。 |
| **RLHF** | 早期路线：收集人类偏好 → 训奖励模型（RM） → 用 PPO 训 LLM。 | 同时装 4 个模型（Policy/Ref/RM/Critic），个人单卡极难承受。 |
| **RLVR（可验证奖励强化学习）** | **DeepSeek-R1 核心路线**：放弃容易被钻空子的神经裁判，改用**客观代码规则**打分。 | **网安与 CTF 天选路线**：靶场断言、单测复现、CTF 校验都是 100% 确定性奖励。 |
| **PPO（近端策略优化）** | 经典 RL，额外需要一个 Critic 网络估计每步价值，并用 Clip 限制更新步幅。 | 显存与调参开销大，单卡 30B 不划算。 |
| **DPO（直接偏好优化）** | 免在线采样的离线对比对齐：直接拿现成 `(chosen, rejected)` 算 Loss。 | 稳定、省显存，极适合消化 `pagent` 真实踩坑分叉产生的 Step-DPO 数据。 |
| **GRPO（组相对策略优化）** | **砍掉 Critic 网络**：同一题生成 $G$ 条回答，按组内均值算相对优势（高于均值强化、低于均值压低）。 | `TRL` / `Unsloth` 跑 RLVR 的主力算法（对应后续 `U10` 实战）。 |
| **KL Penalty（KL 散度惩罚 $\beta$）** | 拴住模型的“安全绳”：偏离参考模型太远就扣分。 | `beta` 太大训不动，太小容易复读或丧失通用推理能力。 |
| **Reward Hacking（钻空子）** | 模型学会“骗分”而非真正变强（例如乱报所有可能 CWE 来赌命中、或疯狂凑字数）。 | Reward 必须叠加**误报惩罚 + 证据引用校验 + 独立 Holdout 哨兵审计**。 |

---

## 2. 显存账本：7B vs `Muse-Glimmer-1.5-30B-Uncensored`

训练时 GPU 显存由 **4 大块** 组成：

$$\text{Total VRAM} \approx \text{Weights} + \text{Gradients} + \text{Optimizer States} + \text{Activations}$$

### 2.1 先看经典 7B 基准（建立量级直觉）
- **BF16 全量微调**：权重 `14 GB` + 梯度 `14 GB` + AdamW 优化器状态 `84 GB` + 激活值 `8~20 GB` ≈ **`120 GB+`**（单张 A100 80GB 也装不下）。
- **BF16 LoRA（可训参数 ~1%）**：权重 `14 GB` + LoRA 梯度/优化器 `~1.1 GB` + 激活值 `3~6 GB` ≈ **`18~21 GB`**（L4 24GB 贴边）。
- **QLoRA（4-bit NF4 基座 + 8-bit AdamW + 梯度检查点）**：权重 `~3.9 GB` + LoRA `~0.8 GB` + 激活值 `2~5 GB` + 框架开销 `~1.5 GB` ≈ **`8~11 GB`**（L4 极宽裕）。

### 2.2 再看我们的主力模型：`Muse-Glimmer-1.5-30B-Uncensored`
已验证的架构与实测参数：
- **参数构成**：总计 **~29.6B**（Dense **27.8B 语言模型**，52 层，hidden=6656，GQA 32Q/2KV + **1.8B ViT-G/14 视觉塔**）；词表高达 **202,048**；原生支持最高 1M 上下文；BF16 原始权重约 **55.7 GiB**。
- **Colab L4 (24GB) 推理实测基线**：`IQ4_XS`（15.22 GB）+ `mmproj-BF16`（3.85 GB）纯 GPU 占用 **`19.6 / 23.0 GB`**，`CTX=16K` 解码约 **`16.1–16.5 tok/s`**（受 L4 300 GB/s 显存带宽约束）。
- **后训练显存账本（冻结 1.8B 视觉塔，仅训 27.8B 语言层 QLoRA）**：
  - **4-bit 量化权重**：$27.8\text{B} \times 0.55 \approx 15.3\text{ GB}$；但 **202K 大词表 Embedding 层**在 16-bit 下单一项就占约 **2.5 GB**！
  - **关键省显存技巧（Unsloth 原生支持）**：开启 **`offload_embedding = True`** 将 `embed_tokens` 卸载到 CPU 内存，仅按需传输当前 batch 涉及的词向量，直接省出 ~2.5 GB VRAM。
  - **选卡结论（200 点预算精打细算）**：
    - **Colab L4 (24GB)**：开启 `load_in_4bit=True` + `offload_embedding=True` + `gradient_checkpointing="unsloth"` + `batch_size=1` 后，可勉强跑通**短序列（1K~2K）SFT 冒烟**，也是后续 **`llama-server` 推理和 `rsi eval` 的性价比主力**；
    - **Colab A100 (40GB / 80GB)**：跑**长序列（4K~16K）多轮工具轨迹 SFT、Step-DPO 和 GRPO** 时必须用 A100，避免 L4 反复 OOM 浪费点数。

### 2.3 LoRA / QLoRA 速查与 OOM 排查 5 步
- **LoRA**：冻结原权重 $W$，并联低秩矩阵 $A(d \times r), B(r \times d)$，前向变为 $h = Wx + \frac{\alpha}{r}(BA)x$；训完可无损合并（Merge）回原权重，推理零额外延迟。
- **QLoRA**：4-bit NF4 压缩冻结基座 + BF16 高精度训练 LoRA 补丁 + 8-bit / Paged 优化器。
- **最常调 3 个参数**：`r`（推荐 `16` 起步）、`lora_alpha`（常设 `r` 或 `2*r`）、`target_modules`（Attention `q/k/v/o_proj` + MLP `gate/up/down_proj` 全挂）。
- **OOM 排查 5 步**：① `batch_size` 降到 `1`，加大 `gradient_accumulation_steps` → ② 缩短 `max_seq_length` → ③ 确认开启 `use_gradient_checkpointing="unsloth"` 与 `offload_embedding=True` → ④ 使用 `optim="adamw_8bit"` → ⑤ 下调 LoRA `r`（`32 → 16 → 8`）。

---

## 3. 网安后训练与双飞轮 SFT 数据规范

### 为什么不能直接灌“CVE 百科问答”？
1. **Muse Glimmer 特性要求保留推理过程**：Unsloth 官方调优建议明确指出，Muse Glimmer 高度依赖结构化多步 reasoning 与 tool-call 轨迹；如果 SFT 数据只有干巴巴的一句结论，反而会**打坏它原本的 Agent 推理能力**。
2. **漏洞挖掘的真实壁垒在“证据链”**：白盒看的是 **Source（外部输入）→ Transform/Sanitize（净化/校验）→ Sink（危险操作）** 的代码路径验证；黑盒看的是 **接口状态机、权限边界与异常响应对比**；CTF 看的是 **假设 → 脚本验证 → 回溯修正**。
3. **防灾难性遗忘（来自 `RSI_BLUEPRINT.md` 红线）**：正式训练（U07–U08）必须按比例混配通用代码与纯推理样本，并在 `cmd/rsi` 的 Holdout 中保留 2–3 条无工具纯推理哨兵题，确保模型变懂网安的同时不会变笨。

### U01 种子数据三轨结构规范（全部基于合法授权/防御审计语境）
在 `01-llm-training/u01/data/raw.jsonl` 中，每条样本统一采用 ChatML `messages` 格式，并包含 `<think>...</think>` 推理过程 + 结构化结论：

1. **白盒代码审计（`[白盒审计]`）**：
   - 输入：代码片段（Python / Go / JS / Java 等）+ 审计目标。
   - 输出：`<think>` 中逐行追踪输入源、校验缺失与触发条件 → 明确 **CWE 类别、风险根因、受影响行/函数、本地单测验证思路、安全修复代码**。
2. **黑盒 Web / API 逻辑排查（`[黑盒逻辑]`）**：
   - 输入：授权靶场或脱敏接口抓包/行为描述（如对象 ID、鉴权头、状态流转）。
   - 输出：`<think>` 中梳理业务状态机与信任边界假设 → 给出 **合规验证检查项（最小无害观测法）、风险评级与服务端修复方案**。
3. **CTF 推理与脚本分析（`[CTF 推理]`）**：
   - 输入：教学型 CTF 题目描述、逆向片段或编码/密码学逻辑。
   - 输出：`<think>` 中拆解约束条件与数学/逻辑逆推步骤 → 给出 **Python 验证脚本与核心知识点总结**。

---

## 3.2 开源网安数据集选型与避坑清单（HF 精选子集冷启动）

### 先分清：哪些能力值得写进权重，哪些交给外部工具/RAG？
- **非常值得微调进权重**：白盒 Source-to-Sink 污点与鉴权审计、安全工具编排（解析冗长输出并规划下一步）、规则/报告结构化输出（Nuclei/Sigma/修复补丁）、校准“过度拒答”。
- **绝不硬塞进权重**：海量冷门 CVE 编号、具体历史 PoC 细节（LoRA 死背极易幻觉且漏洞库天天更新，应放外部知识库 / `SKILL.md` / 工具检索）。

### Hugging Face 开源网安数据集避坑表
| 数据集 | 定位与推荐用法 | 避坑红线 |
| :--- | :--- | :--- |
| **`trendmicro-ailab/Primus-Reasoning` / `Primus-Instruct`** | **U02 冷启动主料**（精选抽 2k~5k 条） | 体系化高且带深度安全推理链，最贴合 `Muse-Glimmer-1.5-30B` 的多步思考风格 |
| **`CyberNative/Code_Vulnerability_Security_DPO`** | **DPO 阶段辅助料**（~4.6k 偏好对） | 侧重“安全代码 vs 漏洞代码”生成偏好，能提升代码安全敏感度与修复质量，但缺少多步工具调用轨迹，需与 `pagent` 真实轨迹混用 |
| **`Voidreaper2026/cybersec-master-dataset`** | **仅抽 `causal_reasoning` / 工具与规则子集** | 含大量 NVD/OSV/Exploit-DB 百科条目，**严禁全量硬灌**（避免死背 CVE 产生幻觉） |
| **`AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1`** | **慎用（必须强过滤拒答）** | 含较强安全对齐拒答模板；**直接喂给 `Muse-Glimmer-1.5-30B-Uncensored` 会把去审查模型重新训回“过度拒答”！** |
| **`CTF-Dojo`（执行反馈框架思路）** | **Phase 3（RLVR / GRPO）** | 依赖沙箱执行回显与 Flag 校验，是最干净的强化学习提分来源 |

> **首轮冷启动黄金配比（U02）**：`Primus-Reasoning` 精选子集 + 本单元标准 `<think>` 审计样本 + **~20% 通用代码/逻辑推理数据**（防遗忘），总量控制在 **2,000~5,000 条高纯度样本**即可先跑出清晰增益。

---

## 3.3 作战主副线、GitHub Skill 与靶场分工（老师定调）

1. **方向定调：白盒为主线（70%） + 本地靶场/CTF 为副线（30%）→ 黑盒第二波切入**
   - **主线 · 白盒代码审计与 N-day 变体挖掘**：与本地 `pagent`（`rg` + `read_file` + `exec` 单测）天生绝配；GitHub 公开 CVE 修复前后的 commit diff 就是零标注成本的天然 Ground Truth，离开源/SRC 赏金最近。
   - **副线 · 本地靶场与 CTF**：提供确定性 Flag/断言，是测试工具编排能力和跑 GRPO（RLVR）最干净的“练兵场与验钞机”。
   - **第二波 · 黑盒 Web/API 逻辑漏洞**：等白盒与 CTF 把 30B 推理和工具调用训稳后，再联动已有的 `chrome-devtools-mcp` 专攻越权/IDOR/竞态，避开冷启动期 WAF/脏环境的高噪陷阱。
2. **GitHub 网安 Skill 集成原则**：善用 GitHub 开源白盒/黑盒网安 Skill 做原料，但**绝不原封不动全量堆进 `pagent`**；必须按 `RSI_BLUEPRINT` 蒸馏成 **400–600 token 的事实地图 + 排查 SOP**，并经 `cmd/rsi` 实测验证有效才保留。
3. **靶场绝不放 Colab，全部跑在本地 Mac（0 点）**：Colab 缺乏完整 Docker daemon 且按小时扣点；**本地 Mac（Docker / OrbStack）跑靶场 + `pagent`**，**Colab GPU 只干两件事**：L4 跑 `llama-server` 推理服务、A100 跑后训练，用完立刻 `colab stop`。

> **下一步衔接**：等你真正读完本笔记、跑完显存估算与数据脚本，并把 `U01` 的 4 个 `- [ ]` 全部勾成 `- [x]` 后，我们才会解锁并生成 `U02` 的 `Muse-Glimmer-1.5-30B-Uncensored` Unsloth QLoRA 训练脚本。
