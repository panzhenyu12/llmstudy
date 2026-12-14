# U01 知识点笔记：LLM 训练全景图、显存账本与 SFT 数据规范

> 对应单元：`U01 · 训练全景图、显存账本与数据准备`（预计 2 小时 · 本地 Mac 0 点数）

---

## 1. LLM 训练四阶段全景图

现代大模型的训练并不是“把数据喂进去就完事”，而是分阶段解决不同问题：

| 阶段 | 核心目标 | 数据格式 | 核心算法/Loss | 典型算力 | 你什么时候用 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Pretrain（预训练）** | 学世界知识、语言规律、代码/逻辑基础 | 海量无标注纯文本（TB 级） | Next-Token Prediction（交叉熵 Cross-Entropy） | 数百~数千卡 GPU | 个人几乎不从零训，只做极小模型理解原理 |
| **SFT（监督微调）** | 学指令遵循、特定任务风格、固定输出格式 | `messages` 对话对（几百~几万条高质量样本） | 只对 `assistant` 回复算 Cross-Entropy Loss | **单卡 L4 (24GB) + QLoRA 即可** | **最常用！** 改风格、固定 JSON/Prompt 格式、注入领域技能 |
| **DPO（直接偏好优化）** | 拉大“好回答”与“坏回答”的概率差距，减少套话/幻觉 | 三元组 `(prompt, chosen, rejected)` | 对比损失（隐式奖励 + KL 约束 `beta`） | 单卡 L4 (24GB) + LoRA | SFT 之后输出仍不稳定、容易啰嗦或偶尔跑偏 |
| **GRPO（组相对策略优化）** | 针对可自动验证的任务，用强化学习激发推理/规则遵守能力 | 只需 `prompt` + **Reward Function（代码判分）** | 同一个 prompt 采样 $G$ 个回答，组内算相对优势更新策略 | 单卡 L4 (24GB) + Unsloth/TRL | 数学/代码/严格格式约束等**可写规则验分**的任务 |

### 四种数据格式长什么样？

- **SFT（ChatML / OpenAI messages 格式，推荐，Unsloth/TRL 原生支持）**：
  ```json
  {
    "messages": [
      {"role": "system", "content": "你是一个专业的 AI 视频生成提示词专家..."},
      {"role": "user", "content": "雨夜赛博朋克街头，一名穿风衣的女孩撑伞回眸"},
      {"role": "assistant", "content": "Medium close-up, slow tracking shot moving forward through a rain-soaked cyberpunk alley at night..."}
    ]
  }
  ```
- **DPO（偏好对）**：
  ```json
  {
    "prompt": "雨夜赛博朋克街头，一名穿风衣的女孩撑伞回眸",
    "chosen": "Medium close-up, slow tracking shot... (画面+运镜+光影具体)",
    "rejected": "A girl in cyberpunk street with umbrella, very cool, 4k, masterpiece (堆砌空洞标签)"
  }
  ```
- **GRPO（Prompt + 奖励函数）**：
  - 数据集里甚至**不需要标准答案文本**，只要输入 `prompt`，训练时由模型自己生成 $G$ 条候选回答（比如 $G=4$ 或 $8$），再用你写的 Python 规则函数打分（例如：是否纯英文 +0.5、是否包含景别/运镜词 +0.5、字数是否在 40–90 词 +0.5）。

---

## 1.5 现在经常说的「RL（强化学习）」到底是什么？常见概念速查

### 一句话讲透：Pretrain / SFT / RL 的本质区别
- **Pretrain（预训练）**：死记硬背全网语料，学会“接话”和世界知识（**会说人话**）。
- **SFT（监督微调）**：老师手把手给标准答案，学生照抄模仿（**学会按格式答题**）。
  - **局限**：SFT 只会死模仿“标准答案”，**不知道什么是“错的”或“更好的”**；遇到没见过的复杂题容易照猫画虎乱蒙。
- **RL（强化学习）**：**不给标准答案，只给“评分标准（Reward）”**。让模型自己多试几种解法（探索），答得好就加分（强化这条生成路径的概率），答得差就扣分（压低这条路径的概率）——模型因此能**自己摸索出超越人类示范的推理套路**（比如 DeepSeek-R1 的长思考链 CoT、自我反思与验算）。

### 大模型 RL 圈最高频的 10 个概念

| 概念 | 大白话解释 | 工程中怎么对应 |
| :--- | :--- | :--- |
| **Policy（策略模型 $\pi_\theta$）** | 就是正在被训练的 **LLM 本身**。输入 prompt，输出一串 token 的概率分布就是“策略”。 | 你在训练脚本里加载并更新 LoRA 权重的那个模型。 |
| **Reference Model（参考模型 $\pi_{\text{ref}}$）** | 训练开始前冻结下来的**原始模型快照**，用来当“锚点”。 | 防止模型为了骗高分把原本的语言能力训崩。 |
| **Reward（奖励）** | 给模型整条回答打的“分数”（标量，比如 `+1.0` 或 `-0.5`）。 | 可以来自奖励模型（RM），也可以来自一段 Python 规则/单元测试代码。 |
| **RLHF（基于人类反馈的强化学习）** | 早期 ChatGPT 路线：先收集人类偏好，训一个**奖励模型（RM）**当裁判，再用 **PPO** 训 LLM。 | 链条长、显存吃紧（要同时装 4 个模型：Policy / Ref / RM / Critic），个人较少直接跑完整版。 |
| **RLVR（基于可验证奖励的强化学习）** | **当前最火路线（DeepSeek-R1 / o1 核心）**：放弃容易被钻空子的神经网络裁判，改用**客观可验证的规则**打分（数学答案对不对、代码单测过不过、JSON 合法不合法）。 | **个人单卡最友好！** 只要你能写出 Python 判分函数，就能在 Colab L4 上用 GRPO 跑起来。 |
| **PPO（近端策略优化）** | 经典 RL 算法，除了 Policy 还要额外训一个 **Critic（价值网络）** 来估计“每一步大概能拿多少分”，并且限制每次更新幅度别太大（Clip）。 | 显存开销大，工程调参重。 |
| **DPO（直接偏好优化）** | **“免 RL 循环的离线对齐”**：不用在线采样生成，直接拿现成的 `(chosen, rejected)` 成对数据算对比 Loss。 | 稳定、省显存、好上手；但只能学静态数据里的偏好，探索能力不如在线 RL。 |
| **GRPO（组相对策略优化）** | DeepSeek 提出的轻量在线 RL：**砍掉 Critic 模型**！同一个 prompt 让模型一口气生成 $G$ 个回答，按组内平均分算每个回答的**相对优势（Advantage）**——高于组均值的强化，低于组均值的压低。 | 显存省了一大截，是目前 `TRL` / `Unsloth` 做 RLVR 的默认首选（我们 `U05` 实战这个）。 |
| **KL Penalty（KL 散度惩罚 $\beta$）** | 拴在模型脖子上的“狗绳”：衡量当前 Policy 偏离 Reference Model 有多远，偏太远就扣分。 | 超参 `beta`：`beta` 太大模型学不动，`beta` 太小模型容易胡言乱语或复读。 |
| **Reward Hacking（奖励黑客 / 钻空子）** | 模型发现“骗分捷径”而不是真变强——比如奖励函数偏爱长回答，模型就开始疯狂水字数；或者输出一堆讨好裁判的废话。 | 写 Reward Function 时要组合多个维度（格式 + 正确性 + 长度/语言约束）并抽查生成日志。 |

### 顺带一提：为什么现在常把 RL 和「推理模型（Reasoning / CoT）」绑定？
当用 **RLVR + GRPO** 训数学、代码、逻辑题时，只要只看最终答案对不对、不限制中间思考过程，模型会自发学会把 `<think>...</think>` 写长——出现**拆解步骤、假设检验、发现算错后自我回溯（Aha moment）**等行为。这就是所谓的 **Test-Time Compute（测试时算力缩放）**：推理时多想一会儿，换取更高的准确率。

---

## 2. 7B 模型显存账本（为什么 Colab L4 需要 QLoRA？）

训练时 GPU 显存主要由 **4 大块** 组成：

$$\text{Total VRAM} \approx \text{Weights} + \text{Gradients} + \text{Optimizer States} + \text{Activations}$$

以 **7B（70 亿参数）** 模型、使用标准 **AdamW 优化器** 为例：

### 方案 A：BF16/FP16 混合精度全量微调（Full Fine-Tuning）
- **模型权重（BF16，2 字节/参数）**：$7\text{B} \times 2 \approx 14\text{ GB}$
- **梯度（BF16，2 字节/参数）**：$7\text{B} \times 2 \approx 14\text{ GB}$
- **AdamW 优化器状态（FP32 主权重 4B + 一阶动量 4B + 二阶动量 4B = 12 字节/参数）**：$7\text{B} \times 12 \approx 84\text{ GB}$
- **激活值（Activations，取决于 batch size 和序列长度）**：约 $8\sim20\text{ GB}$
- **总计**：**~120 GB+** → 连单张 A100 80GB 都会 OOM！

### 方案 B：BF16 LoRA（冻结基座，仅训低秩适配器，假设可训参数 ~1%）
- **冻结基座权重（BF16）**：$\approx 14\text{ GB}$
- **LoRA 参数 + 梯度 + 优化器（仅 70M 参数）**：$\approx 1.1\text{ GB}$
- **激活值（开启 Gradient Checkpointing）**：$\approx 3\sim6\text{ GB}$
- **总计**：**~18–21 GB** → Colab L4 (24GB) 刚好贴边，序列一长就容易 OOM。

### 方案 C：QLoRA（4-bit NF4 量化基座 + BF16 LoRA + 8-bit AdamW + Gradient Checkpointing）
- **4-bit 量化基座（~0.55 字节/参数）**：$7\text{B} \times 0.55 \approx 3.9\text{ GB}$
- **LoRA 参数 + 梯度 + 优化器**：$\approx 0.8\text{ GB}$
- **激活值（Unsloth 优化后）**：$\approx 2\sim5\text{ GB}$
- **CUDA 上下文与框架开销**：$\approx 1.5\text{ GB}$
- **总计**：**~8–11 GB** → **Colab L4 (24GB) 非常宽裕，甚至 T4 (16GB) 也能跑！**

### 实战遇到 OOM（显存爆了）的 5 步排查顺序
1. 调小 `per_device_train_batch_size`（例如降到 `1` 或 `2`），同时调大 `gradient_accumulation_steps` 保持等效总 batch size 不变。
2. 缩短 `max_seq_length`（激活值显存随序列长度近乎线性/二次增长，SFT 短任务设 `1024` 往往够用）。
3. 确认开启 `gradient_checkpointing=True`（用 ~20% 计算时间换 60%+ 激活值显存）。
4. 使用 `optim="adamw_8bit"`（bitsandbytes 8-bit 优化器）。
5. 降低 LoRA rank `r`（如 `32 → 16 → 8`）。

---

## 2.5 LoRA 与 QLoRA 原理速查

- **LoRA（Low-Rank Adaptation，低秩适配）**：
  - 冻结原权重 $W$，在旁边并联两个极小的低秩矩阵 $A$（$d \times r$）和 $B$（$r \times d$），前向传播变为 $h = Wx + \frac{\alpha}{r}(BA)x$。
  - 当 $r = 16$ 时，可训练参数不到原来的 **1%**，省掉绝大部分梯度和优化器显存；训完后可将 $\frac{\alpha}{r}BA$ **合并（Merge）** 回 $W$，推理零额外延迟。
- **QLoRA（Quantized LoRA）** = **4-bit 量化基座 + LoRA**：
  - 把冻结的原权重 $W$ 用 **4-bit NF4** 压缩存进显存（7B 从 ~14 GB 降到 ~4 GB），计算时临时反量化成 BF16，旁边的 LoRA 补丁 $A, B$ 仍以高精度训练；配合 **Double Quantization**（双重量化）和 **Paged Optimizers**（分页优化器防峰值 OOM），让 7B/8B 在 Colab L4/T4 上也能轻松微调。
- **工程最常调 3 个参数**：
  - `r`（Rank 秩）：常见 `8 / 16 / 32`，SFT 新手从 **`16`** 起步。
  - `lora_alpha`：缩放系数，常设为 `r` 或 `2*r`（倍率 $\alpha / r$）。
  - `target_modules`：推荐 Attention（`q/k/v/o_proj`）+ MLP（`gate/up/down_proj`）全挂。

---

## 3. 本项目的垂直微调场景：视频生成英文运镜 Prompt 改写助手

为什么选这个任务？
1. **效果肉眼可见**：微调前小模型常输出中英夹杂或空洞标签（`4k, masterpiece, best quality`）；微调后能稳定输出包含 **景别 + 运镜 + 主体动作 + 光影氛围 + 质感** 的一段流畅英文描述（Wan 2.1 / LTX-Video / CogVideoX 最吃这一套）。
2. **三合一闭环复用**：
   - `U02`–`U03`：在 Colab L4 上微调 → 导出 GGUF 回到你本地 `llama.cpp` 运行；
   - `U12`–`U14`：直接用它给视频生成模型写高质量英文 Prompt；
   - `U17`–`U19`：接入你的分镜 Agent，全自动出片！

### 高质量视频 Prompt 的 5 要素模板
> `[景别与构图] + [镜头运动] + [主体与具体动作] + [环境与光影细节] + [视觉风格与氛围]`

示例：
- **输入（中文）**：`清晨雾气弥漫的竹林里，一位白衣剑客缓缓拔剑，露水从竹叶滑落`
- **输出（英文）**：`Medium wide shot, slow dolly-in through a misty bamboo forest at dawn. A swordsman in flowing white robes slowly draws a gleaming steel blade from its scabbard as morning dew slides off green bamboo leaves. Soft golden shafts of early sunlight pierce through the dense fog, cinematic wuxia film aesthetic, natural motion, shallow depth of field.`
