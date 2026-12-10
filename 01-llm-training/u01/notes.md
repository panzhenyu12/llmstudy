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
