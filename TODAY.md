# 今日学习计划（2026-12-10）

- **当前单元**：`U01 · 训练全景图、显存账本与数据准备`
- **进度状态**：进行中（已完成 0/4 项 · 总进度 0/20 单元）
- **预计耗时**：~2 小时
- **今日算力**：本地 Mac（**0 点**，今天不开 Colab GPU）
- **Colab 点数余额**：200 / 200 点

---

## 本单元配套资料

- 知识点与显存公式：[01-llm-training/u01/notes.md](./01-llm-training/u01/notes.md)
- 显存计算脚本：[01-llm-training/u01/vram_calc.py](./01-llm-training/u01/vram_calc.py)
- SFT 数据校验/切分脚本：[01-llm-training/u01/prepare_sft_data.py](./01-llm-training/u01/prepare_sft_data.py)

---

## 今日 2 小时实操步骤

### Step 1（0:00 – 0:30）读懂 LLM 训练四阶段
- [ ] 通读 [notes.md](./01-llm-training/u01/notes.md) 第 1 节，重点分清 **Pretrain / SFT / DPO / GRPO** 各自输入什么数据、算什么 Loss/奖励、分别适合解决什么问题。
- **自检问题**（能口头答出来就算过关）：
  1. 为什么 SFT 的数据只要几百条就能生效，而 Pretrain 需要海量文本？
  2. DPO 和 GRPO 的数据准备成本差别在哪里？

### Step 2（0:30 – 1:00）动手算清显存账本
- [ ] 阅读 [notes.md](./01-llm-training/u01/notes.md) 第 2 节，然后在终端运行显存估算脚本，对比 7B / 8B / 14B 在不同配置下的显存变化：
  ```bash
  cd /Users/modao/work/llm/llmstudy
  python3 01-llm-training/u01/vram_calc.py --params 7 --batch-size 2 --seq-len 1024
  python3 01-llm-training/u01/vram_calc.py --params 7 --batch-size 2 --seq-len 4096 --no-gc
  python3 01-llm-training/u01/vram_calc.py --params 14 --batch-size 1 --seq-len 1024
  ```
- **观察重点**：看看关掉 `--no-gc`（梯度检查点）和拉长 `--seq-len 4096` 时，激活值显存是怎么暴涨的。

### Step 3（1:00 – 1:20）跑通 SFT 种子数据格式
- [ ] 确认你的微调任务（默认推荐：**视频生成英文运镜 Prompt 改写助手**，后面视频生成和 Agent 阶段可直接复用）。
- [ ] 运行脚本生成 10 条标准 ChatML 种子样本，打开看看数据结构：
  ```bash
  python3 01-llm-training/u01/prepare_sft_data.py --init-seed
  head -n 2 01-llm-training/u01/data/raw.jsonl
  ```

### Step 4（1:20 – 2:00）扩充到 200~300 条并完成校验切分
- [ ] 基于 `raw.jsonl` 的风格，扩充到 **200~300 条**覆盖不同场景（人物特写、风景航拍、动物、美食、科幻、古风、微距、慢动作、延时等）的中→英视频 Prompt 数据（你可以直接让我帮你写脚本批量生成 + 人工抽查质量）。
- [ ] 运行校验、去重与 Train/Val 切分：
  ```bash
  python3 01-llm-training/u01/prepare_sft_data.py --input 01-llm-training/u01/data/raw.jsonl
  ```
- **验收标准**：成功产出 `01-llm-training/u01/data/sft_train.jsonl` 与 `sft_val.jsonl`，准备明天 `U02` 直接喂给 Colab L4 + Unsloth！

---

## 打卡与顺延说明

- 做完哪一项，直接在 [ROADMAP.md](./ROADMAP.md) 或本文件里把 `- [ ]` 改成 `- [x]`。
- **没做完也没关系**：下个工作日早上 9:00 定时任务会自动把未勾选的子项顺延到明天，全部打勾后自动推进到 `U02 · 用 Unsloth 跑通 7B/8B 模型 QLoRA SFT`。
