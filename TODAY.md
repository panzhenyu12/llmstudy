# 今日学习计划（2026-12-14 · 顺延）

- **当前单元**：`U01 · 训练全景图、显存账本与数据准备`
- **进度状态**：进行中（已完成 0/4 项 · 总进度 0/20 单元）
- **预计耗时**：≤ 2 小时（顺延未完成子项，不堆新任务）
- **今日算力**：本地 Mac（**0 点**，今天不开 Colab GPU）
- **Colab 点数余额**：195.78 / 200 点

> **接续提示**：周一接续！`U01` 的笔记（含 1.5 节 RL 速查）、显存计算脚本和 10 条种子数据（`raw.jsonl` 10 条、`sft_train.jsonl` 9 条、`sft_val.jsonl` 1 条）都已就绪。今天先用 1 小时快速复核并勾掉前 3 项，再把后半段重点留给 **Step 4（将数据集扩充到 200~300 条并校验切分）**。

---

## 本单元配套资料

- 知识点与显存公式：[01-llm-training/u01/notes.md](./01-llm-training/u01/notes.md)
- 显存计算脚本：[01-llm-training/u01/vram_calc.py](./01-llm-training/u01/vram_calc.py)
- SFT 数据校验/切分脚本：[01-llm-training/u01/prepare_sft_data.py](./01-llm-training/u01/prepare_sft_data.py)

---

## 今日 2 小时实操步骤（U01 顺延）

### Step 1（0:00 – 0:25）梳理/复核 LLM 训练四阶段
- [ ] 通读 [notes.md](./01-llm-training/u01/notes.md) 第 1 节与第 1.5 节，分清 **Pretrain / SFT / DPO / GRPO** 各自输入什么数据、算什么 Loss/奖励、分别适合解决什么问题。
- **自检问题**（能口头答出来就算过关）：
  1. 为什么 SFT 的数据只要几百条就能生效，而 Pretrain 需要海量文本？
  2. DPO 和 GRPO（RLVR）的数据准备成本与显存开销差别在哪里？

### Step 2（0:25 – 0:45）手算与脚本验证 7B 显存账本
- [ ] 阅读 [notes.md](./01-llm-training/u01/notes.md) 第 2 节，运行显存估算脚本，对比全量微调 vs LoRA vs QLoRA（参数 + 梯度 + 优化器 + 激活）的显存变化：
  ```bash
  cd /Users/modao/work/llm/llmstudy
  python3 01-llm-training/u01/vram_calc.py --params 7 --batch-size 2 --seq-len 1024
  python3 01-llm-training/u01/vram_calc.py --params 7 --batch-size 2 --seq-len 4096 --no-gc
  python3 01-llm-training/u01/vram_calc.py --params 14 --batch-size 1 --seq-len 1024
  ```
- **观察重点**：关闭梯度检查点（`--no-gc`）和拉长序列（`--seq-len 4096`）时，激活值显存为何会暴涨。

### Step 3（0:45 – 1:00）确认微调场景与种子数据格式
- [ ] 选定垂直微调小场景（推荐：**视频生成英文运镜 Prompt 改写助手**，方便第 4 阶段复用）。
- [ ] 检查当前已生成的 10 条 ChatML 种子样本结构：
  ```bash
  head -n 2 01-llm-training/u01/data/raw.jsonl
  wc -l 01-llm-training/u01/data/*.jsonl
  ```

### Step 4（1:00 – 2:00）扩充到 200~300 条并完成校验切分
- [ ] 基于 `01-llm-training/u01/data/raw.jsonl` 的格式，扩充到 **200~300 条**（目标 200~500 条），覆盖人物特写、风景航拍、动物、美食、科幻、古风、微距、慢动作、延时等不同运镜与光影场景（需要的话可直接让我帮你写批量生成/扩充脚本）。
- [ ] 运行去重、格式校验与 Train/Val 切分：
  ```bash
  python3 01-llm-training/u01/prepare_sft_data.py --input 01-llm-training/u01/data/raw.jsonl
  ```
- **验收标准**：本地产出 200+ 条规模、可直接喂给 Unsloth/TRL 的 `01-llm-training/u01/data/sft_train.jsonl` 与 `sft_val.jsonl`。

---

## 打卡与顺延说明

- 每完成一项，记得在 [ROADMAP.md](./ROADMAP.md) 或本文件里把 `- [ ]` 改成 `- [x]`（下次会自动同步回 `ROADMAP.md`）。
- **全部勾选后**：下个工作日早上 9:00 会自动把 `U01` 标记为 `done`，并推进到 `U02 · 用 Unsloth 跑通 7B/8B 模型 QLoRA SFT`。
