# 今日学习计划（2026-12-22 · 新目标 U01）

- **当前单元**：`U01 · AI 训练全景图、30B 显存账本与网安 SFT 数据规范`
- **进度状态**：进行中（已完成 0/4 项 · 总进度 0/16 单元）
- **目标主线**：基于 **`Muse-Glimmer-1.5-30B-Uncensored`** 后训练网安知识，配合本地 `pagent` + `cmd/rsi` 双飞轮，落地授权白盒审计、黑盒 Web/API 逻辑测试、CTF 与合法漏洞赏金
- **预计耗时**：≤ 2 小时（**未勾选完当前单元前，绝不生成 `U02` 及后续内容**）
- **今日算力**：本地 Mac（**0 点**，今天不开 Colab GPU）
- **Colab 点数余额**：188.18 / 200 点（当前活跃会话 0 个，费率 `0.00/hr`）

> **接续提示**：路线图与 `U01` 配套材料已全面切换为网安后训练主线，依然先打牢 **AI 训练全貌 + 30B 显存账本 + 网安推理链数据规范**。等你全部学完并把下方 4 项 `- [ ]` 勾成 `- [x]` 后，我们才会生成 `U02`！

---

## 本单元配套资料

- 知识点与 30B 显存公式：[01-llm-training/u01/notes.md](./01-llm-training/u01/notes.md)
- 显存估算脚本（含 `muse30b` 预设）：[01-llm-training/u01/vram_calc.py](./01-llm-training/u01/vram_calc.py)
- 网安 SFT 数据校验/切分脚本：[01-llm-training/u01/prepare_sft_data.py](./01-llm-training/u01/prepare_sft_data.py)

---

## 今日 2 小时实操步骤（U01）

### Step 1（0:00 – 0:30）建立 AI 训练四阶段与 RL 核心心智模型
- [ ] 通读 [notes.md](./01-llm-training/u01/notes.md) 第 1 节与第 1.5 节，理清 **Pretrain / SFT / DPO / GRPO** 与 RL 十大高频概念，重点思考为什么网安后训练必须靠“推理 + 工具验证轨迹”而不是死背 CVE 百科。
- **自检问题**（能口头答出来就算过关）：
  1. SFT、Step-DPO 和 GRPO（RLVR）在网安场景下分别解决什么问题？为什么 CTF 和靶场断言天然适合 RLVR？
  2. 如果不加防遗忘混配和 Holdout 纯推理哨兵题，直接拿少量网安轨迹猛训 30B 会出什么问题？

### Step 2（0:30 – 0:55）对比 7B 与 `Muse-Glimmer-1.5-30B-Uncensored` 显存账本
- [ ] 阅读 [notes.md](./01-llm-training/u01/notes.md) 第 2 节与第 2.5 节，在本地跑脚本对比 7B vs `muse30b`（含 `offload_embedding` 开关与序列长度变化）：
  ```bash
  cd /Users/modao/work/llm/llmstudy
  python3 01-llm-training/u01/vram_calc.py --params 7 --batch-size 2 --seq-len 1024
  python3 01-llm-training/u01/vram_calc.py --preset muse30b --batch-size 1 --seq-len 2048 --offload-embedding
  python3 01-llm-training/u01/vram_calc.py --preset muse30b --batch-size 1 --seq-len 8192 --offload-embedding
  ```
- **观察重点**：为什么 `Muse-Glimmer-1.5-30B-Uncensored` 的 202K 大词表必须开 `offload_embedding`，以及何时该用 L4（24GB）推理/冒烟、何时切 A100（40/80GB）跑长序列训练。

### Step 3（0:55 – 1:15）核对网安三轨 SFT 种子格式与 HF 数据集避坑清单
- [ ] 阅读 [notes.md](./01-llm-training/u01/notes.md) 第 3 节、3.2 节（HF 精选子集冷启动与避坑表）和 3.3 节（白盒主/CTF 副与本地靶场分工），抽查已生成的 10 条网安三轨种子样本：
  ```bash
  head -n 2 01-llm-training/u01/data/raw.jsonl
  wc -l 01-llm-training/u01/data/*.jsonl
  ```

### Step 4（1:15 – 2:00）动手补充 10~20 条网安样本并跑通校验切分
- [ ] 参考 `01-llm-training/u01/data/raw.jsonl` 的格式（必须保留 `<think>...</think>` 推理链 + 类别/根因/验证检查/修复方案），亲手补充 10~20 条你熟悉的白盒代码审计、黑盒逻辑分析或 CTF 教学题样本。
- [ ] 运行校验、去重与 Train/Val 切分：
  ```bash
  python3 01-llm-training/u01/prepare_sft_data.py --input 01-llm-training/u01/data/raw.jsonl
  ```
- **验收标准**：校验全部通过且无格式告警，本地生成干净的 `01-llm-training/u01/data/sft_train.jsonl` 与 `sft_val.jsonl`。

---

## 打卡与严格门禁说明

- 每完成一项，在 [ROADMAP.md](./ROADMAP.md) 或本文件里把 `- [ ]` 改为 `- [x]`。
- **未勾完不推进**：只要 `U01` 还有未勾选的 `- [ ]` 项，下次运行只会顺延剩余子项，**绝不会提前生成 `U02` 的任何笔记或脚本**；4 项全勾完后再解锁 `U02 · Muse-Glimmer-1.5-30B-Uncensored QLoRA SFT 首通`。
