# AI 网安后训练与双飞轮 RSI 实战路线（2 小时单元制 · 严格按勾选推进）

> **核心终局目标**
> 基于 **`Muse-Glimmer-1.5-30B-Uncensored`**（已部署验证的 30B 去审查主力模型），采取 **「HF 精选子集冷启动 + 本地 Mac 靶场（0 点） + 白盒为主线（70%）/ CTF 为副线（30%）→ 黑盒逻辑第二波切入」** 战略，系统掌握 **LLM 训练全貌（Pretrain / SFT / DPO / GRPO）**，结合本地 **[`pagent` + `cmd/rsi`](./02-agent/pagent/docs/RSI_BLUEPRINT.md)** 双飞轮与蒸馏后的 GitHub 网安 Skills，落地授权代码审计、CTF 与合法漏洞赏金（SRC / Bug Bounty）闭环。
>
> **合规与执行铁律**
> - **严格授权边界**：所有测试与轨迹采集仅限本地靶场、CTF 平台、明确授权的开源代码审计及合法 Bug Bounty / SRC 范围内资产；高危操作强制经过 `pagent` Scope 白名单与 HITL 审批门禁。
> - **2 小时单元制 · 未勾选绝不推进**：每个单元设计为 **~2 小时**；**只要当前单元仍有未勾选的 `- [ ]` 项，就只顺延当前单元，绝不提前生成下一单元的学习笔记、脚本或任务**。
> - **自动同步**：每个工作日早上 9:00（Asia/Shanghai）读取本文件与 [TODAY.md](./TODAY.md)，同步已勾选的 `- [x]`；全部勾选后才将当前单元标为 `done` 并生成下一单元材料。

---

## Colab 200 点数账本

- **总预算**：200 点
- **已消耗**：11.82 点
- **剩余预算**：188.18 点

| 阶段 | 预算点数 | 实耗点数 | 推荐算力 |
| :--- | :---: | :---: | :--- |
| 阶段一：AI 训练全貌与网安后训练底座（U01–U04） | 35 | 0 | 本地 Mac + Colab L4 / A100 |
| 阶段二：`pagent` 网安武装与双飞轮数据工厂（U05–U08） | 25 | 0 | 本地 Mac + Colab A100 |
| 阶段三：RLVR / GRPO 推理强化与 RSI 演化（U09–U12） | 75 | 0 | 本地 Mac + Colab A100 / L4 |
| 阶段四：白盒 / 黑盒 / CTF 实战与赏金闭环（U13–U16） | 28 | 0 | 本地 Mac + Colab L4 |
| 机动缓冲（前期模型选型探索 / OOM / 重跑） | 37 | 11.82 | — |

> **省点铁律**：写代码、洗数据、调 `pagent` 与靶场环境全在本地 Mac（0 点）；Colab 开卡前先确认费率，优先 `colab --public-api new`（或 `colab run`），**跑完立刻 `colab stop` 并回填实耗点数**。

---

## 阶段一：AI 训练全貌与网安后训练底座（U01–U04 · 预算 ~35 点）

### U01 · AI 训练全景图、30B 显存账本与网安 SFT 数据规范
- **环境**：本地 Mac（0 点） | **状态**：`in_progress`
- [ ] 通读 AI 训练四阶段（Pretrain / SFT / DPO / GRPO）与 RL 十大核心概念，能口头说清为什么网安能力必须靠“推理 + 工具验证轨迹”而不是死背 CVE 文本
- [ ] 用显存估算脚本对比 **7B vs `Muse-Glimmer-1.5-30B-Uncensored`（27.8B LM + 202K 词表）** 的全量 / LoRA / QLoRA（含 `offload_embedding`）显存账本，明确 L4 (24GB) 与 A100 (40/80GB) 的边界
- [ ] 检查网安 SFT 种子格式（覆盖白盒审计、黑盒 Web/API 逻辑分析、CTF 推理链三类授权场景），理解“保留思考过程（Reasoning Trace）”对 Muse Glimmer 的关键意义
- [ ] 本地跑通 `prepare_sft_data.py` 校验与切分脚本，并至少亲手补充 10~20 条高质量网安审计/CTF 样本进入 `raw.jsonl`（验收：生成干净的 `sft_train.jsonl` 与 `sft_val.jsonl`）
- **验收标准**：建立完整的 LLM 训练心智模型，产出可直接喂给 Unsloth/TRL 的网安 SFT 种子训练集与验证集。

### U02 · `Muse-Glimmer-1.5-30B-Uncensored` HF 精选子集 QLoRA SFT 冷启动
- **环境**：Colab L4 / A100（~15 点） | **状态**：`todo`
- [ ] 在本地抽取并清洗冷启动数据集（2k~5k 条高纯度：`trendmicro-ailab/Primus-Reasoning` 精选子集 + U01 审计格式样本 + ~20% 通用代码推理防遗忘数据；**剔除拒答模板，避免把去审查模型重新训回过度拒答**）
- [ ] 本地备好 Unsloth QLoRA 训练脚本（4-bit 动态量化 + `offload_embedding=True` + 冻结视觉塔，仅微调语言层 Attention/MLP）
- [ ] 在 Colab 上跑通 1~3 epoch 首通实验，监控 `train_loss` / `eval_loss` 与峰值显存，对比微调前后 5 道审计题差异并保存 LoRA adapter 到 Google Drive
- [ ] 跑完立即 `colab stop` 并记录实耗点数
- **验收标准**：跑通 `Muse-Glimmer-1.5-30B-Uncensored` 端到端冷启动 QLoRA 微调，Drive 留存可用 LoRA adapter。

### U03 · LoRA 合并、GGUF 量化导出与 `pagent` 接入闭环
- **环境**：Colab L4/A100（~10 点） + 本地 Mac | **状态**：`todo`
- [ ] 将 U02 的 LoRA adapter 合并/挂载并导出 `IQ4_XS`（或 `Q4_K_M`）GGUF，在 Colab L4 上通过 `llama-server`（18080 端口 + SSH 隧道）拉起 OpenAI-compatible 推理服务
- [ ] 配置 `02-agent/pagent` 连接该 `Muse-Glimmer-1.5-30B-Uncensored` 推理端点，验证多轮工具调用、Thinking 输出与流式响应
- [ ] 对比微调版与原版在 10 道白盒/黑盒/CTF 基础题上的工具调用成功率、速度与分析质量
- **验收标准**：打通“Colab 训练 → GGUF 部署 → `pagent` 驱动调用”完整闭环。

### U04 · 本地 Mac 靶场底座（0 点）与 `eval/sec-*` 冻结基准线
- **环境**：本地 Mac（Docker / OrbStack 跑靶场，绝不在 Colab 挂靶场） + Colab L4 推理（~10 点） | **状态**：`todo`
- [ ] 在本地 Mac Docker/OrbStack 搭好合法靶场（OWASP Juice Shop / DVWA）并准备精选开源漏洞修复前代码快照（以 GitHub CVE 修复 commit diff 作为免费 Ground Truth）
- [ ] 复用 `02-agent/pagent` 的 `cmd/rsi` 评测框架，构建首批冻结网安评测集 `eval/sec-bench`（**白盒 70% + CTF/靶场 30%** 为主，加 2 道无工具纯推理哨兵题）
- [ ] 跑通 `rsi smoke` 与 `rsi baseline`，测出原版与 U02 冷启动版 `Muse-Glimmer-1.5-30B-Uncensored` 的真实通过率、Token 成本与 Top 3 失败模式
- **验收标准**：拥有不可篡改的 `eval/sec-bench` 冻结题库与基线成绩单，后续一切优化用数据说话。

---

## 阶段二：`pagent` 网安武装与双飞轮数据工厂（U05–U08 · 预算 ~25 点）

### U05 · 授权范围护栏（Scope Guard）与 GitHub 网安 Skills 蒸馏接入
- **环境**：本地 Mac（0 点） | **状态**：`todo`
- [ ] 为 `pagent` 网安工作流设计强制 **Scope 白名单校验**（仅允许访问声明的本地靶场/授权域名/本地源码目录，越界直接 Fail-Closed 拦截）并保留高危命令 HITL 审批
- [ ] 挑选 GitHub 优质白盒/黑盒网安 Skill 作为原料，按 `RSI_BLUEPRINT` 蒸馏压缩为 **400–600 token 的精简 `SKILL.md`**（事实地图 + 排查 SOP，绝不原样堆砌），并用 `cmd/rsi` 验证正向增益
- [ ] 接入/验证核心工具链：白盒主线（`rg` / `semgrep` / `git diff` / 单测复现）、CTF 副线（Python 沙箱 / 逆向工具）、黑盒预备（已有 `mcp.chrome.json` Chrome DevTools MCP）
- **验收标准**：`pagent` 能在严格授权边界内自主完成多步白盒代码审计与本地靶场取证。

### U06 · 白盒审计轨迹采集与 Step-DPO 偏好对构建
- **环境**：本地 Mac（0 点） | **状态**：`todo`
- [ ] 从公开 GHSA / OSV / 开源项目历史安全修复提交中筛选 20~30 个代表性漏洞样本（SQLi / SSRF / 越权 / 路径穿越 / 反序列化 / 竞态等），构建隔离源码快照
- [ ] 用 `pagent` 执行白盒审计并沉淀不可变 JSONL Trace，借助离线策展标注 `curated_positive`（含完整工具调用与根因定位）
- [ ] 从“误报/漏报/盲猜 → 补读源码验证 → 正确定位”的分叉轨迹中提取首批 **Step-DPO** 偏好对 `(prompt/prefix, chosen, rejected)`
- **验收标准**：产出可复用的白盒轨迹导出脚本与首批高质量 SFT + Step-DPO 矿池。

### U07 · 本地靶场 / CTF 轨迹采集与 DPO 混配（接 `Code_Vulnerability_Security_DPO`）
- **环境**：本地 Mac（0 点） | **状态**：`todo`
- [ ] 在本地 Docker 靶场与公开合法 CTF 题目上跑通 `pagent` 实战解题，采集端到端验证通过轨迹（副线 30%）
- [ ] 将 `pagent` 真实 Step-DPO 分叉对与 HF `CyberNative/Code_Vulnerability_Security_DPO` 精选子集整合，清洗冗余脚手架噪音，并混配 ~20% 通用代码/推理样本防灾难性遗忘
- [ ] 校验最终 v1 后训练数据集分布（白盒 70% / CTF 靶场 30% + 通用防遗忘占比与序列长度分布）
- **验收标准**：产出可直接上 A100 的网安后训练数据集 `sec_sft_v1.jsonl` 与 `sec_dpo_v1.jsonl`。

### U08 · 网安定向外科手术 SFT + Step-DPO 联合后训练（v1）
- **环境**：Colab A100（~25 点） | **状态**：`todo`
- [ ] 在 Colab A100 上对 `Muse-Glimmer-1.5-30B-Uncensored` 执行正式版长上下文 QLoRA SFT（覆盖完整多轮工具轨迹）
- [ ] 基于 SFT checkpoint 衔接 `TRL DPOTrainer` 跑通小规模 Step-DPO 偏好对齐，观察 `rewards/margins` 与 `rewards/accuracies`
- [ ] 导出 `muse-1.5-30b-sec-v1` 并在冻结 `eval/sec-bench` 上与 U04 基线做同题对比
- **验收标准**：v1 模型在冻结网安评测集上相对基线有可量化提升，且纯推理哨兵题不退化。

---

## 阶段三：RLVR / GRPO 推理强化与 RSI 演化（U09–U12 · 预算 ~75 点）

### U09 · 确定性安全 Reward 函数与沙箱判分器设计
- **环境**：本地 Mac（0 点） | **状态**：`todo`
- [ ] 针对三类可客观验证的任务编写确定性 Python Reward Function：CTF Flag 校验、本地靶场 PoC 触发断言（HTTP/单测结果）、白盒漏洞文件+行号+CWE+根因结构化判分
- [ ] 设计复合奖励防 Reward Hacking（正确性主分 + 结构/格式分 + 推理规范分 + 误报惩罚）
- [ ] 在本地用历史 Trace 离线回放校验判分器准确性，确保零误判/漏判
- **验收标准**：产出可在训练循环中高速稳定执行的确定性安全 Reward 模块。

### U10 · GRPO（RLVR）强化网安多步推理实战
- **环境**：Colab A100（~35 点） | **状态**：`todo`
- [ ] 使用 Unsloth / TRL GRPO 模板接入 U09 的安全 Reward 函数，在 A100 上对 `muse-1.5-30b-sec-v1` 跑通定向 RLVR 训练
- [ ] 监控每步 reward 均值、组内方差、KL 散度与生成长度变化，防止模型坍缩或套话刷分
- [ ] 保存 GRPO checkpoint，抽测推理链路对比 SFT/DPO 与 GRPO 在复杂多步漏洞分析上的差异
- **验收标准**：在真实安全可验证任务上跑通 GRPO 并观察到 reward 曲线与解题推理质量提升。

### U11 · Harness RSI 自动演化与 SIM 跨代重验
- **环境**：本地 Mac + Colab L4（~20 点） | **状态**：`todo`
- [ ] 将后训练模型接入 `cmd/rsi`，围绕当前 Top 失败模式运行隔离 worktree 的 Harness/Skill 演化实验（`rsi lint` + 双层审查 + 配对筛选）
- [ ] 执行 **SIM 跨代消融重验**：测试哪些旧安全 Skill 已被模型权重内化，自动卸载冗余提示词以节省 Token、释放上下文窗口
- [ ] 记录模型权重 + Harness 协同后的整体通过率与单题成本变化
- **验收标准**：完成“飞轮二反哺飞轮一”闭环，拿到精简后更高性价比的网安 Harness。

### U12 · v2 迭代后训练与全量回归健康审计
- **环境**：Colab A100（~20 点） | **状态**：`todo`
- [ ] 聚合 U08–U11 暴露的新高价值失败轨迹与 `/learn` 策展样本，构建 v2 增量数据集
- [ ] 跑通 `muse-1.5-30b-sec-v2` 迭代训练与量化导出
- [ ] 在独立 Holdout 集（含白盒/黑盒/CTF 新题 + 无工具纯推理哨兵题）做全量盲测审计，确认达到实战上线标准
- **验收标准**：稳定可用的 `muse-1.5-30b-sec-v2` + 版本化网安 `pagent` Harness。

---

## 阶段四：白盒 / 黑盒 / CTF 实战与赏金闭环（U13–U16 · 预算 ~28 点）

### U13 · 白盒 N-day 变体挖掘（Variant Analysis）流水线
- **环境**：本地 Mac + Colab L4（~8 点） | **状态**：`todo`
- [ ] 搭建“公开 CVE 根因抽象 → `SKILL.md` 检测模式 → `pagent` 批量扫描授权开源仓库/插件/SDK”的半自动白盒变体审计流水线
- [ ] 加入自动去重、可达性二次复核与最小复现单测/PoC 验证，把误报率压到人工可快速审核水平
- [ ] 对 2~3 个有赏金或公开致谢机制的开源项目完成一轮真实白盒审计演练
- **验收标准**：跑通高信噪比白盒审计流程，能稳定筛出可复现的代码级缺陷候选。

### U14 · 黑盒逻辑漏洞与 Chrome MCP 协同审计
- **环境**：本地 Mac + Colab L4（~8 点） | **状态**：`todo`
- [ ] 结合 `pagent` + `chrome-devtools-mcp`，构建面向授权 Bug Bounty / SRC 范围的半自动黑盒状态机审计工作流（聚焦扫描器难检出的 IDOR / 越权 / 业务竞态 / SSRF / OAuth 误配）
- [ ] 强制绑定目标 Scope 清单与低频请求节流，所有写操作/敏感请求保持 HITL 人工确认
- [ ] 在真实授权赏金项目或高仿真靶场上完成端到端黑盒逻辑审计实战
- **验收标准**：形成“人工定方向与把关 + Agent 并发梳理接口与状态机”的高效人机协同模式。

### U15 · CTF 实战刷题与高质量漏洞报告自动化
- **环境**：本地 Mac + Colab L4（~8 点） | **状态**：`todo`
- [ ] 在合法 CTF 平台实战检验 `pagent` + `muse-1.5-30b-sec-v2`，持续用 `/learn` 回收高价值解题轨迹反哺数据湖
- [ ] 封装标准化漏洞报告生成 Skill（自动汇总受影响组件、精确复现步骤、脱敏证据、CVSS 影响评估与修复建议），大幅缩短提交审核周期
- [ ] 建立个人漏洞挖掘看板（目标范围、提交状态、有效率、拒收原因复盘）
- **验收标准**：打通“发现 → 复现验证 → 专业报告输出 → `/learn` 沉淀”的完整变现工作流。

### U16 · 200 点复盘、资产归档与持续变现迭代
- **环境**：本地 Mac + 可选 Colab（~4 点） | **状态**：`todo`
- [ ] 复盘全部 200 点 Colab 算力投入产出比（L4 vs A100、SFT vs DPO vs GRPO 各自边际收益）
- [ ] 整理脱敏后的训练脚本、网安评测基准、Skills 与部署手册归档
- [ ] 规划下一周期进化：按实战有效漏洞反馈扩充专项变体库，或平滑迁移至下一代更强开源基座模型
- **验收标准**：沉淀一套可持续自我迭代、低成本运行的个人 AI 网安审计与赏金作战系统。
