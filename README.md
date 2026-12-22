# llmstudy

工作日 2 小时单元制 AI 网安后训练与双飞轮 RSI 实战仓库（`Muse-Glimmer-1.5-30B-Uncensored` 后训练 · `pagent` + `RSI` · 白盒 / 黑盒 / CTF / 授权漏洞赏金 · Colab 200 点预算管理）。

## 目录结构

- [ROADMAP.md](./ROADMAP.md)：总学习路线（`U01`–`U16`）与 Colab 200 点数账本
- [TODAY.md](./TODAY.md)：当日 2 小时行动清单（工作日早上 9:00 自动顺延；当前单元未全部勾选前绝不生成后续单元内容）
- [`00-colab-setup/`](./00-colab-setup/README.md)：Colab CLI 安装、显存/200 点选型、Google Drive + `llama.cpp` L4 部署、SSH WebUI 隧道手册与 [models.md](./00-colab-setup/models.md)
- `01-llm-training/`：LLM 训练全景笔记、30B 显存账本、网安 SFT / Step-DPO / GRPO 数据与训练脚本
- `02-agent/`：独立子仓库 `pagent`（Go 轻量级 Agent + HITL + Chrome DevTools MCP + `cmd/rsi` 双飞轮演化引擎，已在 `.gitignore` 中排除）

## 工作流约定

- **未勾选不推进**：完成当前单元所有 `- [ ]` 子项并勾选 `- [x]` 后，再生成下一单元学习资料。
- **本地优先（0 点）**：写代码、洗数据、搭本地靶场与调 `pagent`/`rsi` 全在 Mac 完成。
- **按需开卡（零空转）**：推理/评测优先 Colab L4，30B 长序列 SFT/DPO/GRPO 切 A100，跑完立即 `colab stop` 并记账。
- **合规与卫生**：仅在本地靶场、CTF、授权开源审计与合法 Bug Bounty/SRC 范围内测试；`.gitignore` 排除模型权重、大数据集与敏感凭证。
