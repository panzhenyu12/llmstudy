# llmstudy

工作日 2 小时单元制 AI 工程实战学习仓库（LLM 训练 · Agent · 视频生成 · 200 点 Colab 预算管理）。

## 目录结构

- [ROADMAP.md](./ROADMAP.md)：总学习路线（`U01`–`U20`）与 Colab 200 点数账本
- [TODAY.md](./TODAY.md)：当日 2 小时行动清单（工作日早上 9:00 自动顺延/推进）
- [`00-colab-setup/`](./00-colab-setup/README.md)：Colab CLI 安装、Antigravity 联动、显存/200 点选型、Google Drive + `llama.cpp` L4 部署与 SSH WebUI 端口隧道完整手册
- `01-llm-training/`：SFT / QLoRA / GGUF / DPO / GRPO 数据与训练脚本
- `02-agent/`：Tool Calling、ReAct 循环、MCP Server、RAG/Memory 与 Eval
- `03-video-gen/`：Diffusers、ComfyUI Workflow、视频加速与 LoRA 微调实验
- `04-capstone/`：三合一综合实战项目（自动化短视频分镜与生成 Agent）

## 工作流约定

- 代码编写、数据清洗与 Agent 调试在本地 Mac 完成（0 点数）。
- GPU 任务通过 `colab` CLI（`colab run` / `colab new` + `colab stop`）按需开卡，跑完立刻释放 Runtime。
- 模型权重、大数据集与导出视频默认由 `.gitignore` 忽略，仅提交代码、笔记、配置文件与小样本。
