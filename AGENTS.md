# llmstudy Project Rules

## Learning Cadence & Progress Tracking
- Follow the **2-hour unit model** (`U01`–`U16`) defined in `ROADMAP.md`, not rigid calendar dates.
- **Target domain & base model**: Post-training **`Muse-Glimmer-1.5-30B-Uncensored`** with cybersecurity knowledge and integrating it with **`02-agent/pagent` + `cmd/rsi`** for white-box auditing, black-box Web/API logic testing, CTF, and authorized bug bounty workflows.
- **Strict gate — carry-over first, zero pre-generation**:
  - When generating or updating `TODAY.md`, first sync any `[x]` checkmarks between `TODAY.md` and `ROADMAP.md`.
  - **If the active `in_progress` unit still has ANY unchecked `- [ ]` items**, carry over only the remaining items into `TODAY.md` and **NEVER generate notes, scripts, or tasks for subsequent units (`U(n+1)`+)**.
  - Only generate the next unit's study materials after the user has ticked all `- [x]` items in the current unit.

## Authorized Security Scope
- Keep all security testing, CTF practice, and trajectory collection strictly within local labs, CTF platforms, authorized open-source code auditing, and explicitly authorized Bug Bounty / SRC scopes.
- Enforce scope allowlists and HITL approvals in `pagent` for all active or side-effect operations.

## Colab 200-CU Budget & CLI Discipline
- **Local-first (0 CU)**: Keep code authoring, data cleaning, prompt/Skill drafting, local target labs, and `pagent` / `rsi` development on the local Mac.
- **Right-size GPUs**: Use `L4` (24GB) for `Muse-Glimmer-1.5-30B-Uncensored` `IQ4_XS` GGUF inference (`llama-server`), `rsi eval`, and lightweight short-seq checks; reserve `A100` (40/80GB) for 30B long-context QLoRA SFT, Step-DPO, and GRPO runs.
- **Zero idle burn**: Prefer `colab --public-api new -s <name> --gpu L4` (when default `/tun/m/assign` hits 503) or `colab run`, and always run `colab stop -s <name>` immediately after finishing and update the CU ledger in `ROADMAP.md`.
- **Execution environment notes (macOS)**:
  - `colab` CLI writes to `~/.config/colab-cli/colab.log` and accesses OAuth keyring/network.
  - `git push` to GitHub uses macOS Keychain (`osxkeychain`).

## Repository Hygiene
- Keep all study artifacts inside `/Users/modao/work/llm/llmstudy` (never initialize git in the parent `/Users/modao/work/llm` directory containing large local `.gguf` files).
- Never commit model weights, checkpoints, or private target data/credentials (`.gguf`, `.safetensors`, `.pt`, `.ckpt`, `.mp4`, `.env`). Commit only notes, scripts, configs, and small sanitized seed datasets.
