# llmstudy Project Rules

## Learning Cadence & Progress Tracking
- Follow the **2-hour unit model** (`U01`–`U20`) defined in `ROADMAP.md`, not rigid calendar dates.
- **Carry-over first**: When generating or updating `TODAY.md`, if the current `in_progress` unit still has unchecked `- [ ]` items, carry over only the remaining items without piling on the next unit. Sync any `[x]` checkmarks between `TODAY.md` and `ROADMAP.md`.

## Colab 200-CU Budget & CLI Discipline
- **Local-first (0 CU)**: Keep code authoring, data cleaning, prompt drafting, and Agent/MCP development on the local Mac.
- **Right-size GPUs**: Default to `L4` (24GB) for 7B/8B QLoRA, DPO/GRPO, and light video inference; reserve `A100` for large video models or video LoRA runs.
- **Zero idle burn**: Prefer `colab run --gpu L4 <script.py>` (auto-cleanup) or `colab ssh -s <name> --gpu L4 --rm`. Whenever `colab new` is used, always run `colab stop -s <name>` immediately after finishing and update the CU ledger in `ROADMAP.md`.
- **Execution environment notes (macOS)**:
  - `colab` CLI writes to `~/.config/colab-cli/colab.log` and accesses OAuth keyring/network, so `colab` commands require running outside the standard sandbox.
  - `git push` to GitHub uses macOS Keychain (`osxkeychain`); keep `git add`/`commit` sandboxed and run only `git push` outside the sandbox if Keychain is blocked.

## Repository Hygiene
- Keep all study artifacts inside `/Users/modao/work/llm/llmstudy` (never initialize git in the parent `/Users/modao/work/llm` directory containing large local `.gguf` files).
- Never commit model weights, checkpoints, or rendered videos (`.gguf`, `.safetensors`, `.pt`, `.ckpt`, `.mp4`). Commit only notes, scripts, configs, and small seed datasets.
