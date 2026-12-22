---
name: llmstudy-unit-prep
description: >-
  Generate or carry over a 2-hour weekday AI security post-training & Agent RSI
  study unit in /Users/modao/work/llm/llmstudy (Muse-Glimmer-1.5-30B-Uncensored,
  LLM training, pagent, RSI, authorized white-box/black-box/CTF) with structured
  notes, runnable local scripts, and updated ROADMAP.md / TODAY.md progress. Use
  when the user asks to generate today's study plan, prepare materials for a
  unit (U01–U16), or advance to the next study unit.
---

# llmstudy Unit Prep

Prepare an actionable, self-contained 2-hour study package for the active unit in `/Users/modao/work/llm/llmstudy`.

## Steps

1. **Sync progress (Strict Gate — No Pre-Generation)**:
   - Read `/Users/modao/work/llm/llmstudy/ROADMAP.md` and `/Users/modao/work/llm/llmstudy/TODAY.md`.
   - Sync any `[x]` checkmarks made in `TODAY.md` back into `ROADMAP.md`.
   - **If the active unit still has ANY unchecked `- [ ]` items**:
     - **Carry over** only those remaining items into `TODAY.md` (do not pile on the next unit).
     - **DO NOT generate notes, scripts, datasets, or folders for any subsequent unit (`U(n+1)`+)**.
   - **Only when ALL items in the active unit are `[x]`**: mark it `done`, mark the next `todo` unit `in_progress`, and generate materials for that new unit.

2. **Generate unit materials** (ONLY for a newly started `in_progress` unit, under `<phase-dir>/<uXX>/`):
   - `notes.md`: Concise concept map/comparison tables, key formulas or architecture diagrams, common pitfalls, and 2–3 oral self-check questions.
   - Runnable helper/prep scripts (Python) for local Mac execution (0 CU) or ready-to-run Colab scripts (for GPU units), kept small and self-contained.
   - Smoke-test any newly created local scripts before presenting them so commands work on the first try.

3. **Update `TODAY.md`**:
   - Include today's date, active unit ID/title, overall progress (`X/16`), target compute (local Mac vs Colab GPU & estimated CU), and remaining Colab CU balance.
   - Break the 2-hour session into 3–4 time-boxed steps (`0:00–2:00`) with exact copy-pasteable commands, links to active unit files, and clear acceptance criteria.
   - End with a brief reminder to tick `- [x]` and record actual Colab CU spent in `ROADMAP.md` (and note that the next unit will only be generated after all items are checked).
