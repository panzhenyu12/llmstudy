---
name: llmstudy-unit-prep
description: >-
  Generate or carry over a 2-hour weekday AI engineering study unit in
  /Users/modao/work/llm/llmstudy (LLM training, Agent, video generation, or
  capstone) with structured notes, runnable local scripts, and updated
  ROADMAP.md / TODAY.md progress. Use when the user asks to generate today's
  study plan, prepare materials for a unit (U01–U20), or advance to the next
  study unit.
---

# llmstudy Unit Prep

Prepare an actionable, self-contained 2-hour study package for the active unit in `/Users/modao/work/llm/llmstudy`.

## Steps

1. **Sync progress**:
   - Read `/Users/modao/work/llm/llmstudy/ROADMAP.md` and `/Users/modao/work/llm/llmstudy/TODAY.md`.
   - Sync any `[x]` checkmarks made in `TODAY.md` back into `ROADMAP.md`.
   - If the active unit still has unchecked `- [ ]` items, **carry over** only those remaining items into `TODAY.md` (do not pile on the next unit).
   - If all items in the active unit are `[x]`, mark it `done`, mark the next `todo` unit `in_progress`, and prepare that new unit.

2. **Generate unit materials** (for a newly started unit, under `<phase-dir>/<uXX>/`):
   - `notes.md`: Concise concept map/comparison tables, key formulas or architecture diagrams, common pitfalls, and 2–3 oral self-check questions.
   - Runnable helper/prep scripts (Python) for local Mac execution (0 CU) or ready-to-run Colab scripts (for GPU units), kept small and self-contained.
   - Smoke-test any newly created local scripts before presenting them so commands work on the first try.

3. **Update `TODAY.md`**:
   - Include today's date, active unit ID/title, overall progress (`X/20`), target compute (local Mac vs Colab GPU & estimated CU), and remaining Colab CU balance.
   - Break the 2-hour session into 3–4 time-boxed steps (`0:00–2:00`) with exact copy-pasteable commands, links to generated files, and clear acceptance criteria.
   - End with a brief reminder to tick `- [x]` and record actual Colab CU spent in `ROADMAP.md`.
