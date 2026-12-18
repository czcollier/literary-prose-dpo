---
name: eval-deslopper
description: Audit literary rewrite JSONL rows and compare Gemma-2-9b outputs against few-shot baselines for anti-slop violations, POV/tense drift, and delimiter compliance.
---

# Eval Deslopper

1. Verify every JSONL record has non-empty `prompt`, `chosen`, `rejected`, `author`, `pov`, and `tense`.
2. Check that `prompt` contains `[STYLE: ... | POV: ... | TENSE: ...]`, `[AI DRAFT]`, and `[REWRITTEN PROSE]`.
3. Run `scrub_entities` / name checks to confirm proper character names are not leaking into `chosen` or `rejected`.
4. Run `detect_pov_and_tense` on generated prose and compare against the header's `POV` and `TENSE`.
5. Flag AI-slop markers (`a testament to`, `palpable`, `quiet resolve`, `steeped in`, rule-of-three adjective lists) and missing terminal punctuation.
