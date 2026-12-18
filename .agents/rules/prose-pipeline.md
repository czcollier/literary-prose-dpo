# Literary Prose v3 Pipeline Rules

- **Source of truth:** `notebooks/train_literary_prose_gemma2.ipynb` owns harvesting, SFT, DPO, merge, and GGUF export unless the user explicitly extracts a script.
- **No tense mutation:** Keep `detect_pov_and_tense` read-only; do not reintroduce `lemminflect` or forced present-tense rewrites on human excerpts.
- **Upstream scrubbing:** Ensure `scrub_entities` runs on source `prose` before Gemini harvesting and on output `chosen`/`rejected` fields.
- **Schema fidelity:** Preserve `RewriteDPOPair` field descriptions and return `author`, `pov`, and `tense` alongside `prompt`, `chosen`, and `rejected`.
- **DPO reference integrity:** Stage 2 DPO must use a merged BF16 SFT reference checkpoint (not `ref_model=None` defaulting to the base model) with a fresh LoRA adapter.
