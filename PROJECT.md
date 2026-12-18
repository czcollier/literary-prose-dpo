# Project Brief: Literary Prose Rewrite & De-Slopper (`gemma-2-9b-literary-prose-dpo` v3)

## 1. Project Overview & Background

This project refines a fine-tuned and preference-aligned version of `google/gemma-2-9b` for literary prose style conditioning and "de-slopping." Earlier iterations (v1/v2) trained a QLoRA adapter (rank 16, alpha 32, evaluated/merged in native BF16) to compose prose from scene spines in forced present tense. Following an expert critique, v3 pivots the core task from blank-slate scene composition to **author-conditioned, original-tense prose rewriting** (`[AI DRAFT]` $\rightarrow$ `[REWRITTEN PROSE]`).

The project spans four interconnected workflows:

1. **Harvesting & Normalization Pipeline:** Extracts passages from Standard Ebooks GitHub repositories, scrubs proper character entities, classifies POV/tense via read-only spaCy analysis, and generates high-contrast DPO/SFT pairs using the Gemini API.
2. **Two-Stage Alignment:** Masked SFT warm-up followed by DPO with an explicit merged-BF16 reference checkpoint.
3. **Distribution & Quantization:** Hugging Face Hub hosting for adapters, datasets, and `llama.cpp` GGUF quantizations (`Q4_K_M`, `Q8_0`).
4. **Evaluation & Baselines:** Side-by-side benchmarking against few-shot prompted frontier models, plus exploratory multi-adapter weighting.

---

## 2. Decision History & Critique Resolution

| Area | v1 / v2 Flaw (Critiqued) | v3 Decision |
| --- | --- | --- |
| **Task Formulation** | Scene-spine-to-prose composition; spines became bloated sensory checklists. | **Rewrite / De-slopper mode:** input clichéd AI drafts (`[AI DRAFT]`), target human prose (`[REWRITTEN PROSE]`). |
| **Tense & POV** | Forced present-tense conjugation corrupted human passages and grammar. | **Read-only spaCy classification** (`detect_pov_and_tense`) preserves original author tense/POV without mutation. |
| **Style Conditioning** | Unconditioned author blending produced a muddy stylistic centroid. | Explicit conditioning header: `[STYLE: Author | POV: ... | TENSE: ...]`. |
| **Entity Scrubbing** | Deferred as a post-hoc script over old JSONL files. | Applied upstream (`scrub_entities`) prior to Gemini harvesting and on output fields (`chosen`, `rejected`). |
| **DPO Reference Bug** | `ref_model=None` with PEFT adapter caused reference/policy mismatch; LR $4\times 10^{-7}$ was too low. | Merge SFT into native BF16 first, pass explicit reference model, raise DPO LR to $5\times 10^{-6}$ with a fresh LoRA adapter. |
| **Author Quotas** | Long-tail books with tiny allocations (e.g., 20 pairs) risked under-specification. | Rebalance quotas toward stronger per-author representation (dropping thin slices or consolidating). |
| **Alternative Mixing** | Single-adapter conditioning only. | Track per-author LoRA adapters + PEFT `add_weighted_adapter` as a secondary inference-time option. |

---

## 3. Target Architecture

### 3.1 Data Pipeline (Single-Pass v3 Harvest)

1. **Quota & Repo Allocation:** Computes integer sample counts per Standard Ebooks repository via largest-remainder (Hamilton-Hare) allocation from `AUTHOR_PERCENTAGES` and `TOTAL_EXAMPLES`.
2. **Syntactic Filtering & Anchoring:** Clones shallow repos, extracts 40–180 word (or stitched/windowed) non-dialogue passages passing `is_grammatically_robust` (spaCy finite root verb + subject threshold), and extracts low-Zipf lexical anchors (`extract_rare_anchors`).
3. **Upstream Scrubbing & Metadata:** Runs `scrub_entities` on source prose; runs read-only `detect_pov_and_tense` outside quotation marks.
4. **Gemini Harvesting (`process_candidate`):** Uses structured output (`RewriteDPOPair`) to synthesize `ai_draft` (LLM slop), preserve/scrub `chosen` (master prose), and generate a worse `rejected` variant. Emits `prompt`, `chosen`, `rejected`, `author`, `pov`, and `tense`.
5. **Cleanup Note:** The legacy standalone "Strip proper nouns" normalization cell is superseded by upstream scrubbing and should be archived rather than run on v3 output.

### 3.2 Training & Alignment

* **Base Model:** `google/gemma-2-9b` (`attn_implementation="eager"`).
* **QLoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, all attention + MLP linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
* **Stage 1 (SFT):** Mask prompt tokens up to the rewrite delimiter (`-100` labels) so loss applies only to target prose.
* **Stage 2 (DPO):** Explicitly materialize merged BF16 SFT checkpoint as the reference model before contrastive optimization.

### 3.3 Inference & Evaluation

* **Primary Path:** Merged/quantized GGUF (`Q4_K_M` for throughput, `Q8_0` for fidelity) using `[STYLE ...]` + `[AI DRAFT]` $\rightarrow$ `[REWRITTEN PROSE]`.
* **Comparison Baseline:** Few-shot frontier model prompt with diverse Virginia Woolf exemplars (*To the Lighthouse*, *Mrs. Dalloway*, *The Waves*) under identical conditioning tags.
* **Benchmark Metrics:** Syntactic subordination depth, Zipf/anchor retention, Anti-Slop regex penalty, POV/tense drift rate, format compliance, and blind A/B judge scores.

---

## 4. Record Schema & Prompt Contract

```text
[STYLE: <Author> | POV: <1st Person|3rd Person> | TENSE: <Past|Present>]
[AI DRAFT]
<Clichéd, over-explained, or flat draft text>

[REWRITTEN PROSE]
<Target literary rewrite>

```

JSONL keys: `prompt`, `chosen`, `rejected`, `author`, `pov`, `tense`.

---

## 5. Artifacts & External Repositories

| Artifact / Repo | Role | Status / Notes |
| --- | --- | --- |
| `train_literary_prose_gemma2.ipynb` | Colab training, merge, GGUF export, and SxS notebook | Contains v2 cells; needs v3 data-prep & DPO ref fixes |
| `czcollier/literary-prose-dpo-pairs` | Hugging Face dataset repository | Published; target for v3 rewrite JSONL updates |
| `czcollier/gemma-2-9b-literary-prose-dpo` | Hugging Face PEFT adapter + model card repo | Published (v2 baseline); align card/tags for v3 |
| `czcollier/gemma-2-9b-literary-prose-dpo-GGUF` | Hugging Face GGUF repo (`Q4_K_M`, `Q8_0`) | Published (v2 baseline); re-export after v3 merge |
| `generated_prose_*.json` | Hyperparameter sweep outputs | Archived evaluation artifacts |

---

## 6. Suggested Antigravity Workspace Layout & Artifacts

```text
literary-prose-v3/
├── PROJECT.md                        # This brief & decision log
├── .agents/
│   ├── rules/
│   │   └── prose-pipeline.md         # Invariants: no tense mutation, explicit DPO ref, entity scrubbing
│   └── skills/
│       └── eval-deslopper/SKILL.md   # Anti-Slop regex, spaCy POV/tense checker, A/B harness
├── notebooks/
│   └── train_literary_prose_gemma2.ipynb
├── scripts/
│   ├── harvest_v3.py                 # Modularized cells 1–3 (settings, helpers, async runner)
│   ├── train_sft_dpo_v3.py           # Stage 1 masked SFT + BF16 merge + Stage 2 DPO
│   └── benchmark_fewshot.py          # Held-out Woolf/multi-author harness vs. frontier models
└── prompts/
    └── woolf_fewshot_rewrite.md      # Baseline few-shot rewrite prompt

```

---

## 7. Open Work Items & Verification Gates

1. **Code Audit Before Harvest:** Confirm `process_candidate` in the active notebook scrubs `prose`, `chosen`, and `rejected`, preserves `RewriteDPOPair` field descriptions, and returns `author`, `pov`, and `tense`—and remove the unused `c = 0` variable in `detect_pov_and_tense`.
2. **Dataset Smoke Test:** Run a small (e.g., 20–50 row) v3 harvest and inspect `prompt`/`chosen`/`rejected` for leaked names, tense mismatches, and delimiter drift.
3. **Training Gate:** Verify Stage 1 loss masking and confirm Stage 2 `ref_model` loads the merged BF16 SFT weights rather than base `gemma-2-9b`.
4. **Benchmark Gate:** Compare v3 GGUF (`Q8_0` / `Q4_K_M`) against the few-shot frontier baseline on held-out passages before updating Hub model cards.
