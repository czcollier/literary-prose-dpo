# Gemma-2-9B Literary Prose Rewrite & De-Slopper (`v3`)

An author-conditioned, original-tense fine-tuning and preference-alignment pipeline for [`google/gemma-2-9b`](https://huggingface.co/google/gemma-2-9b) that rewrites clichéd, bloated AI drafts (`[AI DRAFT]`) into dense, periodic literary prose (`[REWRITTEN PROSE]`).

Built around classic narrative corpora from [Standard Ebooks](https://standardebooks.org/), read-only linguistic metadata extraction via `spaCy`, a two-stage QLoRA + DPO training workflow, and `llama.cpp` GGUF exports for local inference.

## Related Artifacts & Hub Repositories

- **PEFT Adapter & Model Card:** `czcollier/gemma-2-9b-literary-prose-dpo`
- **Quantized GGUF Binaries (`Q4_K_M`, `Q8_0`):** `czcollier/gemma-2-9b-literary-prose-dpo-GGUF`
- **Dataset Repository:** `czcollier/literary-prose-dpo-pairs`
- **Colab Notebook:** `train_literary_prose_gemma2.ipynb`

## Why Build a Literary De-Slopper?

Modern instruction-tuned and RLHF-aligned language models are strong at high-level structure—plotting, continuity, and exposition—but tend to collapse into a uniform "assistant" voice at the sentence level, even when prompted for literary fiction. That register ("AI slop") shows up as repeatable stylistic habits:

- **Abstract summarizing & stock tropes:** Phrases like *"a testament to"*, *"palpable tension"*, *"quiet resolve"*, *"steeped in"*, *"poignant reminder"*, and unearned thematic wrap-ups at the end of paragraphs.
- **Rhythmic monotony:** Symmetrical "rule-of-three" adjective lists, weak copulas (*was*, *felt*, *seemed*), and flat clause structures instead of periodic subordination, appositives, and tactile momentum.
- **Lexical flattening:** Preference tuning toward helpful, safe chat responses compresses vocabulary toward high-frequency generalities, stripping away concrete, low-Zipf nouns and sensory verbs.

Prompting alone ("avoid clichés", "write like Virginia Woolf") is brittle: negative instructions are weak against post-training priors, and chat-aligned models either overcorrect into purple pastiche or drift back to assistant cadence within a few sentences.

A dedicated **de-slopper** built on a pretrained base model addresses this directly:

1. **No assistant prior to fight:** Fine-tuning directly from the base `google/gemma-2-9b` checkpoint avoids unlearning chat-RLHF habits.
2. **Contrastive suppression via DPO:** Masked SFT teaches authentic clause architecture and sensory diction from public-domain masters, while DPO explicitly lowers the probability of matched AI-slop rewrites (`rejected`) relative to human prose (`chosen`).
3. **Decoupled drafting and prose polish:** Separating content/beat generation (`[AI DRAFT]`) from surface stylistic realization (`[REWRITTEN PROSE]`) lets writers draft with any model or rough outline, then run a fast, controllable, locally hosted 9B GGUF pass to tighten syntax and restore concrete texture.

## Why Rewrite / De-Slopper (v3)?

Earlier iterations (`v1`/`v2`) framed the task as scene-spine-to-prose composition and forced present-tense conjugation across human excerpts. That created two failure modes:

1. **Spine bloat & ambiguity:** Short outlines behaved like checklists or drifted into generic summaries.
2. **Morphological corruption & style muddying:** Rewriting authors into a single forced tense—and blending unconditioned authors—eroded each writer's syntactic signature.

The `v3` pipeline addresses both:

- **Explicit conditioning headers:** `[STYLE: <Author> | POV: <1st Person|3rd Person> | TENSE: <Past|Present>]`
- **Read-only POV & tense detection:** `spaCy` classifies natural POV and tense outside quotation marks without mutating source verbs.
- **Upstream entity scrubbing:** Character names and courtesy titles are normalized prior to harvesting and on output fields (`chosen`, `rejected`).
- **Two-stage alignment hygiene:** Stage 1 (masked SFT) is merged into native `BF16` before Stage 2 (DPO) so the reference model matches the SFT checkpoint rather than falling back to the base model.

## Dataset Record Format

Each JSONL row contains `prompt`, `chosen`, `rejected`, `author`, `pov`, and `tense`:

```text
[STYLE: Virginia Woolf | POV: 3rd Person | TENSE: Past]
[AI DRAFT]
<Clichéd, over-explained, or flat draft text>

[REWRITTEN PROSE]
<Target literary rewrite>
```

## Corpus & Quota Allocation

Passages are harvested from Standard Ebooks repositories using largest-remainder (Hamilton-Hare) quota allocation, syntactic robustness checks (`is_grammatically_robust`), and low-Zipf lexical anchors (`extract_rare_anchors`). Default `v3` weights target `TOTAL_EXAMPLES = 1000` across:

- **F. Scott Fitzgerald** (*The Great Gatsby*)
- **Ernest Hemingway** (*The Sun Also Rises*, *A Farewell to Arms*)
- **Virginia Woolf** (*To the Lighthouse*, *Mrs. Dalloway*)
- **Joseph Conrad** (*Nostromo*, *The Secret Agent*)
- **Herman Melville** (*Moby-Dick*, *Typee*)
- **Henry James** (*The Portrait of a Lady*, *The Ambassadors*)
- **James Joyce** (*Dubliners*)

## Repository Layout

```text
literary-prose-v3/
├── README.md
├── PROJECT.md
├── .agents/
│   ├── rules/prose-pipeline.md
│   └── skills/eval-deslopper/SKILL.md
├── notebooks/train_literary_prose_gemma2.ipynb
├── scripts/
│   ├── harvest_v3.py
│   ├── train_sft_dpo_v3.py
│   └── benchmark_fewshot.py
└── prompts/woolf_fewshot_rewrite.md
```

## Quickstart (Transformers + PEFT)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "google/gemma-2-9b"
ADAPTER_ID = "czcollier/gemma-2-9b-literary-prose-dpo"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="eager",
)
model = PeftModel.from_pretrained(base_model, ADAPTER_ID)
model.eval()

prompt = (
    "[STYLE: Virginia Woolf | POV: 3rd Person | TENSE: Past]\n"
    "[AI DRAFT]\n"
    "The house was dark and empty for a long time, and dust gathered on the furniture.\n\n"
    "[REWRITTEN PROSE]\n"
)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(
        **inputs,
        max_new_tokens=180,
        temperature=0.68,
        min_p=0.08,
        repetition_penalty=1.15,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

## Evaluation & Baselines

- **Few-shot frontier baseline:** `prompts/woolf_fewshot_rewrite.md` pairs identical `[STYLE | POV | TENSE]` headers with excerpts from *To the Lighthouse*, *Mrs. Dalloway*, and *The Waves* for controlled comparisons against frontier models.
- **Automated checks:** Syntactic subordination depth, lexical anchor retention, anti-slop regex penalties, POV/tense drift, delimiter compliance, and blind A/B judging.
- **Multi-adapter exploration:** Separate per-author LoRA adapters can also be composed at inference time via PEFT `add_weighted_adapter` when interactive style sliders are preferred over single-checkpoint conditioning.

## Limitations & License

- **Base model terms:** Usage is subject to the Gemma license and terms for `google/gemma-2-9b`; accept access on Hugging Face before downloading weights.
- **Public-domain source texts:** Harvested literary excerpts originate from public-domain editions, while synthetic `ai_draft` and `rejected` pairs are LLM-generated and should be audited before downstream commercial use.
