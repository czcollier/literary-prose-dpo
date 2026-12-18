#!/usr/bin/env python3
"""Evaluation, dataset auditing, and side-by-side benchmarking harness for v3.

Derived from Cells 13-17 of notebooks/train_literary_prose_gemma2.ipynb,
PROJECT.md §3.3, and .agents/skills/eval-deslopper/SKILL.md:
  - Dataset auditing (--audit-dataset): schema, delimiter contract, entity leak
    detection, read-only POV/tense consistency, anti-slop markers, and terminal
    punctuation.
  - Local Gemma-2-9B generation (merged BF16 or PEFT adapter, optional base SxS)
    with the 5 sampling presets from notebook Cell 17.
  - Few-shot frontier baseline generation (loads prompts/woolf_fewshot_rewrite.md
    if present, otherwise falls back to the built-in Woolf few-shot prompt).
  - Randomized blind A/B judge scoring via Gemini structured output.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

# Support both `python3 scripts/benchmark_fewshot.py` and `python3 -m scripts.benchmark_fewshot`
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from harvest_v3 import (  # noqa: E402
    CANONICAL_ENTITIES,
    COURTESY_TITLE_PATTERN,
    ENTITY_PATTERN,
    MODEL_ID as DEFAULT_GEMINI_MODEL_ID,
    PROMPT_HEADER_RE,
    detect_pov_and_tense,
    extract_rare_anchors,
    find_entity_leaks,
    format_rewrite_prompt,
    load_spacy_model,
    scrub_entities,
)

try:
    from pydantic import BaseModel, Field
except ImportError:  # pragma: no cover - optional runtime dependency
    BaseModel = None  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - optional runtime dependency
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]


# -----------------------------------------------------------------------------
# Presets, Stop Strings, & Anti-Slop Patterns
# -----------------------------------------------------------------------------
BASE_MODEL_ID = "google/gemma-2-9b"

SAMPLING_PRESETS: Dict[str, Dict[str, Any]] = {
    "sd": {"name": "Strict / Declarative", "temperature": 0.45, "min_p": 0.05, "repetition_penalty": 1.15},
    "gp": {"name": "Grounded Periodic",    "temperature": 0.68, "min_p": 0.08, "repetition_penalty": 1.15},
    "em": {"name": "Expansive Modernist",  "temperature": 0.78, "min_p": 0.06, "repetition_penalty": 1.18},
    "bh": {"name": "Bold / High Metaphor", "temperature": 0.88, "min_p": 0.10, "repetition_penalty": 1.20},
    "ur": {"name": "Unrestrained",         "temperature": 0.97, "min_p": 0.10, "repetition_penalty": 1.20},
}

STOP_STRINGS: List[str] = ["[SCENE BEATS]", "[AI DRAFT]", "[STYLE:", "\n\n[", "\n\n-"]

ANTI_SLOP_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("a_testament_to", re.compile(r"\ba testament to\b", re.IGNORECASE)),
    ("palpable", re.compile(r"\bpalpable\b", re.IGNORECASE)),
    ("quiet_resolve", re.compile(r"\bquiet resolve\b", re.IGNORECASE)),
    ("steeped_in", re.compile(r"\bsteeped in\b", re.IGNORECASE)),
    ("poignant_reminder", re.compile(r"\bpoignant reminder\b", re.IGNORECASE)),
    ("little_did_know", re.compile(r"\blittle did (?:he|she|they|i) know\b", re.IGNORECASE)),
    ("thick_with_tension", re.compile(r"\bthick with tension\b", re.IGNORECASE)),
    ("unspoken_understanding", re.compile(r"\bunspoken understanding\b", re.IGNORECASE)),
    ("tapestry_of", re.compile(r"\btapestry of\b", re.IGNORECASE)),
    ("symphony_of", re.compile(r"\bsymphony of\b", re.IGNORECASE)),
    ("rule_of_three", re.compile(r"\b[a-z]+,\s+[a-z]+,\s+and\s+[a-z]+\b", re.IGNORECASE)),
]

SUBORDINATE_DEPS = frozenset({"advcl", "relcl", "ccomp", "acl", "mark"})

DEFAULT_HELDOUT_CASES: List[Dict[str, str]] = [
    {
        "id": "dock_slipway",
        "author": "Joseph Conrad",
        "pov": "3rd Person",
        "tense": "Present",
        "ai_draft": (
            "The sailor stood on the empty, wet dock slipway during a freezing rain at low tide. "
            "With cold, red hands he tries to untie a frozen hemp rope from an iron cleat. "
            "Salt spray hits his face and the air smells strongly of rotting seaweed, creating a "
            "palpable sense of grim determination."
        ),
    },
    {
        "id": "victorian_clerk",
        "author": "Henry James",
        "pov": "3rd Person",
        "tense": "Past",
        "ai_draft": (
            "A middle-aged clerk in a Victorian drawing room folded a damp parchment lease and put "
            "his brass glasses case into his waistcoat pocket. Outside, thick yellow fog pressed "
            "against the window glass. He paused beside the cold fireplace, smelling damp soot and "
            "dry ink on his fingers."
        ),
    },
    {
        "id": "hotel_bar",
        "author": "F. Scott Fitzgerald",
        "pov": "1st Person",
        "tense": "Past",
        "ai_draft": (
            "I walked into the upscale hotel bar in the evening and sat on an empty stool next to "
            "a blonde woman who was reading a book and drinking red wine. Soft chatter and warm "
            "lights filled the cozy, quiet, and inviting room as I turned to speak to her."
        ),
    },
    {
        "id": "woolf_empty_house",
        "author": "Virginia Woolf",
        "pov": "3rd Person",
        "tense": "Past",
        "ai_draft": (
            "The house stayed dark and empty for a long time, and dust slowly gathered on all the "
            "furniture. Little airs drifted through the cracked floorboards and under the doors. "
            "It was a poignant reminder of how time passes and leaves rooms quiet and forgotten."
        ),
    },
]

DEFAULT_FEWSHOT_SYSTEM_PROMPT = """You are a literary prose stylist rewriting flat, clichéd AI drafts into authentic classic prose.
Preserve the exact requested author style, POV, and grammatical tense specified in the `[STYLE: ... | POV: ... | TENSE: ...]` header.
Never add headers, markdown fences, bullet points, or meta-commentary; output only the rewritten prose ending with terminal punctuation.
Eliminate corporate AI clichés ('a testament to', 'palpable', 'quiet resolve', 'steeped in', 'poignant reminder', rule-of-three adjective lists, and unearned moralizing summaries).

Example 1 (Virginia Woolf — 3rd Person, Past):
[STYLE: Virginia Woolf | POV: 3rd Person | TENSE: Past]
[AI DRAFT]
The house was dark and empty after everyone left, and small drafts moved through the rooms touching the curtains and walls. It felt sad and quiet, a testament to how time quietly erases human warmth.

[REWRITTEN PROSE]
So with the lamps all put out, the moon sunk, and a thin rain drumming on the roof a downpouring of immense darkness began. Nothing, it seemed, could survive the flood, the profusion of darkness which, creeping in at keyholes and crevices, stole round window blinds, came into bedrooms, swallowed up here a jug and basin, there a bowl of red and yellow dahlias, there the sharp edges and firm bulk of a chest of drawers.

Example 2 (Virginia Woolf — 3rd Person, Past):
[STYLE: Virginia Woolf | POV: 3rd Person | TENSE: Past]
[AI DRAFT]
Morning arrived over the city streets as traffic started moving and bells rang out loudly. The hostess walked out onto the bright, bustling, and vibrant pavement feeling ready to face the busy day ahead.

[REWRITTEN PROSE]
For having lived in Westminster—how many years now? over twenty,—one feels even in the midst of the traffic, or waking at night, a particular hush, or solemnity; an indescribable pause; a suspense before Big Ben strikes. There! Out it boomed. First a warning, musical; then the hour, irrevocable.

Example 3 (Virginia Woolf — 3rd Person, Past):
[STYLE: Virginia Woolf | POV: 3rd Person | TENSE: Past]
[AI DRAFT]
The sun rose slowly over the ocean and made the sea look like a bright, smooth, and shimmering sheet. Gradually the sky turned red and the waves rolled gently toward the shore.

[REWRITTEN PROSE]
The sun had not yet risen. The sea was indistinguishable from the sky, except that the sea was slightly creased as if a cloth had wrinkles in it. Gradually as the sky whitened a dark line lay on the horizon dividing the sea from the sky and the grey cloth became barred with thick strokes moving, one after another, beneath the surface, following each other, pursuing each other, perpetually.
"""


# -----------------------------------------------------------------------------
# Structured Output Schema for Blind A/B Judge
# -----------------------------------------------------------------------------
if BaseModel is not None and Field is not None:
    class ABJudgment(BaseModel):
        winner: Literal["A", "B", "tie"] = Field(
            description="Which passage better rewrites the draft in the requested style, POV, and tense while avoiding AI slop."
        )
        rationale: str = Field(
            description="Concise 1-2 sentence explanation citing cadence, diction, anti-slop discipline, and POV/tense fidelity."
        )
else:  # pragma: no cover - fallback when pydantic is not installed
    class ABJudgment:  # type: ignore[no-redef]
        pass


def _require_dep(module_obj: Any, pkg_name: str, install_hint: str) -> None:
    if module_obj is None:
        raise RuntimeError(
            f"Missing required dependency '{pkg_name}'. Install it with: {install_hint}"
        )


# -----------------------------------------------------------------------------
# Pure Audit & Scoring Helpers (.agents/skills/eval-deslopper/SKILL.md)
# -----------------------------------------------------------------------------
def parse_prompt_header(prompt: str) -> Optional[Dict[str, str]]:
    """Parse [STYLE: <Author> | POV: <POV> | TENSE: <Tense>] from the first prompt line."""
    lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
    if not lines:
        return None
    match = PROMPT_HEADER_RE.match(lines[0])
    if not match:
        return None
    return {
        "author": match.group("author").strip(),
        "pov": match.group("pov").strip(),
        "tense": match.group("tense").strip(),
    }


def check_delimiter_compliance(prompt: str) -> Dict[str, bool]:
    """Verify required v3 prompt header and section delimiters appear in order."""
    header = parse_prompt_header(prompt)
    has_header = header is not None
    idx_ai = prompt.find("[AI DRAFT]")
    idx_rw = prompt.find("[REWRITTEN PROSE]")
    has_ai_draft = idx_ai != -1
    has_rewritten_prose = idx_rw != -1
    ordered = has_header and has_ai_draft and has_rewritten_prose and (idx_ai < idx_rw)
    return {
        "has_header": has_header,
        "has_ai_draft": has_ai_draft,
        "has_rewritten_prose": has_rewritten_prose,
        "ordered": ordered,
        "compliant": ordered,
    }


def check_output_cleanliness(text: str) -> Dict[str, Any]:
    """Check terminal punctuation and absence of leaked prompt headers or bullet lists."""
    stripped = text.strip()
    if not stripped:
        return {
            "non_empty": False,
            "ends_with_terminal_punct": False,
            "has_leaked_marker": False,
            "has_bullet_list": False,
            "clean": False,
        }

    ends_with_terminal_punct = bool(re.search(r'[.!?]["\u201d\')\]]*$', stripped))
    has_leaked_marker = any(
        marker in stripped
        for marker in ("[STYLE:", "[AI DRAFT]", "[REWRITTEN PROSE]", "[SCENE SPINE]", "[PROSE]")
    )
    has_bullet_list = bool(re.search(r"(?m)^\s*[-*•]\s+", stripped))
    clean = ends_with_terminal_punct and not has_leaked_marker and not has_bullet_list
    return {
        "non_empty": True,
        "ends_with_terminal_punct": ends_with_terminal_punct,
        "has_leaked_marker": has_leaked_marker,
        "has_bullet_list": has_bullet_list,
        "clean": clean,
    }


def find_anti_slop_violations(text: str) -> List[str]:
    """Return names of all matched anti-slop regex markers in text."""
    hits: List[str] = []
    for name, pattern in ANTI_SLOP_PATTERNS:
        if pattern.search(text):
            hits.append(name)
    return hits


def _token_tree_depth(token: Any) -> int:
    depth = 0
    curr = token
    while curr.head is not curr:
        depth += 1
        curr = curr.head
        if depth > 64:  # defensive cycle guard
            break
    return depth


def compute_syntactic_subordination(text: str, nlp: Any) -> Dict[str, float]:
    """Compute mean/max dependency depth and subordinate clause density via spaCy."""
    doc = nlp(text)
    sents = [s for s in doc.sents if s.text.strip()]
    if not sents:
        return {"mean_depth": 0.0, "max_depth": 0.0, "subord_per_sent": 0.0}

    depths = [_token_tree_depth(tok) for tok in doc if not tok.is_punct and not tok.is_space]
    subord_count = sum(1 for tok in doc if tok.dep_ in SUBORDINATE_DEPS)
    return {
        "mean_depth": round(sum(depths) / max(1, len(depths)), 3),
        "max_depth": float(max(depths) if depths else 0),
        "subord_per_sent": round(subord_count / len(sents), 3),
    }


def compute_anchor_retention(
    output_text: str,
    reference_anchors: Optional[Sequence[str]],
) -> Optional[float]:
    """Compute fraction of rare lexical anchors retained (case-insensitive substring match)."""
    if not reference_anchors:
        return None
    lower_out = output_text.lower()
    kept = sum(1 for a in reference_anchors if a.lower() in lower_out)
    return round(kept / len(reference_anchors), 3)


def score_generation(
    text: str,
    expected_pov: str,
    expected_tense: str,
    nlp: Any = None,
    reference_anchors: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Score a single generated rewrite against all v3 automated checks."""
    cleanliness = check_output_cleanliness(text)
    slop_hits = find_anti_slop_violations(text)
    entity_leaks = find_entity_leaks(text)
    anchor_retention = compute_anchor_retention(text, reference_anchors)

    result: Dict[str, Any] = {
        "word_count": len(text.split()),
        "cleanliness": cleanliness,
        "anti_slop_hits": slop_hits,
        "entity_leaks": entity_leaks,
        "anchor_retention": anchor_retention,
    }

    if nlp is not None:
        detected_pov, detected_tense = detect_pov_and_tense(text, nlp)
        result["detected_pov"] = detected_pov
        result["detected_tense"] = detected_tense
        result["pov_match"] = detected_pov == expected_pov
        result["tense_match"] = detected_tense == expected_tense
        result["syntax"] = compute_syntactic_subordination(text, nlp)
    else:
        result["detected_pov"] = None
        result["detected_tense"] = None
        result["pov_match"] = None
        result["tense_match"] = None
        result["syntax"] = None

    return result


def audit_dataset(jsonl_path: Path, use_spacy: bool = True) -> Dict[str, Any]:
    """Audit a v3 JSONL dataset against .agents/skills/eval-deslopper/SKILL.md."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {jsonl_path}")

    nlp = load_spacy_model() if use_spacy else None
    required_keys = ("prompt", "chosen", "rejected", "author", "pov", "tense")

    total = 0
    schema_failures = 0
    delimiter_failures = 0
    entity_leak_rows = 0
    pov_drift_rows = 0
    tense_drift_rows = 0
    chosen_slop_rows = 0
    chosen_punct_failures = 0
    row_issues: List[Dict[str, Any]] = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, 1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            total += 1
            rec = json.loads(stripped)
            issues: List[str] = []

            missing_or_empty = [
                k for k in required_keys if not isinstance(rec.get(k), str) or not rec[k].strip()
            ]
            if missing_or_empty:
                schema_failures += 1
                issues.append(f"missing_or_empty_keys:{','.join(missing_or_empty)}")

            prompt = str(rec.get("prompt", ""))
            chosen = str(rec.get("chosen", ""))
            rejected = str(rec.get("rejected", ""))

            delim = check_delimiter_compliance(prompt)
            if not delim["compliant"]:
                delimiter_failures += 1
                issues.append("delimiter_non_compliant")

            leaks = find_entity_leaks(chosen) + find_entity_leaks(rejected)
            if leaks:
                entity_leak_rows += 1
                issues.append(f"entity_leaks:{','.join(sorted(set(leaks)))}")

            clean = check_output_cleanliness(chosen)
            if not clean["ends_with_terminal_punct"]:
                chosen_punct_failures += 1
                issues.append("chosen_missing_terminal_punct")

            slop = find_anti_slop_violations(chosen)
            if slop:
                chosen_slop_rows += 1
                issues.append(f"chosen_anti_slop:{','.join(slop)}")

            if nlp is not None and chosen.strip():
                det_pov, det_tense = detect_pov_and_tense(chosen, nlp)
                header = parse_prompt_header(prompt)
                expected_pov = (header or {}).get("pov") or rec.get("pov")
                expected_tense = (header or {}).get("tense") or rec.get("tense")
                if expected_pov and det_pov != expected_pov:
                    pov_drift_rows += 1
                    issues.append(f"pov_drift:{det_pov}!={expected_pov}")
                if expected_tense and det_tense != expected_tense:
                    tense_drift_rows += 1
                    issues.append(f"tense_drift:{det_tense}!={expected_tense}")

            if issues:
                row_issues.append({"line": line_no, "issues": issues})

    total_flagged = len(row_issues)
    summary = {
        "dataset": str(jsonl_path),
        "total_rows": total,
        "flagged_rows": total_flagged,
        "schema_failures": schema_failures,
        "delimiter_failures": delimiter_failures,
        "entity_leak_rows": entity_leak_rows,
        "pov_drift_rows": pov_drift_rows if nlp is not None else None,
        "tense_drift_rows": tense_drift_rows if nlp is not None else None,
        "chosen_anti_slop_rows": chosen_slop_rows,
        "chosen_terminal_punct_failures": chosen_punct_failures,
        "sample_issues": row_issues[:20],
    }

    print("=" * 64)
    print(f"AUDIT REPORT: {jsonl_path}")
    print("=" * 64)
    print(f"  Total rows                     : {total}")
    print(f"  Flagged rows                   : {total_flagged}")
    print(f"  Schema failures                : {schema_failures}")
    print(f"  Delimiter failures             : {delimiter_failures}")
    print(f"  Entity leak rows (chosen/rej)  : {entity_leak_rows}")
    print(f"  Chosen anti-slop rows          : {chosen_slop_rows}")
    print(f"  Chosen missing terminal punct  : {chosen_punct_failures}")
    if nlp is not None:
        print(f"  POV drift rows (chosen)        : {pov_drift_rows}")
        print(f"  Tense drift rows (chosen)      : {tense_drift_rows}")
    else:
        print("  POV/Tense drift check          : SKIPPED (spaCy disabled)")
    if row_issues:
        print("\nFirst flagged rows:")
        for item in row_issues[:10]:
            print(f"  line {item['line']}: {', '.join(item['issues'])}")
    print("=" * 64)
    return summary


# -----------------------------------------------------------------------------
# Generation Runners (Local Gemma-2-9B & Frontier Few-Shot Baseline)
# -----------------------------------------------------------------------------
def load_fewshot_prompt(prompt_path: Optional[Path]) -> str:
    """Load prompts/woolf_fewshot_rewrite.md if present, else use built-in fallback."""
    if prompt_path is not None and prompt_path.exists():
        print(f"Loaded few-shot prompt from: {prompt_path}")
        return prompt_path.read_text(encoding="utf-8")
    if prompt_path is not None:
        print(f"Few-shot prompt file not found ({prompt_path}); using built-in Woolf baseline.")
    return DEFAULT_FEWSHOT_SYSTEM_PROMPT


def generate_local_gemma(
    prompts: Sequence[str],
    base_model: str,
    adapter_path: Optional[Path],
    merged_model: Optional[Path],
    preset_id: str,
    max_new_tokens: int,
    compare_base: bool,
) -> Tuple[List[str], Optional[List[str]]]:
    """Generate rewrites from local BF16 Gemma-2-9B (merged or PEFT adapter)."""
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    preset = SAMPLING_PRESETS[preset_id]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_source = str(merged_model) if merged_model else base_model

    print(f"Loading model from {model_source} (dtype=bfloat16, device={device})...")
    tokenizer = AutoTokenizer.from_pretrained(model_source, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device)

    is_peft = False
    if merged_model is None and adapter_path is not None:
        print(f"Mounting PEFT adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, str(adapter_path)).to(device)
        is_peft = True
        lora_b_norm = sum(
            param.data.norm().item()
            for name, param in model.named_parameters()
            if "lora_B" in name
        )
        print(f"Verified lora_B L2 Norm: {lora_b_norm:.8f}")

    model.eval()
    model.config.use_cache = True

    def _run_batch(active_model: Any) -> List[str]:
        outs: List[str] = []
        with torch.inference_mode():
            for prompt in prompts:
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                out = active_model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=preset["temperature"],
                    min_p=preset["min_p"],
                    top_k=40,
                    repetition_penalty=preset["repetition_penalty"],
                    do_sample=True,
                    stop_strings=STOP_STRINGS,
                    tokenizer=tokenizer,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                gen = tokenizer.decode(
                    out[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                ).strip()
                outs.append(gen)
        return outs

    print(f"Generating {len(prompts)} outputs with preset '{preset['name']}'...")
    tuned_outputs = _run_batch(model)

    base_outputs: Optional[List[str]] = None
    if compare_base:
        if not is_peft:
            print("Warning: --compare-base requires --adapter-path (not --merged-model); skipping.")
        else:
            print("Generating base model SxS outputs with adapter disabled...")
            with model.disable_adapter():
                base_outputs = _run_batch(model)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return tuned_outputs, base_outputs


def generate_frontier_fewshot(
    cases: Sequence[Dict[str, str]],
    fewshot_prompt_text: str,
    model_id: str,
    temperature: float = 0.65,
) -> List[str]:
    """Generate few-shot baseline rewrites via Gemini using identical v3 prompt headers."""
    _require_dep(genai, "google-genai", 'pip install "google-genai[aiohttp]"')
    _require_dep(genai_types, "google-genai", 'pip install "google-genai[aiohttp]"')
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client()
    outputs: List[str] = []
    for case in cases:
        prompt = format_rewrite_prompt(case["author"], case["pov"], case["tense"], case["ai_draft"])
        res = client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=fewshot_prompt_text,
                temperature=temperature,
            ),
        )
        outputs.append((res.text or "").strip())
    return outputs


def run_blind_ab_judge(
    cases: Sequence[Dict[str, str]],
    outputs_a: Sequence[str],
    outputs_b: Sequence[str],
    label_a: str,
    label_b: str,
    judge_model_id: str,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run randomized blind A/B preference judging between two sets of rewrites."""
    _require_dep(genai, "google-genai", 'pip install "google-genai[aiohttp]"')
    _require_dep(genai_types, "google-genai", 'pip install "google-genai[aiohttp]"')
    _require_dep(BaseModel, "pydantic", "pip install pydantic")
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

    rng = random.Random(seed)
    client = genai.Client()
    wins = {label_a: 0, label_b: 0, "tie": 0}
    judgments: List[Dict[str, Any]] = []

    for idx, (case, text_a, text_b) in enumerate(zip(cases, outputs_a, outputs_b)):
        swapped = rng.random() < 0.5
        cand_a, cand_b = (text_b, text_a) if swapped else (text_a, text_b)

        prompt = (
            f"Target Style: {case['author']}\n"
            f"Target POV: {case['pov']}\n"
            f"Target Tense: {case['tense']}\n\n"
            f"[AI DRAFT]\n{case['ai_draft']}\n\n"
            f"[CANDIDATE A]\n{cand_a}\n\n"
            f"[CANDIDATE B]\n{cand_b}\n\n"
            "Judge strictly on literary cadence, concrete diction, avoidance of AI clichés, "
            "and adherence to the target POV and grammatical tense."
        )
        res = client.models.generate_content(
            model=judge_model_id,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=ABJudgment,
            ),
        )
        verdict = json.loads(res.text)
        raw_winner = verdict["winner"]
        if raw_winner == "tie":
            mapped = "tie"
        elif raw_winner == "A":
            mapped = label_b if swapped else label_a
        else:
            mapped = label_a if swapped else label_b

        wins[mapped] += 1
        judgments.append(
            {
                "case_id": case.get("id", f"case_{idx}"),
                "swapped": swapped,
                "winner": mapped,
                "rationale": verdict.get("rationale", ""),
            }
        )

    return {"wins": wins, "judgments": judgments}


def _load_cases_from_jsonl(jsonl_path: Path, limit: Optional[int]) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            prompt = rec.get("prompt", "")
            header = parse_prompt_header(prompt) or {}
            ai_draft = ""
            if "[AI DRAFT]" in prompt and "[REWRITTEN PROSE]" in prompt:
                ai_draft = prompt.split("[AI DRAFT]", 1)[1].split("[REWRITTEN PROSE]", 1)[0].strip()
            else:
                ai_draft = prompt.strip()
            cases.append(
                {
                    "id": rec.get("id", f"row_{idx}"),
                    "author": rec.get("author") or header.get("author", "Unknown"),
                    "pov": rec.get("pov") or header.get("pov", "3rd Person"),
                    "tense": rec.get("tense") or header.get("tense", "Past"),
                    "ai_draft": ai_draft,
                    "chosen": rec.get("chosen", ""),
                }
            )
            if limit is not None and len(cases) >= limit:
                break
    return cases


# -----------------------------------------------------------------------------
# CLI Entrypoint
# -----------------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit v3 literary rewrite datasets and benchmark Gemma-2-9B vs. few-shot baselines."
    )
    parser.add_argument(
        "--audit-dataset",
        type=Path,
        default=None,
        help="Run eval-deslopper audit checks on the given JSONL file and exit.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return exit code 1 if --audit-dataset flags any violations.",
    )
    parser.add_argument(
        "--no-spacy",
        action="store_true",
        help="Skip spaCy POV/tense and syntactic subordination metrics.",
    )

    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)

    parser.add_argument("--base-model", type=str, default=BASE_MODEL_ID)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--merged-model", type=Path, default=None)
    parser.add_argument("--compare-base", action="store_true")
    parser.add_argument(
        "--preset",
        choices=sorted(SAMPLING_PRESETS.keys()),
        default="gp",
        help="Sampling preset from notebook Cell 17 (default: gp = Grounded Periodic).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=180)

    parser.add_argument(
        "--frontier-model",
        type=str,
        default=None,
        help=f"Optional Gemini model ID for few-shot baseline (e.g. {DEFAULT_GEMINI_MODEL_ID}).",
    )
    parser.add_argument(
        "--fewshot-prompt",
        type=Path,
        default=Path("prompts/woolf_fewshot_rewrite.md"),
        help="Path to few-shot rewrite prompt markdown (falls back to built-in Woolf baseline).",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="Optional Gemini model ID for blind A/B preference judging.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full benchmark report JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    if args.audit_dataset is not None:
        summary = audit_dataset(args.audit_dataset, use_spacy=not args.no_spacy)
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if args.strict and summary["flagged_rows"] > 0:
            return 1
        return 0

    cases = (
        _load_cases_from_jsonl(args.input_jsonl, args.limit)
        if args.input_jsonl is not None
        else (DEFAULT_HELDOUT_CASES[: args.limit] if args.limit else list(DEFAULT_HELDOUT_CASES))
    )
    prompts = [
        format_rewrite_prompt(c["author"], c["pov"], c["tense"], c["ai_draft"])
        for c in cases
    ]

    nlp = None if args.no_spacy else load_spacy_model()
    report: Dict[str, Any] = {
        "timestamp": int(time.time()),
        "preset": SAMPLING_PRESETS[args.preset],
        "num_cases": len(cases),
        "cases": [],
    }

    local_outputs: Optional[List[str]] = None
    base_outputs: Optional[List[str]] = None
    if args.adapter_path is not None or args.merged_model is not None:
        local_outputs, base_outputs = generate_local_gemma(
            prompts=prompts,
            base_model=args.base_model,
            adapter_path=args.adapter_path,
            merged_model=args.merged_model,
            preset_id=args.preset,
            max_new_tokens=args.max_new_tokens,
            compare_base=args.compare_base,
        )

    frontier_outputs: Optional[List[str]] = None
    if args.frontier_model:
        fewshot_text = load_fewshot_prompt(args.fewshot_prompt)
        frontier_outputs = generate_frontier_fewshot(
            cases=cases,
            fewshot_prompt_text=fewshot_text,
            model_id=args.frontier_model,
        )

    if local_outputs is None and frontier_outputs is None:
        print(
            "No generation backend specified. Pass --audit-dataset, --adapter-path, "
            "--merged-model, or --frontier-model."
        )
        return 1

    for idx, case in enumerate(cases):
        anchors: Optional[List[str]] = None
        if nlp is not None and case.get("chosen"):
            try:
                anchors = [a[0] for a in extract_rare_anchors(case["chosen"], nlp)[:6]]
            except RuntimeError:
                anchors = None

        entry: Dict[str, Any] = {
            "id": case["id"],
            "author": case["author"],
            "pov": case["pov"],
            "tense": case["tense"],
            "prompt": prompts[idx],
        }
        if local_outputs is not None:
            entry["local_gemma"] = {
                "text": local_outputs[idx],
                "scores": score_generation(
                    local_outputs[idx], case["pov"], case["tense"], nlp=nlp, reference_anchors=anchors
                ),
            }
        if base_outputs is not None:
            entry["base_gemma"] = {
                "text": base_outputs[idx],
                "scores": score_generation(
                    base_outputs[idx], case["pov"], case["tense"], nlp=nlp, reference_anchors=anchors
                ),
            }
        if frontier_outputs is not None:
            entry["frontier_fewshot"] = {
                "text": frontier_outputs[idx],
                "scores": score_generation(
                    frontier_outputs[idx], case["pov"], case["tense"], nlp=nlp, reference_anchors=anchors
                ),
            }
        report["cases"].append(entry)

    if args.judge_model and local_outputs is not None and frontier_outputs is not None:
        report["ab_judge"] = run_blind_ab_judge(
            cases=cases,
            outputs_a=local_outputs,
            outputs_b=frontier_outputs,
            label_a="local_gemma",
            label_b="frontier_fewshot",
            judge_model_id=args.judge_model,
        )
        print(f"Blind A/B judge wins: {report['ab_judge']['wins']}")
    elif args.judge_model and local_outputs is not None and base_outputs is not None:
        report["ab_judge"] = run_blind_ab_judge(
            cases=cases,
            outputs_a=local_outputs,
            outputs_b=base_outputs,
            label_a="local_gemma",
            label_b="base_gemma",
            judge_model_id=args.judge_model,
        )
        print(f"Blind A/B judge wins: {report['ab_judge']['wins']}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved benchmark report to: {args.output_json}")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
