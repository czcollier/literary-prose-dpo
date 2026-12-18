#!/usr/bin/env python3
"""Two-stage v3 QLoRA SFT + BF16 merge + explicit-ref DPO training & GGUF export.

Derived from Cells 11, 12, 20, 21, 22, and 23 of
notebooks/train_literary_prose_gemma2.ipynb with v3 alignment fixes:
  - Stage 1 (sft): Masked SFT warm-up (-100 labels on prompt tokens up to
    [REWRITTEN PROSE]).
  - Stage 1.5 (merge-sft): Merge Stage 1 SFT LoRA adapter into native BF16
    base weights so Stage 2 DPO has a true SFT reference checkpoint.
  - Stage 2 (dpo): Load merged BF16 SFT checkpoint as explicit frozen ref_model
    (NOT ref_model=None), wrap a separate policy base with a fresh LoRA adapter,
    and optimize with DPO LR = 5e-6 (raised from v2's 4e-7).
  - Stage 3 (merge-final): Merge Stage 2 DPO LoRA adapter into sft_merged_dir
    (NOT raw base model) and optionally fetch tokenizer.model for llama.cpp.
  - Stage 4 (export-gguf): Convert final BF16 directory to GGUF (Q4_K_M, Q8_0).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional


# -----------------------------------------------------------------------------
# Core Defaults & Hyperparameters (from Cells 11, 12, 20 + PROJECT.md v3 fixes)
# -----------------------------------------------------------------------------
BASE_MODEL_ID = "google/gemma-2-9b"
PROMPT_DELIMITER = "\n\n[REWRITTEN PROSE]\n"
MAX_SEQ_LENGTH = 1024
MAX_PROMPT_LENGTH = 512

# QLoRA architecture
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Stage 1: Masked SFT warm-up
SFT_EPOCHS = 2.5
SFT_BATCH_SIZE = 1
SFT_GRAD_ACCUM_STEPS = 4
SFT_LEARNING_RATE = 3.5e-5
SFT_WARMUP_RATIO = 0.08
SFT_LR_SCHEDULER = "cosine"
SFT_OPTIMIZER = "paged_adamw_8bit"
SFT_LOGGING_STEPS = 10

# Stage 2: DPO alignment (v3 LR raised from v2's 4e-7 to 5e-6)
DPO_EPOCHS = 2.0
DPO_BATCH_SIZE = 1
DPO_GRAD_ACCUM_STEPS = 4
DPO_LEARNING_RATE = 5e-6
DPO_BETA = 0.040
DPO_WARMUP_RATIO = 0.10
DPO_LR_SCHEDULER = "cosine"
DPO_OPTIMIZER = "paged_adamw_8bit"
DPO_LOGGING_STEPS = 10
DPO_SAVE_STEPS = 100
DPO_SAVE_TOTAL_LIMIT = 2


# -----------------------------------------------------------------------------
# Pure-Python Helpers (unit-testable without torch/GPU)
# -----------------------------------------------------------------------------
def normalize_prompt_delimiter(
    prompt_text: str,
    delimiter: str = PROMPT_DELIMITER,
) -> str:
    """Strip trailing whitespace and guarantee prompt ends cleanly with delimiter."""
    stripped = prompt_text.strip()
    marker = delimiter.strip()
    if stripped.endswith(marker):
        return stripped + "\n"
    return stripped + delimiter


def build_sft_masked_example(
    prompt_ids: List[int],
    target_ids: List[int],
    max_seq_length: int = MAX_SEQ_LENGTH,
) -> Dict[str, List[int]]:
    """Build SFT token arrays with prompt tokens masked to -100."""
    if max_seq_length <= 0:
        raise ValueError(f"max_seq_length must be positive (got {max_seq_length})")
    input_ids = (prompt_ids + target_ids)[:max_seq_length]
    labels = ([-100] * len(prompt_ids) + target_ids)[:max_seq_length]
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def load_jsonl_records(dataset_path: Path) -> List[Dict[str, str]]:
    """Load non-empty JSONL records from disk with explicit existence check."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    records: List[Dict[str, str]] = []
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_no} of {dataset_path}: {exc}"
                ) from exc
    if not records:
        raise ValueError(f"Dataset file is empty: {dataset_path}")
    return records


def _set_env_hygiene() -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"


def _make_bnb_config(torch_module: Any, bits_and_bytes_cls: Any) -> Any:
    return bits_and_bytes_cls(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch_module.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def _clear_vram(torch_module: Any) -> None:
    gc.collect()
    if torch_module.cuda.is_available():
        torch_module.cuda.empty_cache()


# -----------------------------------------------------------------------------
# Stage 1: Masked SFT Warm-Up
# -----------------------------------------------------------------------------
def run_sft(args: argparse.Namespace) -> None:
    """Run Stage 1 QLoRA SFT with loss masked to target prose after delimiter."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    _set_env_hygiene()
    args.sft_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"STAGE 1: MASKED SFT WARM-UP ({args.sft_epochs} epochs, LR={args.sft_lr})")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    records = load_jsonl_records(args.dataset)
    print(f"Loaded {len(records)} training pairs from {args.dataset}.")
    raw_dataset = Dataset.from_list(records)

    def preprocess_sft_batch(example: Dict[str, Any]) -> Dict[str, List[int]]:
        prompt_text = normalize_prompt_delimiter(example["prompt"], args.prompt_delimiter)
        target_text = example["chosen"].strip() + tokenizer.eos_token
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
        target_ids = tokenizer.encode(target_text, add_special_tokens=False)
        return build_sft_masked_example(prompt_ids, target_ids, args.max_seq_length)

    sft_tokenized = raw_dataset.map(
        preprocess_sft_batch,
        remove_columns=raw_dataset.column_names,
    )

    effective_batch_size = args.sft_batch_size * args.sft_grad_accum
    total_steps = max(1, int((len(sft_tokenized) / effective_batch_size) * args.sft_epochs))
    sft_warmup_steps = max(1, int(total_steps * args.sft_warmup_ratio))

    bnb_config = _make_bnb_config(torch, BitsAndBytesConfig)
    print(f"Loading base model in 4-bit NF4: {args.base_model}")
    base_model_sft = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    base_model_sft = prepare_model_for_kbit_training(base_model_sft)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_sft_model = get_peft_model(base_model_sft, lora_config)
    peft_sft_model.print_trainable_parameters()

    sft_training_args = TrainingArguments(
        output_dir=str(args.sft_dir),
        num_train_epochs=args.sft_epochs,
        per_device_train_batch_size=args.sft_batch_size,
        gradient_accumulation_steps=args.sft_grad_accum,
        learning_rate=args.sft_lr,
        warmup_steps=sft_warmup_steps,
        lr_scheduler_type=SFT_LR_SCHEDULER,
        logging_steps=SFT_LOGGING_STEPS,
        save_strategy="no",
        bf16=True,
        optim=SFT_OPTIMIZER,
        report_to="none",
        gradient_checkpointing=True,
    )

    sft_trainer = Trainer(
        model=peft_sft_model,
        args=sft_training_args,
        train_dataset=sft_tokenized,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
    )

    print("Starting Stage 1 SFT warm-up...")
    sft_trainer.train()

    print(f"Saving SFT adapter checkpoint to: {args.sft_dir}")
    peft_sft_model.save_pretrained(str(args.sft_dir))
    tokenizer.save_pretrained(str(args.sft_dir))

    del sft_trainer, peft_sft_model, base_model_sft
    _clear_vram(torch)
    print("Stage 1 completed. VRAM released.")


# -----------------------------------------------------------------------------
# BF16 Adapter Merge (used for both Stage 1.5 and Stage 3)
# -----------------------------------------------------------------------------
def merge_adapter_to_bf16(
    base_model_path: str,
    adapter_path: Path,
    merged_output_dir: Path,
    tokenizer_source: str,
    copy_spm_from: Optional[str] = None,
) -> None:
    """Merge a PEFT LoRA adapter into a BF16 checkpoint and save safetensors."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")
    merged_output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"MERGING ADAPTER -> NATIVE BF16: {merged_output_dir}")
    print(f"  base    : {base_model_path}")
    print(f"  adapter : {adapter_path}")
    print("=" * 60)

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()

    print(f"Saving merged BF16 model to {merged_output_dir}...")
    merged_model.save_pretrained(str(merged_output_dir), safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    tokenizer.save_pretrained(str(merged_output_dir))

    if copy_spm_from and not (merged_output_dir / "tokenizer.model").exists():
        from huggingface_hub import hf_hub_download

        print(f"Fetching raw tokenizer.model from {copy_spm_from} for llama.cpp compatibility...")
        spm_path = hf_hub_download(repo_id=copy_spm_from, filename="tokenizer.model")
        shutil.copy(spm_path, merged_output_dir / "tokenizer.model")

    del merged_model, peft_model, base_model
    _clear_vram(torch)
    print("Merge complete. VRAM released.")


# -----------------------------------------------------------------------------
# Stage 2: DPO with Explicit Merged-BF16 SFT Reference Model
# -----------------------------------------------------------------------------
def run_dpo(args: argparse.Namespace) -> None:
    """Run Stage 2 DPO using merged SFT BF16 checkpoint as explicit ref_model."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    if not args.sft_merged_dir.exists():
        raise FileNotFoundError(
            f"Merged SFT checkpoint not found: {args.sft_merged_dir}\n"
            f"Run '--stage merge-sft' first so DPO loads the true SFT reference model."
        )

    _set_env_hygiene()
    args.dpo_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"STAGE 2: DPO (Beta={args.dpo_beta}, LR={args.dpo_lr}, explicit SFT ref)")
    print(f"  ref_model / policy base: {args.sft_merged_dir}")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(str(args.sft_merged_dir), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    records = load_jsonl_records(args.dataset)
    raw_dataset = Dataset.from_list(records)

    def preprocess_dpo_batch(example: Dict[str, Any]) -> Dict[str, str]:
        return {
            "prompt": normalize_prompt_delimiter(example["prompt"], args.prompt_delimiter),
            "chosen": example["chosen"].strip() + tokenizer.eos_token,
            "rejected": example["rejected"].strip() + tokenizer.eos_token,
        }

    dpo_formatted = raw_dataset.map(preprocess_dpo_batch)

    bnb_config = _make_bnb_config(torch, BitsAndBytesConfig)
    print("Loading policy base from merged SFT checkpoint in 4-bit NF4...")
    policy_base = AutoModelForCausalLM.from_pretrained(
        str(args.sft_merged_dir),
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    policy_base = prepare_model_for_kbit_training(policy_base)

    # Fresh LoRA adapter mounted on top of the merged SFT checkpoint
    dpo_lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    dpo_policy_model = get_peft_model(policy_base, dpo_lora_config)
    dpo_policy_model.print_trainable_parameters()

    # Explicit frozen reference model from the exact same merged SFT checkpoint
    ref_precision = "4-bit NF4" if args.ref_in_4bit else "native BF16"
    print(f"Loading explicit frozen ref_model from {args.sft_merged_dir} ({ref_precision})...")
    ref_kwargs: Dict[str, Any] = {
        "device_map": "auto",
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "eager",
    }
    if args.ref_in_4bit:
        ref_kwargs["quantization_config"] = bnb_config
    ref_model = AutoModelForCausalLM.from_pretrained(str(args.sft_merged_dir), **ref_kwargs)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    dpo_effective_batch_size = args.dpo_batch_size * args.dpo_grad_accum
    dpo_total_steps = max(1, int((len(dpo_formatted) / dpo_effective_batch_size) * args.dpo_epochs))
    dpo_warmup_steps = max(1, int(dpo_total_steps * args.dpo_warmup_ratio))

    dpo_config = DPOConfig(
        output_dir=str(args.dpo_dir),
        num_train_epochs=args.dpo_epochs,
        per_device_train_batch_size=args.dpo_batch_size,
        gradient_accumulation_steps=args.dpo_grad_accum,
        learning_rate=args.dpo_lr,
        beta=args.dpo_beta,
        warmup_steps=dpo_warmup_steps,
        lr_scheduler_type=DPO_LR_SCHEDULER,
        logging_steps=DPO_LOGGING_STEPS,
        save_strategy="steps",
        save_steps=DPO_SAVE_STEPS,
        save_total_limit=DPO_SAVE_TOTAL_LIMIT,
        max_length=args.max_seq_length,
        max_prompt_length=args.max_prompt_length,
        bf16=True,
        optim=DPO_OPTIMIZER,
        report_to="none",
        gradient_checkpointing=True,
    )

    dpo_trainer = DPOTrainer(
        model=dpo_policy_model,
        ref_model=ref_model,
        peft_config=None,
        args=dpo_config,
        train_dataset=dpo_formatted,
        processing_class=tokenizer,
    )

    print("Executing Stage 2 DPO contrastive optimization...")
    dpo_trainer.train()

    print(f"Saving Stage 2 DPO adapter to: {args.dpo_dir}")
    dpo_trainer.model.save_pretrained(str(args.dpo_dir))
    tokenizer.save_pretrained(str(args.dpo_dir))

    del dpo_trainer, dpo_policy_model, policy_base, ref_model
    _clear_vram(torch)
    print("Stage 2 completed. VRAM released.")


# -----------------------------------------------------------------------------
# Stage 4: GGUF Conversion & Quantization (from notebook Cells 21 & 23)
# -----------------------------------------------------------------------------
def export_gguf(
    merged_dir: Path,
    output_dir: Path,
    llama_cpp_dir: Path,
    quants: List[str],
    keep_f16: bool = False,
) -> None:
    """Convert merged BF16 Hugging Face directory to GGUF and quantize."""
    if not merged_dir.exists():
        raise FileNotFoundError(f"Merged model directory not found: {merged_dir}")

    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    quantize_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not convert_script.exists():
        raise FileNotFoundError(f"Missing llama.cpp converter: {convert_script}")
    if not quantize_bin.exists():
        raise FileNotFoundError(f"Missing llama-quantize binary: {quantize_bin}")

    output_dir.mkdir(parents=True, exist_ok=True)
    f16_path = output_dir / "gemma-2-9b-lit-dpo-v3-f16.gguf"

    print(f"Converting {merged_dir} -> {f16_path} (f16)...")
    subprocess.run(
        [
            "python3",
            str(convert_script),
            str(merged_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    for quant in quants:
        quant_path = output_dir / f"gemma-2-9b-lit-dpo-v3-{quant}.gguf"
        print(f"Quantizing {f16_path} -> {quant_path} ({quant})...")
        subprocess.run(
            [str(quantize_bin), str(f16_path), str(quant_path), quant],
            check=True,
        )

    if not keep_f16 and f16_path.exists():
        f16_path.unlink()
        print(f"Removed intermediate FP16 file: {f16_path}")

    print("GGUF export complete.")


# -----------------------------------------------------------------------------
# CLI Entrypoint
# -----------------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Two-stage v3 Gemma-2-9B QLoRA SFT + merged-BF16 ref DPO trainer."
    )
    parser.add_argument(
        "--stage",
        choices=["sft", "merge-sft", "dpo", "merge-final", "export-gguf", "train", "all"],
        default="train",
        help=(
            "Pipeline stage to execute. 'train' runs sft -> merge-sft -> dpo; "
            "'all' adds merge-final (default: train)."
        ),
    )
    parser.add_argument("--base-model", type=str, default=BASE_MODEL_ID)
    parser.add_argument("--workdir", type=Path, default=Path("outputs/v3"))
    parser.add_argument("--dataset", type=Path, default=Path("data/dpo_lit_rewrite_v3.jsonl"))
    parser.add_argument("--sft-dir", type=Path, default=None)
    parser.add_argument("--sft-merged-dir", type=Path, default=None)
    parser.add_argument("--dpo-dir", type=Path, default=None)
    parser.add_argument("--final-merged-dir", type=Path, default=None)
    parser.add_argument("--gguf-dir", type=Path, default=None)
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("llama.cpp"))
    parser.add_argument("--quants", nargs="+", default=["Q4_K_M", "Q8_0"])
    parser.add_argument("--keep-f16", action="store_true")

    parser.add_argument("--prompt-delimiter", type=str, default=PROMPT_DELIMITER)
    parser.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH)
    parser.add_argument("--max-prompt-length", type=int, default=MAX_PROMPT_LENGTH)

    # LoRA
    parser.add_argument("--lora-r", type=int, default=LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=LORA_ALPHA)
    parser.add_argument("--lora-dropout", type=float, default=LORA_DROPOUT)

    # Stage 1 SFT
    parser.add_argument("--sft-epochs", type=float, default=SFT_EPOCHS)
    parser.add_argument("--sft-batch-size", type=int, default=SFT_BATCH_SIZE)
    parser.add_argument("--sft-grad-accum", type=int, default=SFT_GRAD_ACCUM_STEPS)
    parser.add_argument("--sft-lr", type=float, default=SFT_LEARNING_RATE)
    parser.add_argument("--sft-warmup-ratio", type=float, default=SFT_WARMUP_RATIO)

    # Stage 2 DPO
    parser.add_argument("--dpo-epochs", type=float, default=DPO_EPOCHS)
    parser.add_argument("--dpo-batch-size", type=int, default=DPO_BATCH_SIZE)
    parser.add_argument("--dpo-grad-accum", type=int, default=DPO_GRAD_ACCUM_STEPS)
    parser.add_argument("--dpo-lr", type=float, default=DPO_LEARNING_RATE)
    parser.add_argument("--dpo-beta", type=float, default=DPO_BETA)
    parser.add_argument("--dpo-warmup-ratio", type=float, default=DPO_WARMUP_RATIO)
    parser.add_argument(
        "--ref-in-4bit",
        action="store_true",
        help="Load the explicit frozen SFT ref_model in 4-bit NF4 for lower VRAM GPUs.",
    )
    return parser.parse_args(argv)


def _resolve_paths(args: argparse.Namespace) -> None:
    if args.sft_dir is None:
        args.sft_dir = args.workdir / "gemma_lit_sft_warmup_v3"
    if args.sft_merged_dir is None:
        args.sft_merged_dir = args.workdir / "merged_sft_bf16_v3"
    if args.dpo_dir is None:
        args.dpo_dir = args.workdir / "gemma_lit_dpo_adapter_v3"
    if args.final_merged_dir is None:
        args.final_merged_dir = args.workdir / "merged_final_bf16_v3"
    if args.gguf_dir is None:
        args.gguf_dir = args.workdir / "gguf_v3"


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    _resolve_paths(args)

    stage = args.stage
    if stage in ("sft", "train", "all"):
        run_sft(args)
    if stage in ("merge-sft", "train", "all"):
        merge_adapter_to_bf16(
            base_model_path=args.base_model,
            adapter_path=args.sft_dir,
            merged_output_dir=args.sft_merged_dir,
            tokenizer_source=args.base_model,
            copy_spm_from=None,
        )
    if stage in ("dpo", "train", "all"):
        run_dpo(args)
    if stage in ("merge-final", "all"):
        # CRITICAL: Stage 2 DPO adapter was trained on top of sft_merged_dir,
        # so merge-final MUST merge into sft_merged_dir (NOT raw base_model).
        merge_adapter_to_bf16(
            base_model_path=str(args.sft_merged_dir),
            adapter_path=args.dpo_dir,
            merged_output_dir=args.final_merged_dir,
            tokenizer_source=str(args.sft_merged_dir),
            copy_spm_from=args.base_model,
        )
    if stage == "export-gguf":
        export_gguf(
            merged_dir=args.final_merged_dir,
            output_dir=args.gguf_dir,
            llama_cpp_dir=args.llama_cpp_dir,
            quants=args.quants,
            keep_f16=args.keep_f16,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
