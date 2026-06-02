#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


DEFAULT_MODEL = Path("models/Qwen3.5-9B")
DEFAULT_TRAIN = Path(
    "data_processed/"
    "lawinstruct_fi_sft_aligned_trainable/lawinstruct_fi_sft_aligned_trainable.jsonl"
)
DEFAULT_OUT = Path(
    "outputs/checkpoints/exp1_qwen35_9b_lawinstruct_sft_bf16_lora"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--train-jsonl", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=4128)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-strategy", choices=["epoch", "steps"], default="epoch")
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--sample-strategy", choices=["head", "random"], default="head")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def pick_records(records: list[dict], max_samples: int, strategy: str, seed: int) -> list[dict]:
    if max_samples <= 0 or max_samples >= len(records):
        return list(records)
    if strategy == "head":
        return records[:max_samples]
    rng = random.Random(seed)
    return rng.sample(records, max_samples)


def build_user_text(record: dict) -> str:
    instruction = (record.get("instruction", "") or "").strip()
    prompt = (record.get("prompt", "") or "").strip()
    return f"{instruction}\n\n{prompt}".strip()


def extract_input_ids(batch: Any) -> list[int]:
    if hasattr(batch, "keys") and "input_ids" in batch:
        return batch["input_ids"]
    return batch


class ChatSFTDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int) -> None:
        self.examples = []
        self.dropped_for_length = 0
        for record in records:
            user_text = build_user_text(record)
            answer_text = (record.get("answer", "") or "").strip()
            prompt_batch = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            full_batch = tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": answer_text},
                ],
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            prompt_ids = extract_input_ids(prompt_batch)
            full_ids = extract_input_ids(full_batch)
            if len(full_ids) > max_length:
                self.dropped_for_length += 1
                continue
            labels = full_ids.copy()
            prompt_len = min(len(prompt_ids), len(labels))
            labels[:prompt_len] = [-100] * prompt_len
            self.examples.append(
                {
                    "input_ids": torch.tensor(full_ids, dtype=torch.long),
                    "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "total_tokens": len(full_ids),
                    "answer_tokens": sum(1 for token in labels if token != -100),
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        return self.examples[idx]


@dataclass
class Collator:
    pad_token_id: int

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        return {
            "input_ids": pad_sequence(
                [f["input_ids"] for f in features],
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [f["attention_mask"] for f in features],
                batch_first=True,
                padding_value=0,
            ),
            "labels": pad_sequence(
                [f["labels"] for f in features],
                batch_first=True,
                padding_value=-100,
            ),
        }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = load_records(args.train_jsonl)
    picked = pick_records(records, args.max_samples, args.sample_strategy, args.seed)
    dataset = ChatSFTDataset(picked, tokenizer, args.max_length)
    if len(dataset) == 0:
        raise RuntimeError("No training samples remain after max_length filtering.")

    token_totals = [x["total_tokens"] for x in dataset.examples]
    answer_totals = [x["answer_tokens"] for x in dataset.examples]
    dataset_summary = {
        "records": len(dataset),
        "dropped_for_length": dataset.dropped_for_length,
        "avg_total_tokens": round(sum(token_totals) / len(token_totals), 2),
        "max_total_tokens": max(token_totals),
        "avg_answer_tokens": round(sum(answer_totals) / len(answer_totals), 2),
    }
    print("dataset_summary", dataset_summary)

    run_config = {
        "model_path": str(args.model_path),
        "train_jsonl": str(args.train_jsonl),
        "output_dir": str(args.output_dir),
        "max_samples": args.max_samples,
        "max_length": args.max_length,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "logging_steps": args.logging_steps,
        "save_strategy": args.save_strategy,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "seed": args.seed,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "resume_from_checkpoint": str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None,
        "dataset_summary": dataset_summary,
    }
    with (args.output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    model_cls = AutoModelForCausalLM
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
    }
    if getattr(config, "model_type", None) == "qwen3_5":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        model_cls = Qwen3_5ForCausalLM
        model_kwargs["config"] = config.text_config

    model = model_cls.from_pretrained(args.model_path, **model_kwargs)
    model.config.use_cache = False
    model.to("cuda")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=True,
        fp16=False,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        optim="adamw_torch_fused",
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        logging_first_step=True,
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=Collator(tokenizer.pad_token_id),
    )
    result = trainer.train(
        resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None
    )
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)

    metrics = dict(result.metrics)
    metrics["peak_memory_allocated_gb"] = round(
        torch.cuda.max_memory_allocated() / 1024**3, 2
    )
    metrics["peak_memory_reserved_gb"] = round(
        torch.cuda.max_memory_reserved() / 1024**3, 2
    )
    with (args.output_dir / "train_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("train_metrics", json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
