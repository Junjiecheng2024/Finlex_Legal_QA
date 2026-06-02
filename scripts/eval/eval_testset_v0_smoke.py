#!/usr/bin/env python3
"""Run a tiny local generation smoke test on Finlex testset v0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = REPO_ROOT / "models" / "Qwen3-14B"
DEFAULT_TESTSET = REPO_ROOT / "data_processed" / "testset" / "testset_v0_slots.jsonl"
DEFAULT_OUT = REPO_ROOT / "outputs" / "predictions" / "testset_v0_qwen3_14b_smoke.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--testset-jsonl", type=Path, default=DEFAULT_TESTSET)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-questions", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    return parser.parse_args()


def load_rows(path: Path, limit: int) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def build_prompt(question: str) -> str:
    return (
        "Vastaa suomeksi lyhyesti, juridisesti täsmällisesti ja mahdollisuuksien mukaan nimeä laki "
        "sekä pykälä. Älä keksi säännöksiä.\n\n"
        f"Kysymys: {question}"
    )


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    if not args.model_path.exists():
        raise RuntimeError(f"Model path does not exist: {args.model_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        quantization_config=quant,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    rows = load_rows(args.testset_jsonl, args.max_questions)
    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            messages = [{"role": "user", "content": build_prompt(row["question_fi"])}]
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if isinstance(encoded, torch.Tensor):
                input_ids = encoded.to(model.device)
                attention_mask = torch.ones_like(input_ids)
            else:
                encoded = encoded.to(model.device)
                input_ids = encoded["input_ids"]
                attention_mask = encoded.get("attention_mask")
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            generated_ids = output_ids[0][input_ids.shape[1] :]
            prediction = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            result = {
                "id": row["id"],
                "question_fi": row["question_fi"],
                "gold_answer_fi": row["gold_answer_fi"],
                "gold_citations": row["gold_citations"],
                "prediction_fi": prediction,
            }
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(json.dumps({"predictions": str(args.output_jsonl), "count": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
