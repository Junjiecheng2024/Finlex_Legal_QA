#!/usr/bin/env python3
"""Enhanced final Finlex testset evaluation with hybrid RAG."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[2]
RAG_DIR = REPO_ROOT / "scripts" / "rag"
if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))

from finlex_hybrid_retriever import FinlexHybridRetriever, RETRIEVAL_PRESETS, get_retrieval_preset, infer_query_route
from finlex_lexical_retriever import FinlexLexicalRetriever


DEFAULT_MODEL = REPO_ROOT / "models" / "Qwen3.5-9B"
DEFAULT_TESTSET = REPO_ROOT / "data_processed" / "testset" / "final_testset_slots.jsonl"
DEFAULT_CHUNKS = REPO_ROOT / "data_processed" / "finlex_chunks" / "finlex_rag_chunks_v2.jsonl"
DEFAULT_OUT = REPO_ROOT / "outputs" / "predictions" / "final_testset_qwen35_9b_base_rag.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--adapter-path", type=Path, default=None)
    parser.add_argument("--chunks-jsonl", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--testset-jsonl", type=Path, default=DEFAULT_TESTSET)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--retrieval-backend", choices=["hybrid", "lexical"], default="hybrid")
    parser.add_argument("--retrieval-preset", choices=sorted(RETRIEVAL_PRESETS), default="hybrid_full")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--fixed-top-k", type=int, default=0)
    parser.add_argument("--max-questions", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--question-offset", type=int, default=0)
    return parser.parse_args()


def load_rows(path: Path, offset: int, limit: int) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if idx < offset:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def route_top_k(route: str, fixed_top_k: int = 0) -> int:
    if fixed_top_k > 0:
        return fixed_top_k
    if route == "temporal_sensitivity":
        return 8
    if route == "statute_localization":
        return 6
    if route == "scenario_application":
        return 6
    return 5


def build_context(retrieved: list) -> str:
    blocks = []
    for idx, hit in enumerate(retrieved, start=1):
        row = hit.row
        lines = [f"[Lähde {idx}] {row.get('full_citation') or row.get('citation')}"]
        if row.get("chunk_kind"):
            lines.append(f"Tyyppi: {row['chunk_kind']}")
        lines.append((row.get("chunk_text") or "").strip())
        entry = (row.get("entry_into_force_text") or "").strip()
        if entry and row.get("chunk_kind") != "entry_into_force":
            lines.append(f"Voimaantulo tai siirtymäsäännös: {entry}")
        blocks.append("\n".join(part for part in lines if part))
    return "\n\n".join(blocks)


def route_instruction(route: str) -> str:
    if route == "statute_localization":
        return (
            "Vastaa suomeksi. Kerro ensisijaisesti täsmällinen laki sekä pykälä tai momentti. "
            "Pidä vastaus lyhyenä. Älä selitä laajemmin kuin on tarpeen."
        )
    if route == "temporal_sensitivity":
        return (
            "Vastaa suomeksi käyttäen vain annettuja lähteitä. Keskity voimassaoloon, voimaantuloon, "
            "siirtymäsäännöksiin, määräaikoihin tai muihin ajallisiin ehtoihin. Jos lähteet eivät riitä, "
            "sano se selvästi."
        )
    if route == "scenario_application":
        return (
            "Vastaa suomeksi käyttäen vain annettuja lähteitä. Anna johtopäätös ensin, ja sen jälkeen "
            "keskeiset ehdot, rajoitukset tai poikkeukset lyhyesti."
        )
    if route == "fact_definition":
        return (
            "Vastaa suomeksi lyhyesti ja määritelmäkeskeisesti käyttäen vain annettuja lähteitä. "
            "Nimeä laki sekä pykälä tai momentti, jos se käy ilmi."
        )
    return (
        "Vastaa suomeksi lyhyesti, juridisesti täsmällisesti ja vain annettuihin lähteisiin perustuen. "
        "Nimeä laki sekä pykälä tai momentti, jos se käy ilmi. Jos lähteet eivät riitä, sano se selvästi."
    )


def build_prompt(question: str, route: str, retrieved: list) -> str:
    context = build_context(retrieved)
    return (
        f"{route_instruction(route)}\n\n"
        f"Lähteet:\n{context}\n\n"
        f"Kysymys: {question}"
    )


def load_model_and_tokenizer(model_path: Path, adapter_path: Path | None, load_in_4bit: bool):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model_cls = AutoModelForCausalLM
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    if getattr(config, "model_type", None) == "qwen3_5":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        model_cls = Qwen3_5ForCausalLM
        model_kwargs["config"] = config.text_config
    model = model_cls.from_pretrained(
        model_path,
        **model_kwargs,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def main() -> None:
    args = parse_args()
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    preset = get_retrieval_preset(args.retrieval_preset)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    if not args.model_path.exists():
        raise RuntimeError(f"Model path does not exist: {args.model_path}")
    if args.adapter_path and not args.adapter_path.exists():
        raise RuntimeError(f"Adapter path does not exist: {args.adapter_path}")

    rows = load_rows(args.testset_jsonl, args.question_offset, args.max_questions)
    if args.retrieval_backend == "hybrid":
        retriever = FinlexHybridRetriever.from_jsonl(args.chunks_jsonl)
        retrieval_method = preset.method_label
    else:
        retriever = FinlexLexicalRetriever.from_jsonl(args.chunks_jsonl)
        retrieval_method = "lexical_bm25_like"
    model, tokenizer = load_model_and_tokenizer(args.model_path, args.adapter_path, args.load_in_4bit)

    with args.output_jsonl.open("w", encoding="utf-8") as handle:
        for idx, row in enumerate(rows, start=1):
            route = infer_query_route(row["question_fi"])
            top_k = route_top_k(route, args.fixed_top_k)
            if args.retrieval_backend == "hybrid":
                retrieved = retriever.retrieve(
                    row["question_fi"],
                    top_k=top_k,
                    route=route,
                    preset=args.retrieval_preset,
                )
            else:
                retrieved = retriever.retrieve(
                    row["question_fi"],
                    top_k=top_k,
                )
            prompt = build_prompt(row["question_fi"], route, retrieved)
            messages = [{"role": "user", "content": prompt}]
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                enable_thinking=False,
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
                "domain": row.get("domain"),
                "question_type": row.get("question_type"),
                "difficulty": row.get("difficulty"),
                "answerability": row.get("answerability"),
                "question_fi": row["question_fi"],
                "gold_answer_fi": row.get("gold_answer_fi"),
                "gold_citations": row.get("gold_citations"),
                "prediction_fi": prediction,
                "model_path": str(args.model_path),
                "adapter_path": str(args.adapter_path) if args.adapter_path else None,
                "retrieval_method": retrieval_method,
                "retrieval_backend": args.retrieval_backend,
                "retrieval_preset": args.retrieval_preset,
                "retrieval_route": route,
                "retrieval_top_k": top_k,
                "retrieval_top_k_mode": "fixed" if args.fixed_top_k > 0 else "dynamic",
                "retrieved_chunks": [
                    {
                        "rank": rank,
                        "score": round(hit.score, 4),
                        "route": getattr(hit, "route", route),
                        "chunk_id": hit.row.get("chunk_id"),
                        "chunk_kind": hit.row.get("chunk_kind"),
                        "split": hit.row.get("split"),
                        "domain": hit.row.get("domain"),
                        "doc_number": hit.row.get("doc_number"),
                        "citation": hit.row.get("citation"),
                        "full_citation": hit.row.get("full_citation"),
                        "score_breakdown": getattr(hit, "score_breakdown", {}),
                    }
                    for rank, hit in enumerate(retrieved, start=1)
                ],
            }
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            if idx % 10 == 0 or idx == len(rows):
                print(json.dumps({"progress": idx, "total": len(rows), "last_id": row["id"]}, ensure_ascii=False), flush=True)

    print(
        json.dumps(
            {
                "predictions": str(args.output_jsonl),
                "count": len(rows),
                "model_path": str(args.model_path),
                "adapter_path": str(args.adapter_path) if args.adapter_path else None,
                "chunks_jsonl": str(args.chunks_jsonl),
                "retrieval_backend": args.retrieval_backend,
                "retrieval_preset": args.retrieval_preset,
                "retrieval_method": retrieval_method,
                "fixed_top_k": args.fixed_top_k,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
