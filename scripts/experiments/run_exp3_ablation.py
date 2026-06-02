#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def quote_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def run_command(cmd: list[str], execute: bool) -> None:
    print(quote_cmd(cmd))
    if execute:
        subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list")

    build_parser = subparsers.add_parser("build-datasets")
    build_parser.add_argument("--dataset-id", action="append", default=[])
    build_parser.add_argument("--execute", action="store_true")

    retrieval_parser = subparsers.add_parser("run-retrieval")
    retrieval_parser.add_argument("--system", action="append", default=[])
    retrieval_parser.add_argument("--run-id", action="append", default=[])
    retrieval_parser.add_argument("--max-questions", type=int, default=0)
    retrieval_parser.add_argument("--question-offset", type=int, default=0)
    retrieval_parser.add_argument("--execute", action="store_true")

    train_parser = subparsers.add_parser("train-rag-sft")
    train_parser.add_argument("--system", action="append", default=[])
    train_parser.add_argument("--max-samples", type=int, default=0)
    train_parser.add_argument("--max-steps", type=int, default=-1)
    train_parser.add_argument("--execute", action="store_true")

    rag_eval_parser = subparsers.add_parser("run-rag-sft")
    rag_eval_parser.add_argument("--system", action="append", default=[])
    rag_eval_parser.add_argument("--max-questions", type=int, default=0)
    rag_eval_parser.add_argument("--question-offset", type=int, default=0)
    rag_eval_parser.add_argument("--execute", action="store_true")

    summary_parser = subparsers.add_parser("summarize")
    summary_parser.add_argument("--execute", action="store_true")

    return parser.parse_args()


def retrieval_prediction_path(output_root: Path, system_id: str, run_id: str) -> Path:
    return output_root / "predictions" / f"exp3_retrieval_{system_id}_{run_id}.jsonl"


def select_ids(items: list[dict], requested: list[str]) -> list[dict]:
    if not requested:
        return list(items)
    requested_set = set(requested)
    return [item for item in items if item["id"] in requested_set]


def build_dataset_cmds(manifest: dict, dataset_ids: list[str]) -> list[list[str]]:
    datasets = select_ids(manifest["rag_sft_ablation"]["datasets"], dataset_ids)
    cmds: list[list[str]] = []
    builder = REPO_ROOT / "scripts" / "rag" / "build_retrieval_augmented_sft_dataset.py"
    for dataset in datasets:
        cmd = [
            sys.executable,
            str(builder),
            "--input-jsonl",
            dataset["input_jsonl"],
            "--chunks-jsonl",
            dataset["chunks_jsonl"],
            "--output-jsonl",
            dataset["output_jsonl"],
            "--top-k",
            str(dataset["top_k"]),
            "--oracle-mode",
            dataset["oracle_mode"],
            "--refusal-oversample-factor",
            str(dataset["refusal_oversample_factor"]),
        ]
        if dataset["allowed_chunk_splits"]:
            cmd.extend(["--allowed-chunk-splits", *dataset["allowed_chunk_splits"]])
        if dataset["add_temporal_insufficient"]:
            cmd.append("--add-temporal-insufficient")
        cmds.append(cmd)
    return cmds


def build_retrieval_cmds(
    manifest: dict,
    system_ids: list[str],
    run_ids: list[str],
    max_questions: int,
    question_offset: int,
) -> list[list[str]]:
    defaults = manifest["defaults"]
    output_root = Path(defaults["ablation_output_root"])
    eval_script = defaults["rag_eval_script"]
    score_script = defaults["score_script"]
    systems = select_ids(manifest["retrieval_ablation"]["systems"], system_ids)
    runs = select_ids(manifest["retrieval_ablation"]["runs"], run_ids)
    cmds: list[list[str]] = []

    for system in systems:
        for run in runs:
            pred_path = retrieval_prediction_path(output_root, system["id"], run["id"])
            chunks_jsonl = run.get("chunks_jsonl", defaults["chunks_jsonl"])
            retrieval_backend = run.get("retrieval_backend", "hybrid")
            eval_cmd = [
                sys.executable,
                eval_script,
                "--model-path",
                system["model_path"],
                "--chunks-jsonl",
                chunks_jsonl,
                "--testset-jsonl",
                defaults["testset_jsonl"],
                "--output-jsonl",
                str(pred_path),
                "--retrieval-backend",
                retrieval_backend,
                "--retrieval-preset",
                run["retrieval_preset"],
                "--question-offset",
                str(question_offset),
            ]
            if system["adapter_path"]:
                eval_cmd.extend(["--adapter-path", system["adapter_path"]])
            if run["fixed_top_k"] > 0:
                eval_cmd.extend(["--fixed-top-k", str(run["fixed_top_k"])])
            if max_questions > 0:
                eval_cmd.extend(["--max-questions", str(max_questions)])
            score_cmd = [
                sys.executable,
                score_script,
                "--testset-jsonl",
                defaults["testset_jsonl"],
                "--predictions-jsonl",
                str(pred_path),
                "--output-dir",
                str(output_root / "tables"),
            ]
            cmds.append(eval_cmd)
            if max_questions == 0 and question_offset == 0:
                cmds.append(score_cmd)
    return cmds


def build_train_cmds(
    manifest: dict,
    system_ids: list[str],
    max_samples: int,
    max_steps: int,
) -> list[list[str]]:
    defaults = manifest["defaults"]
    base_args = defaults["train_args"]
    train_script = defaults["train_script"]
    systems = [
        system
        for system in select_ids(manifest["rag_sft_ablation"]["systems"], system_ids)
        if not system["reuse_existing"]
    ]
    cmds: list[list[str]] = []

    for system in systems:
        cmd = [
            sys.executable,
            train_script,
            "--model-path",
            defaults["model_path"],
            "--train-jsonl",
            system["train_jsonl"],
            "--output-dir",
            system["adapter_path"],
            "--max-length",
            str(base_args["max_length"]),
            "--num-train-epochs",
            str(base_args["num_train_epochs"]),
            "--batch-size",
            str(base_args["batch_size"]),
            "--grad-accum",
            str(base_args["grad_accum"]),
            "--learning-rate",
            str(base_args["learning_rate"]),
            "--warmup-ratio",
            str(base_args["warmup_ratio"]),
            "--weight-decay",
            str(base_args["weight_decay"]),
            "--logging-steps",
            str(base_args["logging_steps"]),
            "--save-strategy",
            base_args["save_strategy"],
            "--save-steps",
            str(base_args["save_steps"]),
            "--save-total-limit",
            str(base_args["save_total_limit"]),
            "--seed",
            str(base_args["seed"]),
            "--lora-r",
            str(base_args["lora_r"]),
            "--lora-alpha",
            str(base_args["lora_alpha"]),
            "--lora-dropout",
            str(base_args["lora_dropout"]),
        ]
        if max_samples > 0:
            cmd.extend(["--max-samples", str(max_samples)])
        if max_steps >= 0:
            cmd.extend(["--max-steps", str(max_steps)])
        cmds.append(cmd)
    return cmds


def build_rag_eval_cmds(
    manifest: dict,
    system_ids: list[str],
    max_questions: int,
    question_offset: int,
) -> list[list[str]]:
    defaults = manifest["defaults"]
    eval_script = defaults["rag_eval_script"]
    score_script = defaults["score_script"]
    systems = select_ids(manifest["rag_sft_ablation"]["systems"], system_ids)
    cmds: list[list[str]] = []

    for system in systems:
        eval_cmd = [
            sys.executable,
            eval_script,
            "--model-path",
            defaults["model_path"],
            "--adapter-path",
            system["adapter_path"],
            "--chunks-jsonl",
            defaults["chunks_jsonl"],
            "--testset-jsonl",
            defaults["testset_jsonl"],
            "--output-jsonl",
            system["prediction_jsonl"],
            "--retrieval-preset",
            "hybrid_full",
            "--question-offset",
            str(question_offset),
        ]
        if max_questions > 0:
            eval_cmd.extend(["--max-questions", str(max_questions)])
        score_cmd = [
            sys.executable,
            score_script,
            "--testset-jsonl",
            defaults["testset_jsonl"],
            "--predictions-jsonl",
            system["prediction_jsonl"],
            "--output-dir",
            str(Path(system["summary_json"]).parent),
        ]
        cmds.append(eval_cmd)
        if max_questions == 0 and question_offset == 0:
            cmds.append(score_cmd)
    return cmds


def print_targets(manifest: dict) -> None:
    print("Retrieval systems:")
    for system in manifest["retrieval_ablation"]["systems"]:
        print(f"  - {system['id']}: {system['label']}")
    print("Retrieval runs:")
    for run in manifest["retrieval_ablation"]["runs"]:
        print(f"  - {run['id']}: {run['label']}")
    print("RAG-SFT datasets:")
    for dataset in manifest["rag_sft_ablation"]["datasets"]:
        print(f"  - {dataset['id']}: {dataset['label']}")
    print("RAG-SFT systems:")
    for system in manifest["rag_sft_ablation"]["systems"]:
        kind = "existing" if system["reuse_existing"] else "new"
        print(f"  - {system['id']}: {system['label']} [{kind}]")


def main() -> None:
    args = parse_args()
    manifest = load_manifest()

    if args.command == "list":
        print_targets(manifest)
        return

    if args.command == "build-datasets":
        cmds = build_dataset_cmds(manifest, args.dataset_id)
        for cmd in cmds:
            run_command(cmd, args.execute)
        return

    if args.command == "run-retrieval":
        cmds = build_retrieval_cmds(
            manifest,
            args.system,
            args.run_id,
            args.max_questions,
            args.question_offset,
        )
        for cmd in cmds:
            run_command(cmd, args.execute)
        return

    if args.command == "train-rag-sft":
        cmds = build_train_cmds(
            manifest,
            args.system,
            args.max_samples,
            args.max_steps,
        )
        for cmd in cmds:
            run_command(cmd, args.execute)
        return

    if args.command == "run-rag-sft":
        cmds = build_rag_eval_cmds(
            manifest,
            args.system,
            args.max_questions,
            args.question_offset,
        )
        for cmd in cmds:
            run_command(cmd, args.execute)
        return

    if args.command == "summarize":
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "experiments" / "summarize_exp3_ablation.py"),
        ]
        run_command(cmd, args.execute)
        return


if __name__ == "__main__":
    main()
