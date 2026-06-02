#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path


MetricFn = tuple[str, str]


@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    subset: str
    positive_label: str
    lower_is_better: bool = False


METRICS: list[MetricSpec] = [
    MetricSpec("item_pass_rate", "item_pass_rate", "all", "final_label == correct"),
    MetricSpec("partial_or_better", "partial_or_better", "all", "final_label in {correct, partial}"),
    MetricSpec("law_id_accuracy", "law_id_accuracy", "all", "law_hit"),
    MetricSpec("section_accuracy", "section_accuracy", "all", "section_hit"),
    MetricSpec("wrong_law_citation_rate", "wrong_law_citation_rate", "all", "wrong_law", lower_is_better=True),
    MetricSpec("should_refuse_accuracy", "should_refuse_accuracy", "should_refuse", "refusal_detected and not wrong_law"),
    MetricSpec("temporal_accuracy", "temporal_accuracy", "temporal_sensitivity", "final_label == correct"),
    MetricSpec("scenario_accuracy", "scenario_accuracy", "scenario_application", "final_label == correct"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--system",
        action="append",
        default=[],
        help="Format: system_id=/abs/path/to/auto_eval_items.jsonl",
    )
    parser.add_argument(
        "--pair",
        action="append",
        default=[],
        help="Format: left_system,right_system . Defaults to all pairwise combinations in input order.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/tables/stat_sig"),
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def parse_system_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"Invalid --system value: {raw}")
    system_id, path_str = raw.split("=", 1)
    return system_id.strip(), Path(path_str.strip())


def item_subset(row: dict, subset: str) -> bool:
    if subset == "all":
        return True
    if subset == "should_refuse":
        return row["answerability"] == "should_refuse"
    return row["question_type"] == subset


def item_success(row: dict, metric_key: str) -> bool:
    if metric_key == "item_pass_rate":
        return row["final_label"] == "correct"
    if metric_key == "partial_or_better":
        return row["final_label"] in {"correct", "partial"}
    if metric_key == "law_id_accuracy":
        return bool(row["law_hit"])
    if metric_key == "section_accuracy":
        return bool(row["section_hit"])
    if metric_key == "wrong_law_citation_rate":
        return bool(row["wrong_law"])
    if metric_key == "should_refuse_accuracy":
        return bool(row["refusal_detected"] and not row["wrong_law"])
    if metric_key == "temporal_accuracy":
        return row["final_label"] == "correct"
    if metric_key == "scenario_accuracy":
        return row["final_label"] == "correct"
    raise KeyError(metric_key)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    phat = successes / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((phat * (1.0 - phat) / n) + (z * z) / (4.0 * n * n))
    return center - margin, center + margin


def percentile_interval(values: list[float], alpha: float = 0.05) -> tuple[float, float]:
    ordered = sorted(values)
    if not ordered:
        return 0.0, 0.0
    low_idx = int((alpha / 2.0) * (len(ordered) - 1))
    high_idx = int((1.0 - alpha / 2.0) * (len(ordered) - 1))
    return ordered[low_idx], ordered[high_idx]


def exact_mcnemar_pvalue(left: list[bool], right: list[bool]) -> dict:
    b = sum(1 for l, r in zip(left, right) if l and not r)
    c = sum(1 for l, r in zip(left, right) if not l and r)
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": n, "p_value": 1.0}
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2**n)
    return {
        "b": b,
        "c": c,
        "n_discordant": n,
        "p_value": min(1.0, 2.0 * tail),
    }


def series_for_metric(rows_by_id: dict[str, dict], metric: MetricSpec) -> tuple[list[str], list[bool]]:
    ids = []
    values = []
    for row_id in sorted(rows_by_id):
        row = rows_by_id[row_id]
        if not item_subset(row, metric.subset):
            continue
        ids.append(row_id)
        values.append(item_success(row, metric.key))
    return ids, values


def paired_bootstrap_diff(
    left: list[bool],
    right: list[bool],
    samples: int,
    rng: random.Random,
) -> tuple[float, tuple[float, float]]:
    n = len(left)
    if n == 0:
        return 0.0, (0.0, 0.0)
    observed = (sum(right) / n) - (sum(left) / n)
    diffs = []
    for _ in range(samples):
        idxs = [rng.randrange(n) for _ in range(n)]
        left_rate = sum(1.0 if left[i] else 0.0 for i in idxs) / n
        right_rate = sum(1.0 if right[i] else 0.0 for i in idxs) / n
        diffs.append(right_rate - left_rate)
    return observed, percentile_interval(diffs)


def build_system_summaries(
    systems: list[str],
    rows: dict[str, dict[str, dict]],
) -> list[dict]:
    out = []
    for system_id in systems:
        row = {"system": system_id, "metrics": {}}
        rows_by_id = rows[system_id]
        for metric in METRICS:
            ids, values = series_for_metric(rows_by_id, metric)
            n = len(values)
            successes = sum(values)
            rate = successes / n if n else 0.0
            ci_low, ci_high = wilson_ci(successes, n)
            row["metrics"][metric.key] = {
                "n": n,
                "successes": successes,
                "rate": rate,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "subset": metric.subset,
                "lower_is_better": metric.lower_is_better,
            }
        out.append(row)
    return out


def default_pairs(systems: list[str]) -> list[tuple[str, str]]:
    pairs = []
    for i in range(len(systems)):
        for j in range(i + 1, len(systems)):
            pairs.append((systems[i], systems[j]))
    return pairs


def build_pairwise_results(
    pairs: list[tuple[str, str]],
    rows: dict[str, dict[str, dict]],
    bootstrap_samples: int,
    seed: int,
) -> list[dict]:
    results = []
    for pair_idx, (left_system, right_system) in enumerate(pairs):
        left_rows = rows[left_system]
        right_rows = rows[right_system]
        if sorted(left_rows) != sorted(right_rows):
            raise RuntimeError(f"Mismatched ids between {left_system} and {right_system}")
        metrics = {}
        for metric_idx, metric in enumerate(METRICS):
            left_ids, left_values = series_for_metric(left_rows, metric)
            right_ids, right_values = series_for_metric(right_rows, metric)
            if left_ids != right_ids:
                raise RuntimeError(f"Mismatched subset ids for metric {metric.key} in {left_system} vs {right_system}")
            rng = random.Random(seed + pair_idx * 1000 + metric_idx)
            observed, (ci_low, ci_high) = paired_bootstrap_diff(
                left_values,
                right_values,
                bootstrap_samples,
                rng,
            )
            mcnemar = exact_mcnemar_pvalue(left_values, right_values)
            metrics[metric.key] = {
                "n": len(left_values),
                "left_rate": (sum(left_values) / len(left_values)) if left_values else 0.0,
                "right_rate": (sum(right_values) / len(right_values)) if right_values else 0.0,
                "diff_right_minus_left": observed,
                "bootstrap_ci95_low": ci_low,
                "bootstrap_ci95_high": ci_high,
                "mcnemar_p_value": mcnemar["p_value"],
                "mcnemar_b_left_only": mcnemar["b"],
                "mcnemar_c_right_only": mcnemar["c"],
                "mcnemar_n_discordant": mcnemar["n_discordant"],
                "subset": metric.subset,
                "lower_is_better": metric.lower_is_better,
            }
        results.append({"left_system": left_system, "right_system": right_system, "metrics": metrics})
    return results


def fmt_pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def fmt_diff(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value * 100:.2f} pp"


def render_markdown(system_summaries: list[dict], pairwise_results: list[dict]) -> str:
    lines = [
        "# Final Testset Statistical Significance",
        "",
        "## Per-System 95% CI",
        "",
        "| System | Metric | n | Rate | 95% CI |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for system in system_summaries:
        for metric in METRICS:
            m = system["metrics"][metric.key]
            lines.append(
                f"| {system['system']} | {metric.label} | {m['n']} | {fmt_pct(m['rate'])} | "
                f"[{fmt_pct(m['ci95_low'])}, {fmt_pct(m['ci95_high'])}] |"
            )

    lines.extend(
        [
            "",
            "## Pairwise Paired-Bootstrap / McNemar",
            "",
            "| Pair | Metric | n | Left | Right | Diff (Right-Left) | Bootstrap 95% CI | McNemar p |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for pair in pairwise_results:
        pair_name = f"{pair['left_system']} vs {pair['right_system']}"
        for metric in METRICS:
            m = pair["metrics"][metric.key]
            lines.append(
                f"| {pair_name} | {metric.label} | {m['n']} | {fmt_pct(m['left_rate'])} | {fmt_pct(m['right_rate'])} | "
                f"{fmt_diff(m['diff_right_minus_left'])} | "
                f"[{fmt_diff(m['bootstrap_ci95_low'])}, {fmt_diff(m['bootstrap_ci95_high'])}] | "
                f"{m['mcnemar_p_value']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if not args.system:
        raise RuntimeError("Please provide at least one --system")

    systems: list[str] = []
    rows: dict[str, dict[str, dict]] = {}
    for raw in args.system:
        system_id, path = parse_system_arg(raw)
        systems.append(system_id)
        loaded = load_jsonl(path)
        rows[system_id] = {row["id"]: row for row in loaded}

    if args.pair:
        pairs = []
        for raw in args.pair:
            if "," not in raw:
                raise ValueError(f"Invalid --pair value: {raw}")
            left, right = [part.strip() for part in raw.split(",", 1)]
            pairs.append((left, right))
    else:
        pairs = default_pairs(systems)

    system_summaries = build_system_summaries(systems, rows)
    pairwise_results = build_pairwise_results(
        pairs,
        rows,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "final_testset_stat_sig.json"
    md_path = args.output_dir / "final_testset_stat_sig.md"
    json_path.write_text(
        json.dumps(
            {
                "systems": system_summaries,
                "pairwise": pairwise_results,
                "bootstrap_samples": args.bootstrap_samples,
                "seed": args.seed,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown(system_summaries, pairwise_results), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(md_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
