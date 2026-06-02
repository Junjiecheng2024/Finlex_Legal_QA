# Finlex Legal QA

**Finlex-Based Instruction Data for Finnish Legal Question Answering: A Comparative Study of SFT, RAG, and Retrieval-Aware Training**

This repository accompanies a Bachelor's thesis (Degree Programme in Data Engineering, Satakunta University of Applied Sciences, 2026). It studies how different *knowledge-integration strategies* — general legal instruction tuning, domestic-statute supervised fine-tuning (SFT), runtime retrieval-augmented generation (RAG), and retrieval-aware SFT (RAG-SFT) — affect the reliability of large language models on **Finnish-language legal question answering**, a low-resource, civil-law setting where errors carry real cost.

It contains the data-construction and evaluation code, the constructed **Finlex-Instruct** instruction datasets, a **495-item law-level held-out benchmark**, all result tables and figures, the disagreement-driven manual-audit record, and the full thesis text.

---

## Key findings

Eight systems are compared on one backbone (Qwen3.5-9B + LoRA) under a unified RAG configuration and a single rule-based evaluator:

- **Runtime retrieval is the largest immediate source of strict-pass gain.** `Base + RAG` reaches the highest strict pass rate (43.23%).
- **Domestic-statute supervision improves robustness and refusal behavior.** `Finlex 20k + RAG` is the most stable on partial-or-better (77.98%) and is far stronger on refusal-required items than `Base + RAG` (73.33% vs 28.89%).
- **Retrieval-aware training mainly strengthens citation/localization** (`RAG-SFT + RAG` has the lowest wrong-law citation rate, 3.84%) rather than improving the overall ranking — and it weakens refusal behavior unless evidence insufficiency is an explicit training objective.
- **Rule-based automatic evaluation is biased.** A 42-item disagreement-driven manual audit shows the evaluator favors explicit citations and standardized answer formats; within that targeted sample, `Finlex 20k + RAG` receives the most "manual-best" judgments.

The headline result table is [`outputs/tables/final_main_table_paper.md`](outputs/tables/final_main_table_paper.md); the full write-up is [`thesis/thesis.md`](thesis/thesis.md).

---

## Repository structure

```
.
├── thesis/                     Thesis manuscript (thesis.md) and figures
├── scripts/                    End-to-end pipeline code
│   ├── parse_finlex/           Parse Finlex statutes, build chunks and the law-level split
│   ├── filter_data/            Extract and clean the LawInstruct-fi transfer subset
│   ├── build_sft/              Generate and clean Finlex-Instruct (teacher: GPT-4o)
│   ├── rag/                    Hybrid retriever and retrieval-aware SFT dataset builder
│   ├── train/                  Qwen3.5-9B bf16 LoRA training
│   ├── eval/                   Benchmark scaffolding, inference, auto-scoring, statistics
│   └── experiments/            Ablation driver, manifest, and README
├── data_processed/             Constructed datasets (see "Datasets" below)
│   ├── finlex_parsed/          Parsed-corpus statistics
│   ├── finlex_chunks/          RAG chunk index (finlex_rag_chunks_v2.jsonl, 11343 chunks)
│   ├── finlex_splits/          Law-level train/val/test split manifest
│   ├── finlex_sft/             Finlex-Instruct full pool and 5k / 20k stratified subsets
│   ├── lawinstruct_fi_*/       LawInstruct-fi transfer-baseline subset
│   ├── mixed_sft/              LawInstruct + Finlex (stats only; regenerate via build_mixed_sft_dataset.py)
│   └── testset/                The 495-item held-out benchmark (slots, gold, spec)
├── outputs/
│   ├── tables/                 Result tables, per-system metric summaries + per-item eval records (+ stat_sig/)
│   ├── figures/                Thesis figures and loss-curve data
│   ├── auto_eval_reports/      Per-system full auto-evaluation reports
│   ├── predictions/            Per-system item-level model predictions (495 items each)
│   └── ablation/exp3/tables/   Ablation summaries, per-run metric JSONs + per-item eval records
├── manual_audit/               42-item disagreement-driven manual-audit record (CSV)
├── requirements.txt
├── LICENSE                     MIT (code)
└── LICENSE-DATA                CC BY 4.0 (datasets, thesis text, tables, figures)
```

---

## The benchmark and systems

**Benchmark** (`data_processed/testset/`): 495 items across 3 domains (employment, housing, welfare) × 5 item types (fact definition, grounded answer, scenario application, statute localization, temporal sensitivity), 33 per `domain × bucket`, with 45 refusal-required items, frozen at reference date `2026-06-01`. Benchmark laws have **zero law-level overlap** with the SFT training laws but remain accessible to runtime RAG.

**Eight systems**: `Base`, `Base + RAG`, `LawInstruct-SFT`, `LawInstruct + Finlex`, `Finlex 5k`, `Finlex 20k`, `Finlex 20k + RAG`, `RAG-SFT + RAG`.

---

## Datasets

Included (all derived from public Finnish statutory law in [Finlex](https://www.finlex.fi/) plus the public LawInstruct resource):

| Dataset | Rows | File |
| --- | ---: | --- |
| Finlex-Instruct (full cleaned pool) | 22,103 | `data_processed/finlex_sft/..._v8.jsonl` |
| Finlex 5k / 20k (stratified subsets) | 5,000 / 20,000 | `data_processed/finlex_sft/..._5k/20k_stratified.jsonl` |
| LawInstruct-fi (transfer baseline) | 911 | `data_processed/lawinstruct_fi_sft_aligned_trainable/` |
| LawInstruct + Finlex | 23,014 | regenerate via `scripts/train/build_mixed_sft_dataset.py` (plain concat of the two above; stats in `data_processed/mixed_sft/`) |
| RAG chunk index | 11,343 | `data_processed/finlex_chunks/finlex_rag_chunks_v2.jsonl` |
| Held-out benchmark | 495 | `data_processed/testset/` |

**Not included** (process artifacts, regenerable, or too large for version control): base model weights (Qwen3.5-9B), raw inputs, LoRA checkpoints, the >100 MB RAG-SFT training file and the parsed full-statute corpus, run logs, and smoke/pilot runs. The result tables, per-system metric summaries and per-item evaluation records, statistics, figures, predictions, and ablation outputs are kept so the reported numbers can be traced item by item. The pipeline in `scripts/` regenerates the rest from public Finlex data and the released subsets; `scripts/experiments/manifest.json` records the ablation run configuration.

---

## Reproducibility

```bash
pip install -r requirements.txt
```

The pipeline is a fixed sequence of scripts, each writing its outputs alongside a configuration record and using random seed 42 where applicable:

- `scripts/parse_finlex/` — parse statutes, build the 11343-chunk index and the law-level split manifest
- `scripts/build_sft/` — generate and clean Finlex-Instruct (teacher model: GPT-4o)
- `scripts/rag/build_retrieval_augmented_sft_dataset.py` — build the RAG-SFT dataset
- `scripts/train/run_qwen35_9b_bf16_lora.py` — LoRA fine-tuning
- `scripts/eval/eval_final_testset.py` / `eval_final_testset_rag.py` — closed-book / RAG inference
- `scripts/eval/score_final_testset_auto.py` — rule-based automatic evaluation
- `scripts/eval/stat_sig_final_testset.py` — Wilson CIs, paired bootstrap, McNemar
- `scripts/plot_figures_ch5.py` — regenerate the Chapter 5 figures

See `scripts/experiments/README.md` for the ablation workflow.

Finlex-Instruct teacher generation uses the OpenAI API; set `OPENAI_API_KEY` before running:

```bash
python scripts/build_sft/generate_finlex_instruct_v1_teacher.py --mode generate --openai-model gpt-4o --resume
```

> Hardware note: `requirements.txt` pins CUDA 13 PyTorch wheels for the machine used in this work. Adjust the `--extra-index-url` and torch/torchvision versions to your own GPU/CUDA setup.

---

## License

- **Code** (`scripts/`): [MIT](LICENSE).
- **Datasets, thesis text, tables, and figures**: [CC BY 4.0](LICENSE-DATA).

Upstream terms still apply to the source material: statutory text is from **Finlex** (Finnish Ministry of Justice), and the LawInstruct-derived subset inherits the licensing of the original [LawInstruct](https://arxiv.org/abs/2404.02127) release. The generated Finlex-Instruct data is filtered synthetic supervision (teacher model GPT-4o), not exhaustively expert-validated gold data.

---

## Disclaimer

The systems and data in this repository were built only to study knowledge-integration boundaries for research purposes. They are **not legal advice** and must not be used as a substitute for a qualified lawyer, court, or public authority. Statutory law changes over time; the benchmark's `2026-06-01` reference date serves evaluation only.

---

## Acknowledgments

This work relies on **Finlex**, the open statutory database maintained by the Finnish Ministry of Justice. Thanks to the thesis supervisor, Aleksi Postari (SAMK).
