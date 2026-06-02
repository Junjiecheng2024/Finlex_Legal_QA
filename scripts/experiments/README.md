# Exp3 Ablation

This directory packages the `exp3_ablation` experiments into a reproducible set, addressing two key questions:

1. In the `RAG` pipeline, how much do `legacy lexical baseline / BM25 / chargram / rerank / rerank signals / route-aware retrieval` each contribute.
2. Where the `RAG-SFT` gains come from: `oracle`, `refusal` oversampling, or `temporal-insufficient` synthetic samples.

## 1. Final experiment matrix

### 1.1 Retrieval component ablation

The main table is run on `Base` first, since it most directly reflects the contribution of runtime retrieval itself; `Finlex 20k` serves as an appendix robustness check.

| Run | Meaning | Notes |
| --- | --- | --- |
| `Legacy lexical baseline` | Old lexical baseline | `3097` coarse chunks, `lexical_bm25_like`, `top_k = 5` |
| `BM25 only` | BM25 only | Removes chargram, rerank, and route-aware retrieval |
| `Chargram only` | Character-level similarity only | Upper bound of pure character matching under low-resource morphology |
| `BM25 + chargram, no rerank` | BM25 + chargram, no rerank | First-stage recall only; no heading/stem/law/section bonus |
| `Hybrid rerank, no route-aware retrieval` | Hybrid + rerank, route-aware retrieval disabled | Fixed `top_k = 5`, temporal extra and route bonus off |
| `Hybrid rerank, no heading overlap` | Hybrid + rerank, no heading overlap | Role of heading-term overlap in provision ranking |
| `Hybrid rerank, no stem overlap` | Hybrid + rerank, no stem overlap | Help of stem-level matching for Finnish inflection |
| `Hybrid rerank, no route bonus` | Hybrid + rerank, no route bonus | Separates route-aware retrieval from route-aware scoring |
| `Hybrid rerank, similarity only` | Hybrid candidate set, final score on BM25 + chargram only | Checks whether the bonuses are really necessary |
| `Hybrid full` | Full formal RAG | Current formal configuration of the thesis |

### 1.2 RAG-SFT component ablation

Here `Finlex 20k + RAG` is the plain baseline and the current formal `RAG-SFT + RAG` is the endpoint, with three training-component variants in between.

| System | Meaning | Composition |
| --- | --- | --- |
| `Finlex 20k + RAG` | Plain SFT + RAG | No retrieval-aware training |
| `RAG-SFT no-oracle + RAG` | no-oracle | No oracle, no refusal duplication, no temporal synthetic |
| `RAG-SFT oracle-only + RAG` | oracle-only | Keeps only the `conditional oracle` |
| `RAG-SFT refusal-only + RAG` | refusal-only | `core + refusal oversampling` |
| `RAG-SFT temporal-only + RAG` | temporal-only | `core + temporal-insufficient synthetic` |
| `RAG-SFT + RAG` | Full formal configuration | Current formal version |

## 2. Recommended run order

If time is limited:

1. Run the 6 retrieval-component ablations on `Base`.
2. Build the four data variants `no_oracle / core (oracle-only) / refusal_only / temporal_only`.
3. Train and evaluate these 4 `RAG-SFT` variants.
4. If budget remains, run the `Finlex 20k` retrieval-component ablation as an appendix robustness check.

## 3. Commands

### 3.1 List all targets

```bash
python3 scripts/experiments/run_exp3_ablation.py list
```

### 3.2 Build the new RAG-SFT data variants

```bash
python3 scripts/experiments/run_exp3_ablation.py build-datasets --execute
```

### 3.3 Run the retrieval-component ablation

`Base` main table only:

```bash
python3 scripts/experiments/run_exp3_ablation.py run-retrieval \
  --system base \
  --execute
```

`Finlex 20k` appendix only:

```bash
python3 scripts/experiments/run_exp3_ablation.py run-retrieval \
  --system finlex20k \
  --execute
```

### 3.4 Train the new RAG-SFT variants

```bash
python3 scripts/experiments/run_exp3_ablation.py train-rag-sft --execute
```

### 3.5 Evaluate and auto-score the RAG-SFT component ablation

```bash
python3 scripts/experiments/run_exp3_ablation.py run-rag-sft --execute
```

### 3.6 Generate the summary table

```bash
python3 scripts/experiments/run_exp3_ablation.py summarize --execute
```

### 3.7 Run the full exp3 pipeline end to end

To chain dataset building, retrieval ablation, RAG-SFT training, evaluation, and summary:

```bash
scripts/experiments/run_exp3_pipeline.sh
```

Logs are written to:

- `outputs/ablation/exp3/logs/`

Summary files are written to:

- `outputs/ablation/exp3/tables/exp3_ablation_summary.md`
- `outputs/ablation/exp3/tables/exp3_ablation_summary.json`

## 4. How to write it up

### 4.1 Retrieval component ablation

This group mainly answers:

- Whether `BM25` and `chargram` are complementary.
- Whether the improvement from the old lexical baseline to the current `hybrid_full` comes from finer chunk granularity, character-level similarity, or reranking.
- Whether full `rerank` mainly improves `law_id_accuracy / section_accuracy` or also lifts overall pass rate.
- Whether `route-aware retrieval` mainly improves `temporal` and `statute_localization`.

### 4.2 RAG-SFT component ablation

This group mainly answers:

- Whether the `no_oracle -> oracle-only` change shows that oracle is the key source of the current `RAG-SFT` gains.
- Whether `oracle-only` already improves citation/localization.
- Whether `refusal oversampling` mainly lifts `should_refuse_accuracy`.
- Whether `temporal synthetic` mainly lifts `temporal_accuracy`.
- Whether the full `RAG-SFT` gain comes from the two augmentations together, rather than a single component scoring by chance.

### 4.3 Suggested main-text placement

- Two tables in the main text:
  - retrieval-component ablation on `Base`
  - RAG-SFT component ablation
- The `Finlex 20k` retrieval-component ablation goes to the appendix or Chapter 5 supplementary material.

## 5. Notes

- The whole ablation fixes the same benchmark, the same chunk version, and the same backbone.
- The retrieval-side ablation does not change the chunk files, only the retrieval pipeline, to avoid mixing chunking and retrieval.
- The `RAG-SFT` ablation uniformly uses the formal `hybrid_full` RAG, to avoid drift on both the training and retrieval sides at once.
