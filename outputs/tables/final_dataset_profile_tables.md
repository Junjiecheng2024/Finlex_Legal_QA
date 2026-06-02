# Final Dataset Profile Tables

This file supports the dataset profiling and isolation description in Chapter 3, and can serve as a source for main-text or appendix tables.

## Table 3-1 Overview of main training datasets

| Dataset | Rows | Main Task Mix | Avg Prompt Words | Avg Answer Words | Citation Coverage | Avg Citations / Row | Cleaning / Construction Retention |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| LawInstruct-fi trainable | 911 | summarization only | 679.3 | 525.4 | 0.00% | 0.00 | 911 / 965 = 94.40% kept after trainability filtering |
| Finlex cleaned_v8 full | 22103 | 7-task full pool | 31.6 | 30.2 | 100.00% | 1.53 | 22103 / 22139 = 99.84% kept after final cleaning |
| Finlex 5k | 5000 | balanced subset of 7-task full pool | 31.4 | 30.3 | 100.00% | 1.53 | 5000 / 22103 = 22.62% stratified subset of cleaned pool |
| Finlex 20k | 20000 | balanced subset of 7-task full pool | 31.6 | 30.2 | 100.00% | 1.53 | 20000 / 22103 = 90.49% stratified subset of cleaned pool |
| LawInstruct + Finlex | 23014 | Finlex 7-task pool + LawInstruct summarization | 57.2 | 49.8 | 96.04% | 1.47 | direct concatenation of 911 LawInstruct + 22103 Finlex rows; duplicate_ids = 0 |
| RAG-SFT | 21890 | retrieval-aware augmentation of Finlex 20k | 376.8 | 30.6 | 100.00% | 1.49 | 20000 base rows + 1511 refusal upsampling + 379 temporal-insufficient additions = 21890 |

Notes:
- `Avg Prompt Words` and `Avg Answer Words` are computed from whitespace tokenization of the `prompt` and `answer` fields in the JSONL.
- `Citation Coverage` is the proportion of samples with a non-empty `gold_citations` field. LawInstruct-fi is EU-document summarization data, so this column is `0%`.
- `RAG-SFT`'s prompt length increases substantially because the training input explicitly concatenates the top-k retrieval context.

## Table 3-2 Task-type distribution of main datasets

| Dataset | Summ. | Fact | Grounded | Scenario | Localization | Temporal | Refusal | Multi-turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LawInstruct-fi trainable | 911 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Finlex cleaned_v8 full | 0 | 4632 | 4469 | 5124 | 4125 | 419 | 1670 | 1664 |
| Finlex 5k | 0 | 1048 | 1011 | 1159 | 933 | 95 | 378 | 376 |
| Finlex 20k | 0 | 4191 | 4044 | 4637 | 3732 | 379 | 1511 | 1506 |
| LawInstruct + Finlex | 911 | 4632 | 4469 | 5124 | 4125 | 419 | 1670 | 1664 |
| RAG-SFT | 0 | 4191 | 4044 | 4637 | 3732 | 758 | 3022 | 1506 |

Observations ready for the main text:
- `LawInstruct-fi` is effectively a single-`summarization` task set, which is direct evidence that its supervision objective is misaligned with Finlex-Instruct.
- `Finlex cleaned_v8 full` and `Finlex 5k/20k` all keep the same `7`-task structure and differ only in sampling scale.
- Compared with `Finlex 20k`, `RAG-SFT` substantially increases `answerability_refusal` and `temporal_sensitivity` samples, used to repair the refusal / temporal regression of retrieval-aware training.

## Table 3-3 Benchmark and law-level isolation statistics

| Item | Value |
| --- | ---: |
| Total Finlex laws in split manifest | 42 |
| Train laws | 18 |
| Validation laws | 6 |
| Test-only reserved laws | 18 |
| Total sections in split manifest | 2732 |
| Train sections | 913 |
| Validation sections | 159 |
| Test-only sections | 1660 |
| Distinct source laws in Finlex SFT train pool | 18 |
| Distinct source laws in final benchmark | 18 |
| Train-law ∩ Benchmark-law overlap | 0 |

Notes:
- All benchmark-reserved laws are marked `test-only` and explicitly carry `sft_usage = forbidden` in `final_testset_law_pool.json`.
- RAG evaluation is allowed to access these held-out laws, because this study evaluates the ability to "retrieve current legal materials at runtime," not closed-book memorization.
- The study therefore uses a setting that is strictly held out at the parametric-memory level but open at the runtime-knowledge-access level.
