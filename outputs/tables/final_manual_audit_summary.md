# Final Manual Audit Summary

This table supports the manual-audit section of Chapter 5. The primary record file is `manual_audit/42item_manual_record.csv`.

## Sample design and scope notes

- Sample size: `42`
- Sample type: disagreement-driven targeted audit, not random sampling
- Systems compared:
  - `base = Base + RAG`
  - `finlex = Finlex 20k + RAG`
  - `ragsft = RAG-SFT + RAG`
- Domain distribution: `14` each for `employment / housing / welfare`
- `should_refuse` items: `10`

Additional caveat:

- The current `42item_manual_record.csv` is a consolidated record of expert judgments.
- Because the audit records were written back into the table during consolidation, the thesis describes this as a "consolidated manual-audit record" or "expert review record" rather than a strict double-blind multi-annotator evaluation.

## 1. Manual label distribution

| System | Correct | Partial | Incorrect | Partial-or-Better |
| --- | ---: | ---: | ---: | ---: |
| Base + RAG | 21 | 18 | 3 | 39 |
| Finlex 20k + RAG | 33 | 5 | 4 | 38 |
| RAG-SFT + RAG | 30 | 10 | 2 | 40 |

## 2. Manual-best system distribution

| System | Manual Best Count |
| --- | ---: |
| Base + RAG | 12 |
| Finlex 20k + RAG | 18 |
| RAG-SFT + RAG | 12 |

## 3. Automatic-evaluation bias indicators

| Indicator | Base + RAG | Finlex 20k + RAG | RAG-SFT + RAG |
| --- | ---: | ---: | ---: |
| auto_overrated | 4 | 2 | 1 |
| auto_underrated | 10 | 26 | 26 |
| citation_missing_but_semantically_ok | 4 | 17 | 12 |
| refusal_semantically_ok_but_regex_missed | 5 | 7 | 9 |
| supported_expansion | 13 | 9 | 8 |
| unsupported_expansion | 3 | 0 | 2 |

Two global observations:

- `retrieval_did_most_of_the_work = yes` for `28 / 42` items.
- `format_hit = yes` for `12 / 42` items.

## 4. Where manual-best judgments concentrate by task

| Slice | Base + RAG | Finlex 20k + RAG | RAG-SFT + RAG |
| --- | ---: | ---: | ---: |
| fact_definition | 2 | 1 | 3 |
| grounded_answer | 3 | 5 | 3 |
| statute_localization | 1 | 1 | 2 |
| temporal_sensitivity | 3 | 5 | 2 |
| scenario_application | 3 | 6 | 2 |
| should_refuse | 3 | 4 | 3 |

## Suggested interpretation

- On these `42` items, `Finlex 20k + RAG` is the system most often judged best under manual review (18/42).
- `Finlex 20k + RAG` and `RAG-SFT + RAG` are each underrated by automatic evaluation `26` times, far more than `Base + RAG`'s `10`; the "semantically correct but citation not explicit" cases concentrate on `Finlex` (`17`) and `RAG-SFT` (`12`).
- Of the `12` items where `Base + RAG` is auto-best, only `4` remain judged best after manual review; the other `8` are reassigned to `Finlex` (`7`) or `RAG-SFT` (`1`).
- `Finlex 20k + RAG` gets the most manual-best judgments on `scenario_application` (`6/11`), `grounded_answer` (`5/11`), `temporal_sensitivity` (`5/10`), and `should_refuse` (`4/10`).
- `RAG-SFT + RAG` gets slightly more manual-best judgments on `fact_definition` (`3/6`) and `statute_localization` (`2/4`), consistent with its citation/localization orientation.
