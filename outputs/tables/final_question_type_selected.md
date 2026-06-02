# Final Question-Type Comparison

This table keeps only `5` representative system lines for the item-type analysis in Chapter 5. Selection rationale:

- `Base`: closed-book backbone
- `Base + RAG`: pure runtime retrieval augmentation
- `Finlex 20k`: domestic-law closed-book SFT
- `Finlex 20k + RAG`: plain SFT + strong RAG
- `RAG-SFT + RAG`: retrieval-aware SFT + strong RAG

## Pass Rate By Question Type

| System | fact_definition | statute_localization | grounded_answer | scenario_application | temporal_sensitivity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0.0000 | 0.0000 | 0.0404 | 0.0000 | 0.0202 |
| Base + RAG | 0.4141 | 0.8788 | 0.3535 | 0.2626 | 0.2525 |
| Finlex 20k | 0.0000 | 0.0000 | 0.0303 | 0.0000 | 0.0707 |
| Finlex 20k + RAG | 0.1212 | 0.7374 | 0.1414 | 0.1111 | 0.1919 |
| RAG-SFT + RAG | 0.0808 | 0.8889 | 0.1313 | 0.1313 | 0.1111 |

## Partial-Or-Better By Question Type

| System | fact_definition | statute_localization | grounded_answer | scenario_application | temporal_sensitivity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 0.1010 | 0.0404 | 0.1212 | 0.0909 | 0.1010 |
| Base + RAG | 0.6667 | 0.9495 | 0.7374 | 0.6465 | 0.6263 |
| Finlex 20k | 0.3131 | 0.0101 | 0.3939 | 0.2727 | 0.2828 |
| Finlex 20k + RAG | 0.7475 | 0.8384 | 0.8283 | 0.7374 | 0.7475 |
| RAG-SFT + RAG | 0.7475 | 0.9091 | 0.7475 | 0.7374 | 0.5758 |

## Suggested interpretation

- `RAG` improves `statute_localization` most clearly, and this line is very stable across all systems (`RAG-SFT + RAG` reaches `0.8889` strict pass rate on this type, slightly above `Base + RAG`'s `0.8788`).
- `Base + RAG` almost dominates the strict pass rate on `fact_definition` and `statute_localization` in auto-eval, fitting the interpretation that retrieval first solves easy-to-ground questions.
- `Finlex 20k + RAG` overtakes `Base + RAG` on four of five item types on the `partial_or_better` side (only `statute_localization` is slightly lower), and is clearly more stable on `grounded_answer` and `temporal_sensitivity`.
- Within the SFT system lines, `RAG-SFT + RAG`'s `scenario_application` pass rate is slightly above plain `Finlex 20k + RAG` (`0.1313` vs `0.1111`), and it reaches `0.9091` on `statute_localization` `partial_or_better`, showing that retrieval-aware training's gains lean toward citation/localization rather than overall throughput.
