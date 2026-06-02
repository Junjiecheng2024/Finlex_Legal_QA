# Final Main Table For Paper

This is the main table recommended for Chapter 5. It keeps only the `8` system lines used in the main text.

| System | item_pass_rate | partial_or_better | law_id_accuracy | section_accuracy | wrong_law_citation_rate | should_refuse_accuracy | temporal_accuracy | scenario_accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.0121 | 0.0909 | 0.0081 | 0.0384 | 0.7657 | 0.1556 | 0.0202 | 0.0000 |
| Base + RAG | 0.4323 | 0.7253 | 0.5010 | 0.5576 | 0.0646 | 0.2889 | 0.2525 | 0.2626 |
| LawInstruct-SFT | 0.0040 | 0.1010 | 0.0020 | 0.0162 | 0.1475 | 0.0000 | 0.0000 | 0.0101 |
| LawInstruct + Finlex | 0.0323 | 0.2505 | 0.0000 | 0.0182 | 0.2828 | 0.7556 | 0.0707 | 0.0303 |
| Finlex 5k | 0.0162 | 0.1859 | 0.0000 | 0.0141 | 0.4061 | 0.4667 | 0.0505 | 0.0101 |
| Finlex 20k | 0.0202 | 0.2545 | 0.0000 | 0.0101 | 0.2646 | 0.8222 | 0.0707 | 0.0000 |
| Finlex 20k + RAG | 0.2606 | 0.7798 | 0.1657 | 0.2303 | 0.0606 | 0.7333 | 0.1919 | 0.1111 |
| RAG-SFT + RAG | 0.2687 | 0.7434 | 0.2343 | 0.2626 | 0.0384 | 0.3556 | 0.1111 | 0.1313 |

> The three RAG systems were re-run on 2026-05-23 over the clean `finlex_rag_chunks_v2.jsonl` (11343 chunks). The five closed-book systems were unaffected.

## Suggested interpretation

- `Base + RAG` has the highest `item_pass_rate`, showing that strong retrieval most directly improves overall throughput; its absolute `law_id_accuracy` / `section_accuracy` are also highest, but this advantage comes from retrieval hits rather than SFT supervision.
- `Finlex 20k + RAG` has the highest `partial_or_better`, showing that plain `Finlex` SFT combined with strong retrieval is the most balanced on overall robustness; its `should_refuse_accuracy` is also the highest among the three RAG systems.
- `RAG-SFT + RAG` is strongest on `law_id_accuracy` / `section_accuracy` within the SFT system lines, and its `wrong_law_citation_rate = 3.84%` is the lowest of all, so it is best read as the most citation/localization-oriented version.
- The closed-book `Finlex 20k`, although still weak overall, has the highest `should_refuse_accuracy`, supporting the argument that domestic-law SFT strengthens calibration and conservativeness.
