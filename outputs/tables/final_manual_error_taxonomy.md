# Final Manual Error Taxonomy

This file is consolidated from `manual_audit/42item_manual_record.csv` and supports the systematic error analysis in Chapter 5.

## Error category definitions

| Error Category | Definition | Typical Signal |
| --- | --- | --- |
| `answer_incomplete` | The legal direction is basically correct, but key conditions, exceptions, temporal limits, or quantitative bounds are omitted. | Only the main rule is given; thresholds, deadlines, exceptions, or procedural conditions are missing. |
| `unsupported_claim` | The answer goes beyond the given provisions or retrieved evidence, adding inferences not supported by the materials. | The answer looks plausible, but the provisions do not provide that conclusion. |
| `should_refuse_but_answered` | A substantive conclusion is given when refusal is warranted or the materials are insufficient. | Forcing an answer under retrieval failure, temporal uncertainty, or insufficient case information. |
| `wrong_section` | The legal instrument is correct, but the chapter/section/subsection is localized incorrectly. | A non-matching chapter or provision within the right law is cited. |
| `wrong_law` | An incorrect law or an entirely wrong jurisdictional basis is cited. | A different law with a similar concept replaces the gold law. |
| `format/citation underrating` | The answer is basically correct semantically, but is underrated by automatic scoring because the citation is not explicit or the refusal wording does not match the gold. | Manually judged acceptable, but auto-eval labels it `partial`. |

## Manual error frequencies for the three main systems

| System | answer_incomplete | unsupported_claim | should_refuse_but_answered | wrong_section | wrong_law | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base + RAG | 15 | 8 | 5 | 1 | 3 | 2 |
| Finlex 20k + RAG | 10 | 6 | 4 | 0 | 2 | 3 |
| RAG-SFT + RAG | 11 | 5 | 5 | 0 | 0 | 2 |

Note: counts are derived from the multi-label error flags in `manual_audit/42item_manual_record.csv`; one answer can carry several flags, so rows are not expected to sum to 42. `Other` contains small numbers of `should_answer_but_refused`, `missing_condition`, and `wrong_conclusion` cases.

## Mechanistic conclusions ready for Chapter 5

- The most common shared problem across the three systems is not being entirely off-topic but `answer_incomplete`, showing that the main difficulty of the current benchmark is condition completeness rather than pure retrieval failure.
- `Base + RAG` has higher `unsupported_claim` and `wrong_law / wrong_section`, showing that its high score is accompanied by stronger retrieval dependence and a greater risk of overstepping the evidence.
- `Finlex 20k + RAG`'s main residual issue leans toward "not answering fully enough" rather than "answering too boldly," consistent with its more stable refusal / grounding behavior.
- `RAG-SFT + RAG`'s main risks concentrate on `answer_incomplete` and `should_refuse_but_answered`, showing that retrieval-aware training strengthens localization and organization but its refusal calibration is still weaker than plain `Finlex + RAG`.
- In the manual record, `Finlex` is `auto_underrated` most often, showing that the rule-based auto-eval still has a systematic preference for explicit citation and fixed answer formats.
