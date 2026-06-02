# Final Domain Comparison

This table supports the domain-stability analysis in Chapter 5, keeping only `5` representative system lines.

| System | overall_item_pass_rate | employment | housing | welfare |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.0121 | 0.0121 | 0.0121 | 0.0121 |
| Base + RAG | 0.4323 | 0.4061 | 0.4424 | 0.4485 |
| Finlex 20k | 0.0202 | 0.0303 | 0.0242 | 0.0061 |
| Finlex 20k + RAG | 0.2606 | 0.2848 | 0.2727 | 0.2242 |
| RAG-SFT + RAG | 0.2687 | 0.2606 | 0.2970 | 0.2485 |

## Suggested interpretation

- `Base + RAG` has the highest pass rate in all three domains, showing that the main effect of strong retrieval does not depend on a single subdomain; its distribution across domains is relatively flat (employment `40.61%` / housing `44.24%` / welfare `44.85%`), with welfare even slightly higher than the other two.
- Between the two SFT + RAG systems, `RAG-SFT + RAG` is higher than plain `Finlex 20k + RAG` on `housing` and `welfare` (`29.70%` vs `27.27%`, `24.85%` vs `22.42%`) but slightly lower on `employment` (`26.06%` vs `28.48%`) — domain-level gains are not uniform.
- For the two SFT + RAG systems, `welfare` remains the relatively hardest subdomain; for `Base + RAG`, however, the cross-domain differences are already small, reflecting that SFT supervision's behavioral calibration is more challenged on welfare provisions, whereas `Base + RAG`'s welfare score comes mainly from retrieval coverage.
