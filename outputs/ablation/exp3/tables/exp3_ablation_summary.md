# Exp3 Ablation Summary

## Retrieval Ablation

| System | Run | Status | item_pass_rate | partial_or_better | law_id_accuracy | section_accuracy | wrong_law_citation_rate | should_refuse_accuracy | temporal_accuracy | scenario_accuracy |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | Legacy lexical baseline (3097 lexical) | ready | 0.4384 | 0.7030 | 0.4687 | 0.5455 | 0.0545 | 0.3333 | 0.2828 | 0.2626 |
| Base | BM25 only | ready | 0.4000 | 0.6606 | 0.4768 | 0.4970 | 0.0485 | 0.2889 | 0.2222 | 0.2121 |
| Base | Chargram only | ready | 0.4646 | 0.7455 | 0.5071 | 0.5677 | 0.0525 | 0.4000 | 0.3232 | 0.3131 |
| Base | BM25 + chargram, no rerank | ready | 0.4444 | 0.7131 | 0.5152 | 0.5455 | 0.0485 | 0.3556 | 0.3030 | 0.2424 |
| Base | Hybrid rerank, no route-aware retrieval | ready | 0.4444 | 0.7354 | 0.5010 | 0.5354 | 0.0626 | 0.3111 | 0.2626 | 0.2929 |
| Base | Hybrid rerank, no heading overlap | ready | 0.4242 | 0.7253 | 0.4869 | 0.5616 | 0.0667 | 0.2889 | 0.2525 | 0.2222 |
| Base | Hybrid rerank, no stem overlap | ready | 0.4364 | 0.7131 | 0.4970 | 0.5495 | 0.0747 | 0.2667 | 0.2424 | 0.2626 |
| Base | Hybrid rerank, no route bonus | ready | 0.4404 | 0.7333 | 0.5071 | 0.5535 | 0.0646 | 0.3556 | 0.2727 | 0.2626 |
| Base | Hybrid rerank, similarity only | ready | 0.4222 | 0.7051 | 0.5131 | 0.5475 | 0.0626 | 0.3333 | 0.2626 | 0.2323 |
| Base | Hybrid full | ready | 0.4323 | 0.7253 | 0.5010 | 0.5576 | 0.0646 | 0.2889 | 0.2525 | 0.2626 |
| Finlex 20k | Legacy lexical baseline (3097 lexical) | ready | 0.2424 | 0.7293 | 0.1576 | 0.2040 | 0.0626 | 0.6667 | 0.1616 | 0.1111 |
| Finlex 20k | BM25 only | ready | 0.2404 | 0.7071 | 0.1576 | 0.2000 | 0.0646 | 0.6889 | 0.1717 | 0.1010 |
| Finlex 20k | Chargram only | ready | 0.2828 | 0.7980 | 0.1556 | 0.2343 | 0.0586 | 0.7333 | 0.1919 | 0.1919 |
| Finlex 20k | BM25 + chargram, no rerank | ready | 0.2626 | 0.7576 | 0.1556 | 0.2303 | 0.0626 | 0.6889 | 0.1919 | 0.1616 |
| Finlex 20k | Hybrid rerank, no route-aware retrieval | ready | 0.2525 | 0.7677 | 0.1657 | 0.2222 | 0.0545 | 0.6667 | 0.1616 | 0.1212 |
| Finlex 20k | Hybrid rerank, no heading overlap | ready | 0.2606 | 0.7717 | 0.1616 | 0.2283 | 0.0646 | 0.7111 | 0.1818 | 0.1313 |
| Finlex 20k | Hybrid rerank, no stem overlap | ready | 0.2646 | 0.7758 | 0.1697 | 0.2343 | 0.0586 | 0.7111 | 0.1717 | 0.1313 |
| Finlex 20k | Hybrid rerank, no route bonus | ready | 0.2444 | 0.7717 | 0.1657 | 0.2182 | 0.0626 | 0.6444 | 0.1616 | 0.1111 |
| Finlex 20k | Hybrid rerank, similarity only | ready | 0.2505 | 0.7636 | 0.1636 | 0.2242 | 0.0586 | 0.6222 | 0.1616 | 0.1212 |
| Finlex 20k | Hybrid full | ready | 0.2606 | 0.7798 | 0.1657 | 0.2303 | 0.0606 | 0.7333 | 0.1919 | 0.1111 |

## RAG-SFT Component Ablation

| System | Status | item_pass_rate | partial_or_better | law_id_accuracy | section_accuracy | wrong_law_citation_rate | should_refuse_accuracy | temporal_accuracy | scenario_accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Finlex 20k + RAG | ready | 0.2606 | 0.7798 | 0.1657 | 0.2303 | 0.0606 | 0.7333 | 0.1919 | 0.1111 |
| RAG-SFT no-oracle + RAG | ready | 0.2747 | 0.7374 | 0.2424 | 0.2727 | 0.0343 | 0.2000 | 0.1616 | 0.1212 |
| RAG-SFT oracle-only + RAG | ready | 0.2646 | 0.7515 | 0.2162 | 0.2465 | 0.0323 | 0.2000 | 0.1010 | 0.0909 |
| RAG-SFT refusal-only + RAG | ready | 0.2667 | 0.7515 | 0.2162 | 0.2505 | 0.0323 | 0.2444 | 0.1313 | 0.0909 |
| RAG-SFT temporal-only + RAG | ready | 0.2566 | 0.7374 | 0.2000 | 0.2364 | 0.0343 | 0.2889 | 0.0808 | 0.0909 |
| RAG-SFT + RAG | ready | 0.2687 | 0.7434 | 0.2343 | 0.2626 | 0.0384 | 0.3556 | 0.1111 | 0.1313 |
