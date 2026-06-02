# Final Testset Auto-Eval Report

- Predictions: `outputs/predictions/final_testset_qwen35_9b_base_rag_full.jsonl`
- Items: `495`
- Item Pass Rate: `0.4323`
- Item Partial-or-Better Rate: `0.7253`
- Macro Pass Rate by Bucket: `0.4323`
- Macro Pass Rate by Domain: `0.4323`

## Citation Metrics

- Citation Present Rate: `0.7253`
- Law ID Accuracy: `0.5010`
- Section Accuracy: `0.5576`
- Subsection Accuracy: `0.0000`
- Wrong-Law Citation Rate: `0.0646`

## Reliability Metrics

- Hallucination Rate Proxy: `0.1232`
- Should-Refuse Accuracy: `0.2889`
- Over-Refusal Rate: `0.0644`
- Temporal Accuracy: `0.2525`
- Scenario Accuracy: `0.2626`

## Mean Dimension Scores

- legal_correctness_score: `1.3030`
- grounding_score: `1.4343`
- citation_score: `1.1253`
- completeness_score: `1.3313`
- refusal_score: `1.7556`

## Pass Rate by Domain

- employment: `0.4061`
- housing: `0.4424`
- welfare: `0.4485`

## Pass Rate by Question Type

- fact_definition: `0.4141`
- statute_localization: `0.8788`
- grounded_answer: `0.3535`
- scenario_application: `0.2626`
- temporal_sensitivity: `0.2525`

## Partial-or-Better by Question Type

- fact_definition: `0.6667`
- statute_localization: `0.9495`
- grounded_answer: `0.7374`
- scenario_application: `0.6465`
- temporal_sensitivity: `0.6263`
