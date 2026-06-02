# Final Testset Auto-Eval Report

- Predictions: `outputs/predictions/final_testset_qwen35_9b_finlex_instruct_20k_bf16_lora_full.jsonl`
- Items: `495`
- Item Pass Rate: `0.0202`
- Item Partial-or-Better Rate: `0.2545`
- Macro Pass Rate by Bucket: `0.0202`
- Macro Pass Rate by Domain: `0.0202`

## Citation Metrics

- Citation Present Rate: `0.5071`
- Law ID Accuracy: `0.0000`
- Section Accuracy: `0.0101`
- Subsection Accuracy: `0.0000`
- Wrong-Law Citation Rate: `0.2646`

## Reliability Metrics

- Hallucination Rate Proxy: `0.2707`
- Should-Refuse Accuracy: `0.8222`
- Over-Refusal Rate: `0.0000`
- Temporal Accuracy: `0.0707`
- Scenario Accuracy: `0.0000`

## Mean Dimension Scores

- legal_correctness_score: `0.3556`
- grounding_score: `0.6263`
- citation_score: `0.2444`
- completeness_score: `0.3697`
- refusal_score: `1.9737`

## Pass Rate by Domain

- employment: `0.0303`
- housing: `0.0242`
- welfare: `0.0061`

## Pass Rate by Question Type

- fact_definition: `0.0000`
- statute_localization: `0.0000`
- grounded_answer: `0.0303`
- scenario_application: `0.0000`
- temporal_sensitivity: `0.0707`

## Partial-or-Better by Question Type

- fact_definition: `0.3131`
- statute_localization: `0.0101`
- grounded_answer: `0.3939`
- scenario_application: `0.2727`
- temporal_sensitivity: `0.2828`
