# Final Testset Auto-Eval Report

- Predictions: `outputs/predictions/final_testset_qwen35_9b_lawinstruct_plus_finlex_sft_bf16_lora_full.jsonl`
- Items: `495`
- Item Pass Rate: `0.0323`
- Item Partial-or-Better Rate: `0.2505`
- Macro Pass Rate by Bucket: `0.0323`
- Macro Pass Rate by Domain: `0.0323`

## Citation Metrics

- Citation Present Rate: `0.6061`
- Law ID Accuracy: `0.0000`
- Section Accuracy: `0.0182`
- Subsection Accuracy: `0.0000`
- Wrong-Law Citation Rate: `0.2828`

## Reliability Metrics

- Hallucination Rate Proxy: `0.2970`
- Should-Refuse Accuracy: `0.7556`
- Over-Refusal Rate: `0.0022`
- Temporal Accuracy: `0.0707`
- Scenario Accuracy: `0.0303`

## Mean Dimension Scores

- legal_correctness_score: `0.3313`
- grounding_score: `0.5879`
- citation_score: `0.3293`
- completeness_score: `0.3556`
- refusal_score: `1.9535`

## Pass Rate by Domain

- employment: `0.0545`
- housing: `0.0242`
- welfare: `0.0182`

## Pass Rate by Question Type

- fact_definition: `0.0000`
- statute_localization: `0.0000`
- grounded_answer: `0.0606`
- scenario_application: `0.0303`
- temporal_sensitivity: `0.0707`

## Partial-or-Better by Question Type

- fact_definition: `0.2727`
- statute_localization: `0.0303`
- grounded_answer: `0.3434`
- scenario_application: `0.3131`
- temporal_sensitivity: `0.2929`
