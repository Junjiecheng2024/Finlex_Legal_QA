# Final Testset Auto-Eval Report

- Predictions: `outputs/predictions/final_testset_qwen35_9b_finlex_instruct_20k_bf16_lora_rag_full.jsonl`
- Items: `495`
- Item Pass Rate: `0.2606`
- Item Partial-or-Better Rate: `0.7798`
- Macro Pass Rate by Bucket: `0.2606`
- Macro Pass Rate by Domain: `0.2606`

## Citation Metrics

- Citation Present Rate: `0.3980`
- Law ID Accuracy: `0.1657`
- Section Accuracy: `0.2303`
- Subsection Accuracy: `0.0000`
- Wrong-Law Citation Rate: `0.0606`

## Reliability Metrics

- Hallucination Rate Proxy: `0.0848`
- Should-Refuse Accuracy: `0.7333`
- Over-Refusal Rate: `0.0156`
- Temporal Accuracy: `0.1919`
- Scenario Accuracy: `0.1111`

## Mean Dimension Scores

- legal_correctness_score: `1.4162`
- grounding_score: `1.5030`
- citation_score: `0.5152`
- completeness_score: `1.3657`
- refusal_score: `1.9232`

## Pass Rate by Domain

- employment: `0.2848`
- housing: `0.2727`
- welfare: `0.2242`

## Pass Rate by Question Type

- fact_definition: `0.1212`
- statute_localization: `0.7374`
- grounded_answer: `0.1414`
- scenario_application: `0.1111`
- temporal_sensitivity: `0.1919`

## Partial-or-Better by Question Type

- fact_definition: `0.7475`
- statute_localization: `0.8384`
- grounded_answer: `0.8283`
- scenario_application: `0.7374`
- temporal_sensitivity: `0.7475`
