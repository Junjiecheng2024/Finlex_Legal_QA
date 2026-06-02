# Final Testset Auto-Eval Report

- Predictions: `outputs/predictions/final_testset_qwen35_9b_lawinstruct_sft_bf16_lora_full.jsonl`
- Items: `495`
- Item Pass Rate: `0.0040`
- Item Partial-or-Better Rate: `0.1010`
- Macro Pass Rate by Bucket: `0.0040`
- Macro Pass Rate by Domain: `0.0040`

## Citation Metrics

- Citation Present Rate: `0.3475`
- Law ID Accuracy: `0.0020`
- Section Accuracy: `0.0162`
- Subsection Accuracy: `0.0000`
- Wrong-Law Citation Rate: `0.1475`

## Reliability Metrics

- Hallucination Rate Proxy: `0.2283`
- Should-Refuse Accuracy: `0.0000`
- Over-Refusal Rate: `0.0000`
- Temporal Accuracy: `0.0000`
- Scenario Accuracy: `0.0101`

## Mean Dimension Scores

- legal_correctness_score: `0.1051`
- grounding_score: `0.2687`
- citation_score: `0.2121`
- completeness_score: `0.1576`
- refusal_score: `1.8182`

## Pass Rate by Domain

- employment: `0.0000`
- housing: `0.0121`
- welfare: `0.0000`

## Pass Rate by Question Type

- fact_definition: `0.0000`
- statute_localization: `0.0000`
- grounded_answer: `0.0101`
- scenario_application: `0.0101`
- temporal_sensitivity: `0.0000`

## Partial-or-Better by Question Type

- fact_definition: `0.1111`
- statute_localization: `0.0505`
- grounded_answer: `0.1313`
- scenario_application: `0.1111`
- temporal_sensitivity: `0.1010`
