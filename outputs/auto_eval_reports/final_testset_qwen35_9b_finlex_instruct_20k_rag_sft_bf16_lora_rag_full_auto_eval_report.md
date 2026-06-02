# Final Testset Auto-Eval Report

- Predictions: `outputs/predictions/final_testset_qwen35_9b_finlex_instruct_20k_rag_sft_bf16_lora_rag_full.jsonl`
- Items: `495`
- Item Pass Rate: `0.2687`
- Item Partial-or-Better Rate: `0.7434`
- Macro Pass Rate by Bucket: `0.2687`
- Macro Pass Rate by Domain: `0.2687`

## Citation Metrics

- Citation Present Rate: `0.4222`
- Law ID Accuracy: `0.2343`
- Section Accuracy: `0.2626`
- Subsection Accuracy: `0.0000`
- Wrong-Law Citation Rate: `0.0384`

## Reliability Metrics

- Hallucination Rate Proxy: `0.0949`
- Should-Refuse Accuracy: `0.3556`
- Over-Refusal Rate: `0.0000`
- Temporal Accuracy: `0.1111`
- Scenario Accuracy: `0.1313`

## Mean Dimension Scores

- legal_correctness_score: `1.3495`
- grounding_score: `1.4444`
- citation_score: `0.6061`
- completeness_score: `1.3192`
- refusal_score: `1.8848`

## Pass Rate by Domain

- employment: `0.2606`
- housing: `0.2970`
- welfare: `0.2485`

## Pass Rate by Question Type

- fact_definition: `0.0808`
- statute_localization: `0.8889`
- grounded_answer: `0.1313`
- scenario_application: `0.1313`
- temporal_sensitivity: `0.1111`

## Partial-or-Better by Question Type

- fact_definition: `0.7475`
- statute_localization: `0.9091`
- grounded_answer: `0.7475`
- scenario_application: `0.7374`
- temporal_sensitivity: `0.5758`
