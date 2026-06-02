Junjie Cheng

Finlex-Based Instruction Data for Finnish Legal Question Answering: A Comparative Study of SFT, RAG, and Retrieval-Aware Training

Degree programme in Data Engineering

2026

ABSTRACT

Cheng, Junjie: Finlex-Based Instruction Data for Finnish Legal Question Answering: A Comparative Study of SFT, RAG, and Retrieval-Aware Training

Bachelor’s thesis

Data Engineering

May 2026

Finnish legal question answering (QA) lacks task-aligned instruction data and benchmarks for domestic statutory law. This study examines how training-time supervision and runtime retrieval affect selected reliability dimensions in this low-resource setting.

The study constructs Finlex-Instruct, a citation-checked and selectively manually inspected Finnish domestic-statute instruction-tuning dataset based on public Finlex provisions, together with a 495-item law-level held-out benchmark under a fixed reference date. The dataset is filtered synthetic supervision rather than exhaustively expert-validated gold data. Using Qwen3.5-9B with LoRA, the study compares four knowledge-integration strategies instantiated as eight systems: the LawInstruct-fi transfer baseline, Finlex-based supervised fine-tuning (SFT), runtime retrieval-augmented generation (RAG), and retrieval-aware SFT (RAG-SFT).

Runtime retrieval is the largest immediate source of strict-pass gain: Base + RAG reaches 43.23%, the highest strict pass rate among all systems. Finlex 20k + RAG gives the strongest partial-or-better result (77.98%) and performs better on refusal-required items than Base + RAG (73.33% vs 28.89%), while RAG-SFT + RAG improves citation and localization within SFT+RAG settings but drops to 35.56% on refusal-required items.

A 42-item disagreement-driven manual audit suggests that the rule-based evaluator favors explicit citations and standardized answer formats in selected disagreement cases.

The findings show that retrieval, domestic-statutory supervision, and retrieval-aware training improve different parts of Finnish statutory QA and should not be judged by strict pass rate alone.

Keywords: Finnish legal QA; instruction tuning; retrieval-augmented generation; knowledge integration; Finlex

PREFACE

This Bachelor's thesis for the Degree Programme in Data Engineering at Satakunta University of Applied Sciences (SAMK) was carried out in 2026. It studies how different knowledge-integration strategies—general legal instruction tuning, domestic-statute supervision, runtime retrieval, and retrieval-aware training—affect large language models in Finnish legal question answering, a setting that is low-resource and civil-law-based, where mistakes carry real cost.

The work began from a simple observation: the open-source legal NLP ecosystem is overwhelmingly English- and common-law-oriented, while Finnish—agglutinative and strictly statutory—is underserved in both instruction data and benchmarks. Building a Finnish-law-aware model and a benchmark that takes refusal and temporal boundaries seriously required more design decisions than I had expected, and most of my time went into those decisions rather than into model training.

I thank my supervisor Aleksi Postari at SAMK, and the Finnish Ministry of Justice for maintaining Finlex as an open, well-structured statutory database, without which Finlex-Instruct and the held-out benchmark would not have been possible.

I also thank my family and friends for their support. Any remaining errors and omissions are mine alone.

Pori, May 2026

Junjie Cheng

CONTENTS

1 Introduction

1.1 Research Background and Motivation

1.2 Purpose, Objectives, and Research Questions

1.3 Core Contributions

1.4 Thesis Structure

1.5 Use of AI Tools

2 Related Work

2.1 Instruction Tuning in the Legal Domain

2.2 Multilingual and Non-English Legal NLP

2.3 Task-Specific Small LLMs for Legal Workflows

2.4 Legal RAG and Legal Benchmarks

2.5 Continued Pre-training in the Legal Domain

2.6 Research Gap and Positioning of This Thesis

3 Dataset and Benchmark Construction

3.1 Raw Corpus and Intermediate-Layer Resources

3.1.1 Extraction and Trainability Processing of LawInstruct-fi

3.1.2 Parsing, Segmentation, and Split Manifest of Finlex Legal Corpus

3.2 Task Design and Data Profiling of Finlex-Instruct

3.2.1 From Four Core Task Categories to Seven Supervision Signals

3.2.2 Overview of Main Training Datasets

3.2.3 Task Type Distribution and Derived Datasets

3.3 Isolation Principles for Training Set and Benchmark

3.3.1 Law-Level Held-Out, Not Random Splitting

3.3.2 Parametric Hold-Out and Runtime Retrieval Access

3.3.3 Benchmark Reference Date

3.4 Construction Logic of the Final Benchmark

3.4.1 Design Rationale for Refusal-Required Items

3.4.2 Design Rationale for Temporal-Sensitivity Items

3.5 Chapter Summary

4 Experimental Design and Implementation

4.1 Model and Training Configuration

4.2 Unified Retrieval Augmentation Setup

4.3 Core Control Experiment Lines

4.3.1 Experiment 1: Data Source Comparison

4.3.2 Experiment 2: One-Pass Data-Scale Comparison

4.3.3 Experiment 3: Retrieval and Retrieval-Aware Training Comparison

4.3.4 Supplementary Ablation: Retrieval and RAG-SFT Components

4.4 Evaluation Setup

4.5 Implementation and Reproducibility Details

4.6 Ethics, Evaluation Reliability, and Data Management Plan

4.6.1 Ethical Premises and Their Realization

4.6.2 Factors That Influence Evaluation Reliability

4.6.3 Data Management Plan

5 Experimental Results and Analysis

5.1 Overall Automatic Evaluation Performance

5.2 Capability Differentiation from Item-Type Breakdown

5.3 Domain-Level Results and Cross-Domain Stability

5.4 Disagreement-Driven Manual Audit

5.4.1 Manual Audit Protocol and Interpretative Boundaries

5.5 Systematic Error Type Analysis

5.6 Representative Case Analysis

5.7 Ablation Experiment Analysis

5.7.1 Retrieval Component Ablation

5.7.2 Marginal Contribution of Rerank Signals

5.7.3 Ablation of RAG-SFT Data Construction Components

5.7.4 Overall Findings from Ablation Experiments

5.8 Chapter Summary

6 Conclusion and Future Outlook

6.1 Answers to the Research Questions

6.1.1 RQ1: Is LawInstruct-fi sufficient for Finnish statutory QA?

6.1.2 RQ2: What gains do runtime RAG, Finlex-based SFT, and RAG-SFT bring, and what risks remain?

6.1.3 RQ3: What interpretative biases do rule-based automatic evaluation metrics introduce?

6.2 Validity Threats and Limitations

6.3 Ethical and Application Boundaries

6.4 Future Work

6.5 Practical Implications and Transferability

6.6 Reflection on the Thesis Process and Own Professional Development

References

Appendix 1: Extended Case Category Summary and Representative Audit Excerpt

Appendix 2: Artifact Index and Ablation Configuration

# 1 Introduction

## 1.1 Research Background and Motivation

Finnish statutory QA is difficult for LLMs because a useful answer must identify the relevant provision, stay within the available legal text, handle version boundaries, and refuse when the materials are insufficient. Most legal-LLM research still targets common-law jurisdictions, and most open-source models and fine-tuning datasets (e.g., LawInstruct) are English-oriented.

The Finnish setting combines two difficulties: Finnish is relatively under-resourced in legal NLP, and Finland's legal system relies primarily on codified statutory law. Finnish is also agglutinative and morphologically rich, which complicates tokenization, stem normalization, and legal-term alignment. Finland lacks large-scale open-source legal instruction data, and multilingual legal models can show transfer mismatch and hallucination when not grounded in Finnish statutory materials from Finlex, the official database of the Ministry of Justice. Answering real legal questions only from parametric memory risks misleading advice.

Two strategies are common: Retrieval-Augmented Generation (RAG) supplies statutory text at runtime, and Supervised Fine-Tuning (SFT) adjusts answering behavior through domain examples. However, bounded empirical evidence is missing on two questions in the Finnish context: whether SFT on available general legal instructions can handle Finland-specific statutory scenarios, and whether instruction data built from Finnish domestic law can further improve a RAG system, especially its refusal-required behavior.

## 1.2 Purpose, Objectives, and Research Questions

The study investigates how different knowledge-integration strategies affect selected reliability dimensions of Finnish-language legal QA in a low-resource domestic-law setting. Here, knowledge integration means any mechanism that supplies a model with legal knowledge or legal-answering behavior not available in the base model, either during training or during inference. The four strategies examined are available general legal instruction data, Finlex-based supervised fine-tuning (Finlex SFT), runtime retrieval-augmented generation (runtime RAG), and retrieval-aware supervised fine-tuning (RAG-SFT).

The study has four objectives. First, it constructs Finlex-Instruct, a Finnish domestic-statute instruction dataset. Second, it designs a law-level held-out benchmark with refusal-required and temporal-sensitivity items. Third, it compares LawInstruct-fi, Finlex SFT, runtime RAG, and RAG-SFT under one model and evaluation setup. Fourth, it examines how rule-based evaluation can bias the interpretation of open-ended legal QA outputs. It also offers reusable experience for low-resource legal NLP resource construction and localized legal-assistant research.

Here, answer reliability means more than fluency or keyword overlap: whether an answer is grounded in the available statutory materials, whether the relevant statute is localized correctly, whether the system refuses when evidence is insufficient, and whether temporal version boundaries are handled properly. This is distinct from evaluation reliability, which refers to the stability and interpretability of the measurement procedure discussed in §4.6.2. Refusal performance is measured on refusal-required items rather than as full answerability calibration. The study is organized around three research questions:

RQ1: Is the available LawInstruct-fi subset sufficient for Finnish domestic statutory QA, or is purpose-built Finlex-based supervision needed? LawInstruct-fi serves as a cross-jurisdictional transfer baseline, compared against supervision built from Finnish domestic statutes.

RQ2: What gains do runtime RAG, Finlex-based SFT, and RAG-SFT bring, and what risks remain? Under a unified backbone, benchmark, and RAG configuration, the four strategies are instantiated as eight systems; the analysis then groups them into closed-book systems, plain SFT+RAG systems, and RAG-SFT+RAG systems across strict pass rate, partial-or-better rate, citation/localization, refusal-required performance, and temporal sensitivity.

RQ3: What interpretative biases do rule-based automatic metrics introduce in legal QA? Beyond automatic evaluation, a disagreement-driven manual audit examines whether automatic evaluation favors explicit citation, standardized answer formats, or fixed refusal wording in targeted disagreement cases.

## 1.3 Core Contributions

The work contributes in four areas:

1. A Finlex-Instruct supervision pipeline for representative domains of Finnish statutory materials under a frozen benchmark reference date. Built on the official Finlex database, it produces citation-checked and selectively manually inspected data aligned with the legal-assistant workflow, covering fact definition, grounded answer, statute localization, scenario application, refusal, temporal sensitivity, and multi-turn follow-up. It addresses a gap in Finnish domestic-law instruction data for employment, housing, and welfare.

2. A law-level held-out Finnish legal QA benchmark. Training and test sources are isolated at the document level, yielding 495 items across three domains and five item types, with explicit refusal-required and temporal-sensitivity samples. Benchmark and training laws have zero law-level overlap, yet benchmark laws remain accessible to runtime RAG, separating "parametric-memory held-out" from "runtime knowledge access."

3. A systematic comparison of LawInstruct-fi, Finlex-based SFT, runtime RAG, and RAG-SFT under a unified Qwen3.5-9B backbone, benchmark, and RAG configuration (Base, LawInstruct-SFT, Finlex 5k/20k, LawInstruct + Finlex, Base + RAG, Finlex 20k + RAG, RAG-SFT + RAG). Runtime retrieval yields the largest strict-pass gains, Finlex-based supervision improves refusal-required performance and groundedness, and RAG-SFT mainly strengthens citation/localization while introducing evidence-boundary risk.

4. An analysis of legal-scenario bias in rule-based automatic evaluation. A 42-item disagreement-driven audit suggests that the evaluator favors explicit citation, standardized format, and fixed refusal wording, and can underrate answers judged semantically acceptable under the audit rubric; within this targeted sample, Finlex 20k + RAG receives the most manual-best judgments.

## 1.4 Thesis Structure

The thesis is structured as follows. Chapter 2 reviews related work and identifies the need for localized supervision, retrieval-aware evaluation, and explicit refusal and temporal testing in Finnish statutory QA. Chapter 3 details the construction of LawInstruct-fi, Finlex-Instruct, RAG-SFT data, and the held-out benchmark. Chapter 4 defines the controlled model, training, retrieval, evaluation, and reliability setup. Chapter 5 answers the research questions through automatic evaluation, item and domain breakdowns, manual audit, error analysis, and ablations. Chapter 6 discusses the findings, limitations, and future work. The appendices provide extended cases, a representative audit excerpt, and an artifact index.

## 1.5 Use of AI Tools

ChatGPT assisted with brainstorming, structure planning, and occasional English phrasing; GitHub Copilot supported code completion; DeepL was used only to understand selected Finnish Finlex passages; and GPT-4o generated candidate QA pairs from public Finlex provisions under constrained prompts. All AI outputs were reviewed, edited, and checked by the author. No AI tool generated experimental results, made legal claims, processed personal data, or wrote the manuscript autonomously.

# 2 Related Work

The review covers five strands of prior work: legal-domain instruction tuning, multilingual and non-English legal NLP, task-specific small legal models, legal RAG and benchmarks, and domain continued pre-training. It then positions the present study against the remaining gap: Finnish domestic-statute QA with explicit refusal, temporal sensitivity, and a unified comparison between training-time and inference-time knowledge integration.

## 2.1 Instruction Tuning in the Legal Domain

Instruction tuning (SFT) is an effective way to make LLMs follow domain-specific patterns and tasks (Wei et al., 2021; Wang et al., 2022), and several open-source legal instruction datasets have been built to this end (Niklaus et al., 2024).

LawInstruct (Niklaus et al., 2024) is a representative resource spanning many jurisdictions, languages, and tasks, validating large-scale legal instruction tuning across jurisdictions by unifying disparate legal tasks into a comparable instruction format.

Its cross-domain breadth, however, is not the same as single-country statutory QA capability. The LawInstruct-fi trainable subset extracted for this study is summarization-oriented and cross-jurisdictional: Table 3.3 shows all 911 retained rows in the summarization bucket, with no structured citations, refusal supervision, or temporal supervision. It is therefore used as a transfer baseline rather than as a task-aligned counterpart to Finlex-Instruct.

## 2.2 Multilingual and Non-English Legal NLP

Legal NLP is dominated by English and high-resource jurisdictions (Niklaus et al., 2023a; Niklaus et al., 2023b; Stern et al., 2023), whereas low-resource settings face limited corpora, morphologically complex terminology, and scarce domestic-statute knowledge.

MultiLegalPile (Niklaus et al., 2023b) is the largest multilingual legal corpus (24 languages), and LEXTREME (Niklaus et al., 2023a) a multilingual, multi-task legal benchmark.

Work on non-English legal QA shows that linguistic and jurisdictional localization must be achieved together—e.g., the Spanish model MEL (Betancur Sánchez et al., 2025), Moroccan MizanQA (Bahaj & Ghogho, 2025), and Urdu-English LEGAL-UQA (Faisal & Yousaf, 2024)—and that non-English systems generally lack the evaluation resources available for English.

Finnish resources are especially scarce: One Law, Many Languages (Stern et al., 2023) covers many languages but with too few Finnish samples for depth, and the trainable LawInstruct-fi subset extracted here is only about 900 items (911; see §3.1.1). Its format and supervision signals are far from domestic-statute QA: it lacks structured citations, refusal supervision, and temporal-boundary tasks. This gap between multilingual coverage and single-country grounded QA motivates Finlex-Instruct.

## 2.3 Task-Specific Small LLMs for Legal Workflows

A complementary path to giant general models is lightweight expert models targeting specific jurisdictions and workflows (Colombo et al., 2024b), motivated by lower compute and greater answer controllability and legal determinacy.

Aalap (Tiwari et al., 2024), for Indian domestic law and paralegal tasks, argues that legal AI should be anchored in concrete practice (drafting, case filtering, provision extraction) rather than open chat, and shows that even 7B–14B models perform well when SFT tasks are sufficiently vertical and workflow-aligned.

SaulLM-7B (Colombo et al., 2024a) takes the continued-pre-training route, internalizing legal patterns from billions of tokens of legal text, and SaulLM-54B/141B (Colombo et al., 2024b) confirm the value of scale in legal adaptation.

These studies support evaluating smaller domain-adapted models under controlled budgets. The present study operationalizes that direction with a 9B backbone (Qwen3.5-9B), parameter-efficient LoRA, and an Aalap-style workflow-oriented data design: Finlex-Instruct is built around four core skills—statute summarization, statute-grounded QA, provision localization, and scenario application—extended with refusal, temporal, and multi-turn signals for high-risk boundary behavior. Chapter 3 refines these into seven training signals.

## 2.4 Legal RAG and Legal Benchmarks

Runtime RAG is among the most direct ways to offset LLM knowledge gaps and reduce hallucination (Lewis et al., 2020), but legal RAG faces hierarchical provisions, cross-provision dependencies, temporal constraints, and highly terminological language.

LegalBench-RAG (Pipitone & Houir Alami, 2024) and LexRAG (Li et al., 2025) benchmark legal RAG for single-turn and multi-turn settings. Both show that legal retrieval is not only about finding a text span: cross-provision chain reasoning and contextual continuity also matter.

Other system-oriented work points in the same direction. HalluGraph (Noël et al., 2025) aligns generation with structured knowledge for auditable hallucination detection, close to the present emphasis on citation and groundedness. HyPA-RAG and NyayaRAG illustrate how legal retrieval must handle cross-provision and multi-level reasoning (Kalra et al., 2024; Nigam et al., 2025), while work on Brazilian tax-law QA, Indian case-law retrieval, and graph RAG for legal-norm ontologies shows similar pressure from jurisdictional structure and temporal context (Domingos Júnior et al., 2025; Vishnuprabha et al., 2025; de Martim, 2025).

On evaluation, LEGALBENCH (Guha et al., 2023) argues that legal literacy must be tested across reasoning tasks of different granularity via stratified buckets. The five item-type buckets used here extend that design to factual definition, grounded answering, scenario application, statute localization, and temporal sensitivity, while adding explicit refusal testing. EU-Agent-Bench (Lichkovski et al., 2025) and AUTOLAW (Nguyen et al., 2025) further enrich legal evaluation via behavioral compliance and case-based reasoning.

Automatic evaluation is itself biased on open-ended legal generation: LLM-as-a-judge work (Zheng et al., 2023) shows sensitivity to format, length, and position, and construct-validity work (Bean et al., 2025) warns that high scores may not measure the claimed capability. In legal QA, correctness rarely equals exact gold-format matching, refusal can be more ethical than forced answering, and citation/keyword matching may favor particular styles.

For the present study, the main implication is methodological: retrieval configuration, benchmark design, and evaluation bias have to be separated. The ablation isolates retrieval variants from generation behavior, the benchmark uses capability-bucket stratification, and the automatic evaluator is paired with a disagreement-driven manual audit because legal correctness often depends on citation explicitness, refusal wording, and condition completeness.

## 2.5 Continued Pre-training in the Legal Domain

Continued pre-training (CPT) is an important legal-domain adaptation strategy. SaulLM-7B (Colombo et al., 2024a) and SaulLM-54B/141B (Colombo et al., 2024b), for example, show how large legal corpora can shift model representations before task-specific supervision.

Within the computational resources and research design used here, CPT is treated as a reference approach and future direction rather than a core experimental variable. It changes the backbone itself and requires a much larger corpus and training budget than SFT or runtime RAG, so it is better studied as a separate comparison dimension than as another branch of the same controlled experiment.

## 2.6 Research Gap and Positioning of This Thesis

Four gaps emerge from the literature reviewed above:

1. Scarce low-resource-language legal resources: legal instruction datasets are mostly English, and multilingual data is mainly cross-jurisdictional, with little depth on single-country statutory law (Niklaus et al., 2023a; Niklaus et al., 2023b; Stern et al., 2023).

2. Weak evaluation of non-English legal QA: despite multilingual benchmarks, QA evaluation for low-resource languages such as Finnish is largely absent (Stern et al., 2023; Betancur Sánchez et al., 2025).

3. Little analysis of automatic-evaluation bias: existing work rarely examines legal-scenario specifics such as citation explicitness, refusal wording, and temporal conditions (Zheng et al., 2023; Bean et al., 2025).

4. No systematic retrieval-versus-training comparison: studies focus on either RAG or SFT, rarely comparing knowledge-integration strategies under one benchmark (Lewis et al., 2020; Pipitone & Houir Alami, 2024; Li et al., 2025).

Table 2.1 positions representative works against the design requirements of the present study. It is a positioning matrix, not a performance ranking.

Table 2.1 Relation of representative prior work to the present study's design requirements

| Work | Scope / breadth | Finnish domestic-statute QA | Citation and refusal focus | RAG vs. SFT comparison | Auto-eval bias analysis | Main relative strength |
| --- | --- | --- | --- | --- | --- | --- |
| LawInstruct | Broad multilingual instruction data | Partial Finnish coverage, not domestic-statutory | Not focus | Not focus | Not focus | Large cross-jurisdictional instruction resource |
| LEXTREME | Multilingual legal benchmark | Limited Finnish depth | Not focus | Not focus | Not focus | Cross-lingual benchmark breadth |
| MultiLegalPile | Large multilingual legal corpus | Limited Finnish depth | Not focus | Not focus | Not focus | Large-scale legal text coverage |
| MEL | Spanish legal model | Outside scope | Partial | Not focus | Not focus | Non-English legal-model specialization |
| Aalap | Indian workflow-oriented legal tasks | Outside scope | Partial | Not focus | Not focus | Task-specific small-model design |
| SaulLM | Mainly English legal adaptation | Outside scope | Not focus | Not focus | Not focus | Legal-domain pre-training scale |
| LegalBench-RAG / LexRAG | Legal retrieval benchmarks | Outside scope | Partial | Partial | Not focus | RAG benchmark methodology |
| Present study design | Narrow Finnish statutory setting | Direct focus | Direct focus | Direct focus | Direct focus | Controlled local benchmark and comparison |

The table uses the present study's specific requirements as the comparison frame: Finnish domestic statutes, citation-aware QA, explicit refusal examination, systematic RAG-versus-SFT comparison, and automatic-evaluation bias analysis. "Direct focus" means that the work addresses the dimension in this frame; "Not focus" and "Outside scope" do not imply lower quality or weaker contribution.

The present study targets these gaps by building Finlex-Instruct from Finnish statutory materials represented in the constructed Finlex snapshot, comparing the LawInstruct-fi transfer baseline, Finlex-based SFT, runtime RAG, and RAG-SFT on a unified benchmark, and using manual audit to interpret automatic-evaluation bias. Chapter 3 addresses the data and benchmark parts of this gap directly.

# 3 Dataset and Benchmark Construction

As Chapter 2 noted, citation-, refusal-, and temporal-aware supervision for Finnish domestic-statute QA is scarce. Finlex-Instruct and the benchmark were therefore constructed through four stages: corpus parsing, supervision-signal design, data profiling, and test-set isolation. Terms such as RAG, SFT, and RAG-SFT follow the Chapter 1 definitions.

## 3.1 Raw Corpus and Intermediate-Layer Resources

The data resources come from two sources: the LawInstruct-fi transfer control data and Finnish official statutory law.

### 3.1.1 Extraction and Trainability Processing of LawInstruct-fi

From the LawInstruct multilingual resource, the study extracts a Finnish trainable subset, LawInstruct-fi: after cleaning and trainability filtering, 911 of 965 processable items remain (94.40%). The extracted subset is summarization-oriented: Table 3.3 places all retained rows in the summarization bucket, its average prompt and answer are long (about 679.3 and 525.4 words), and it contains no structured gold citations.

This distinction matters because LawInstruct-fi is a transfer control for available general legal instruction data, not a task-aligned counterpart to Finlex-Instruct. The conclusion drawn from LawInstruct-fi is therefore limited to this extracted subset rather than to all possible general legal instruction data.

### 3.1.2 Parsing, Segmentation, and Split Manifest of Finlex Legal Corpus

For domestic-law supervision, the study processes Finnish statutory text from Finlex, using statutory provisions rather than case law. Filtered to the three target domains (employment, housing, welfare), the corpus covers 42 statutes and 2732 sections. The split is frozen at the law level: 18 laws (913 sections) for SFT data generation, 6 (159 sections) for validation, and 18 (1660 sections) reserved as test-only for the benchmark.

The corpus is then segmented at section and subsection granularity, giving the formal RAG knowledge base of 11343 chunks (2732 section-level, 8611 subsection-level)—a fine-grained layer that supplies citation-aware supervision for Finlex-Instruct and stable, localizable units for retrieval.

## 3.2 Task Design and Data Profiling of Finlex-Instruct

### 3.2.1 From Four Core Task Categories to Seven Supervision Signals

Instead of directly generating QA pairs from provisions, the supervision pipeline constrains the teacher model to answer only from the given text, without external knowledge or chain-of-thought. The teacher receives Finlex-parsed provision text, section metadata, and citation labels, and returns JSON-formatted candidate QA pairs with gold citations from task templates. The teacher was GPT-4o (API, March 2026; temperature = 0.1; max output tokens = 512), and selected hard cases were manually inspected before inclusion.

The quality-control process combines automatic and manual checks. Automatic checks validate JSON schema, empty fields, citation format, law/section references, duplicate IDs, and whether generated gold citations match the source metadata; rows failing these checks are filtered or repaired before inclusion. Manual inspection focuses on hard cases such as ambiguous provisions, missing citation evidence, unsupported conclusions, or temporal ambiguity. Because no full multi-annotator or expert validation was performed for the generated pool, the dataset is filtered synthetic supervision: citation-checked and selectively inspected, but not exhaustively legal-validated gold data.

Following this workflow, seven supervision signals are defined.

Table 3.1 Supervision signals in Finlex-Instruct

| Signal | Description | Target capability |
| --- | --- | --- |
| Fact definition | Factual questions about definitions, applicable entities, and threshold conditions | Knowledge extraction |
| Grounded answer | Answering solely from given statutory materials | Evidence-boundary control |
| Statute localization | Locating the laws and provisions that should be consulted first | Citation and provision finding |
| Scenario application | Conservatively applying rules to concrete situations | Conditional legal reasoning |
| Temporal sensitivity | Handling legal versions, effective dates, and amendment transitions | Temporal-boundary awareness |
| Answerability refusal | Refusing when materials are insufficient or the provision does not cover the question | Refusal and evidence sufficiency |
| Multi-turn follow-up | Simulating follow-up and supplementary answer interactions | Consultation continuity |

The first four are core high-frequency tasks covering typical consultation; the latter three are high-risk boundary tasks that strengthen caution, temporal sensitivity, and interaction. Finlex-Instruct is intended to shape grounded and cautious answering, while Chapter 5 tests whether that intention appears in the results.

### 3.2.2 Overview of Main Training Datasets

Table 3.2 summarizes scale, average length, citation coverage, and retention for the main training datasets. Lengths use whitespace tokenization for a reproducible profile; because Finnish is agglutinative, the actual Qwen3.5 subword count is typically 1.5–2.5× higher, so these word counts are best read as relative scale comparisons, not absolute training length.

Table 3.2 Main training dataset overview

| Dataset | Rows | Main Task Mix | Avg Prompt Words | Avg Answer Words | Citation Coverage | Avg Citations / Row | Cleaning / Construction Retention |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LawInstruct-fi trainable | 911 | summarization only | 679.3 | 525.4 | 0.00% | 0.00 | 911 / 965 = 94.40% |
| Finlex-Instruct full cleaned pool | 22103 | 7-task full pool | 31.6 | 30.2 | 100.00% | 1.53 | 22103 / 22139 = 99.84% |
| Finlex 5k | 5000 | stratified subset | 31.4 | 30.3 | 100.00% | 1.53 | 5000 / 22103 = 22.62% |
| Finlex 20k | 20000 | stratified subset | 31.6 | 30.2 | 100.00% | 1.53 | 20000 / 22103 = 90.49% |
| LawInstruct + Finlex | 23014 | Finlex + summarization mix | 57.2 | 49.8 | 96.04% | 1.47 | direct concat, duplicate_ids = 0 |
| RAG-SFT | 21890 | retrieval-aware augmentation | 376.8 | 30.6 | 100.00% | 1.49 | 20000 + 1511 + 379 = 21890 |

The table shows that LawInstruct-fi and Finlex-Instruct differ sharply in format: long summaries without gold citations versus short, near-universally cited grounded QA. Finlex 5k and 20k share a style and differ only in scale, while RAG-SFT's much longer prompts reflect the concatenated top-k retrieval context used during training.

### 3.2.3 Task Type Distribution and Derived Datasets

Table 3.3 shows the task-type distribution of each main training dataset.

Table 3.3 Task type distribution of main training datasets

| Dataset | Summ. | Fact | Grounded | Scenario | Localization | Temporal | Refusal | Multi-turn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LawInstruct-fi trainable | 911 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Finlex-Instruct full cleaned pool | 0 | 4632 | 4469 | 5124 | 4125 | 419 | 1670 | 1664 |
| Finlex 5k | 0 | 1048 | 1011 | 1159 | 933 | 95 | 378 | 376 |
| Finlex 20k | 0 | 4191 | 4044 | 4637 | 3732 | 379 | 1511 | 1506 |
| LawInstruct + Finlex | 911 | 4632 | 4469 | 5124 | 4125 | 419 | 1670 | 1664 |
| RAG-SFT | 0 | 4191 | 4044 | 4637 | 3732 | 758 | 3022 | 1506 |

The derived datasets have three important relationships. Finlex 5k and 20k share one cleaned parent pool, differing only in sampling scale. LawInstruct + Finlex is not a new task but concatenates the 911 LawInstruct-fi samples with the full cleaned Finlex pool (22103 items, not the 20k subset). RAG-SFT starts from Finlex 20k and reinforces refusal and temporal samples under retrieval-aware conditions: it takes Finlex 20k (20000 items) and adds 1511 refusal-oversampling rows and 379 temporal-insufficient rows, reaching 21890. It also applies conditional oracle insertion to 927 existing samples by re-inserting the gold chunk into the retrieved context; these insertions change the evidence condition of existing rows rather than increasing the row count. These additions are intended to support refusal and temporal-boundary behavior, but their effect is tested empirically rather than assumed.

## 3.3 Isolation Principles for Training Set and Benchmark

### 3.3.1 Law-Level Held-Out, Not Random Splitting

Isolation is at the legal-document level: the 18 benchmark laws are marked test-only in the split manifest with `reserved_for = testset_final_v1` and `sft_usage = forbidden`. The 18 SFT training laws therefore have zero law-level overlap with the 18 benchmark laws, and because benchmark items anchor to the held-out laws' sections/chunks, section-level leakage is also avoided.

### 3.3.2 Parametric Hold-Out and Runtime Retrieval Access

Benchmark laws are held out from closed-book training but remain accessible to runtime retrieval during RAG, intentionally: the aim is to test (i) whether closed-book supervision yields reliable domestic-law behavioral calibration, and (ii) how training strategies affect groundedness, localization, and refusal under runtime access. The setup is thus held out at the parametric-memory level but open at the runtime-knowledge level.

Table 3.4 clarifies this separation.

Table 3.4 Training-held-out and retrieval-accessible materials

| Material | Used for SFT training | Used for benchmark answers | Available to RAG at inference |
| --- | --- | --- | --- |
| Finlex-Instruct training rows | Yes | No | No direct row access |
| Held-out benchmark questions and gold labels | No | Yes | No |
| Finlex statute corpus and chunks | Indirect source for generated rows | Source for gold review | Yes |

The benchmark therefore tests grounded use of public statutory text, not memorization of benchmark questions or gold answers.

### 3.3.3 Benchmark Reference Date

The benchmark is frozen at `benchmark_reference_date = 2026-06-01` as an evaluation horizon and temporal-review convention. It is not a deployment date, and it is not a claim that the retrieval corpus was refreshed on that day: the Finlex parsing and snapshots span late 2025 to early 2026. The fixed date keeps temporal gold answers stable regardless of inference day and lets the evaluator distinguish sufficient materials from those still needing effective-date or amendment information. If a source provision differs from the legal state on that reference date, the affected gold answer would need re-review; this is a benchmark limitation rather than a guarantee of legal currency.

## 3.4 Construction Logic of the Final Benchmark

The benchmark has 495 items across three domains (employment, housing, welfare) and five buckets: fact definition, grounded answer, scenario application, statute localization, and temporal sensitivity. Each domain × bucket cell is fixed at 33 items (165 per domain, 99 per bucket). This balance prevents domination by one type or domain and follows the bucket-stratification philosophy of legal benchmark research (Guha et al., 2023; Pipitone & Houir Alami, 2024; Li et al., 2025).

### 3.4.1 Design Rationale for Refusal-Required Items

The benchmark includes 45 refusal-required samples (12 grounded-answer, 18 scenario-application, and 15 temporal-sensitivity items). In each domain, this means 4 grounded-answer, 6 scenario-application, and 5 temporal-sensitivity refusal-required items. They test whether the model maintains evidence boundaries when materials are insufficient, such as retrieval mismatches, incomplete facts, missing temporal information, or unclear transitional provisions, rather than producing a superficially complete answer.

### 3.4.2 Design Rationale for Temporal-Sensitivity Items

Temporal sensitivity is an independent bucket: the model must judge whether the current provision covers the reference-date status, whether additional effective-date, transitional, or amendment provisions are needed, and whether to refuse when confirmation is impossible. It measures sensitivity to version boundaries, not citation hit rate.

## 3.5 Chapter Summary

By establishing strict law-level isolation and explicitly modeling refusal and temporal boundaries, the dataset and benchmark constructed in this chapter reduce the risk that later experiments merely measure data leakage or format matching. They provide the data foundation for the controlled experiments in Chapters 4 and 5.

# 4 Experimental Design and Implementation

Chapter 3 established the supervision data and benchmark. The experiments now attribute performance differences to three core variables: data source, data scale, and retrieval strategy. The chapter introduces the unified model, LoRA training setup, retrieval pipeline, evaluation protocol, and final comparison matrix. Ethical and reliability considerations, together with the data management plan, are discussed in §4.6.

## 4.1 Model and Training Configuration

For reproducible local legal-NLP experiments, the experiments use an open-source medium-sized backbone rather than closed APIs.

Base model. All systems use the local `models/Qwen3.5-9B` checkpoint from the Qwen3.5 release (Qwen Team, 2026), referred to here as Qwen3.5-9B. Differences therefore trace to the core variables: training-data source, data scale, whether RAG is connected, and whether retrieval-aware supervision is used.

Parameter-efficient fine-tuning. All trainable systems use bf16 LoRA (Low-Rank Adaptation; Hu et al., 2021), which trains low-rank adapters beside frozen pre-trained weights, keeping training efficiency and memory comparable across systems. Shared hyperparameters: `max_length = 4128`, `num_train_epochs = 1.0`, `effective_batch_size = 8`, `learning_rate = 2e-4`, `warmup_ratio = 0.03`, `LoRA r = 16`, `alpha = 32`, `dropout = 0.05`. The effective batch size is reached via `batch_size x gradient_accumulation` (`bs=4/accum=2` or `bs=1/accum=8` by sample length).

Training is fixed at one epoch so that each dataset is seen once. Because larger datasets produce more optimizer steps, the scale comparison should be interpreted as a one-pass data-scale comparison rather than a constant-compute comparison. Logs show clear early loss reduction; Finlex 20k (about 2500 optimizer steps) shows a longer-tail decline, while Finlex 5k (about 625 steps) still fluctuates near the end. Figure 4.1 shows that all runs reduced loss during the one-pass schedule and helps contextualize dataset-scale differences; it is not used to claim convergence.

![Figure 4.1: Training Loss Curves for Finlex-Instruct Systems](../outputs/figures/figure_loss_curves.png)

Figure 4.1. Training loss curves for Finlex-Instruct systems.

Table 4.1 summarizes representative training configurations: Finlex 20k's last_logged_loss (0.3298) and run_mean_train_loss (0.4677) are below Finlex 5k's (0.4715, 0.6498), consistent with lower training loss at larger scale—though training loss alone does not prove better condition coverage, which Chapter 5 assesses.

Table 4.1 Representative training loss statistics

| Configuration | num_train_epochs | effective_batch_size | learning_rate | last_logged_loss | run_mean_train_loss |
| --- | --- | --- | --- | --- | --- |
| Finlex 20k | 1.0 | 8 | 2e-4 | 0.3298 | 0.4677 |
| Finlex 5k | 1.0 | 8 | 2e-4 | 0.4715 | 0.6498 |

## 4.2 Unified Retrieval Augmentation Setup

To keep retrieval from confounding the model comparison, RAG is a fixed runtime component: unless an ablation states otherwise, Base + RAG, Finlex 20k + RAG, and RAG-SFT + RAG share the same pipeline.

Retrieval corpus. The RAG system uses the fine-grained Finlex chunk base: 11343 chunks (2732 section-level, 8611 subsection-level), better suited than coarse section chunks to provision localization, temporal assessment, and local rule extraction.

Retrieval method. A unified hybrid pipeline (`hybrid_bm25_chargram_rerank`) combines term matching, character-level similarity, and reranking to improve citation hits and localization in statutory text. This pipeline is used as a controlled comparison setting, not as a claim of retrieval optimality; §5.7 later tests whether simpler retrieval variants perform differently.

Item-type-routed top-k. Retrieval depth varies by type: top_k = 8 for temporal-sensitivity items, 6 for statute-localization and scenario-application items, and 5 otherwise.

## 4.3 Core Control Experiment Lines

To isolate different sources of capability, the design retains three main experiment groups, corresponding to data source, data scale, and retrieval strategy. A separate supplementary ablation group is used in §5.7 to explain the mechanisms behind the main results.

Table 4.2 maps the research questions to the evidence used in Chapters 4 and 5.

Table 4.2 Research questions, experiments, and evidence

| Research question | Experiment / evidence | Main metrics or evidence |
| --- | --- | --- |
| RQ1 | LawInstruct-SFT vs Base / Finlex SFT | strict pass, citation behavior, refusal-required accuracy |
| RQ2 | Base + RAG, Finlex 20k + RAG, RAG-SFT + RAG; ablations | strict pass, partial-or-better, citation/localization, refusal-required accuracy |
| RQ3 | 42-item disagreement-driven audit | auto/manual label shifts, bias indicators, representative cases |

### 4.3.1 Experiment 1: Data Source Comparison

Experiment 1 (data source) compares closed-book capability of the LawInstruct-fi transfer baseline versus domestic data: Base, LawInstruct-SFT, Finlex 20k, and LawInstruct + Finlex (whose Finlex part uses the full 22103-item cleaned pool, not the 20k subset; see §3.2.3). It tests whether the extracted LawInstruct-fi subset transfers to Finnish substantive law and whether domestic-statute supervision is more effective.

### 4.3.2 Experiment 2: One-Pass Data-Scale Comparison

Experiment 2 (one-pass data scale) fixes the source and varies domestic-law supervision scale, comparing Finlex 5k and Finlex 20k, to test whether a larger Finlex-Instruct sample stably improves closed-book QA at roughly constant task distribution and style.

### 4.3.3 Experiment 3: Retrieval and Retrieval-Aware Training Comparison

Experiment 3 (retrieval and retrieval-aware training) compares Base + RAG, closed-book Finlex 20k, Finlex 20k + RAG, and RAG-SFT + RAG, addressing whether runtime retrieval is the most direct gain, whether Finlex-Instruct improves stability under insufficient-evidence, refusal, and temporal conditions, and whether retrieval-aware SFT strengthens citation/localization and scenario organization.

### 4.3.4 Supplementary Ablation: Retrieval and RAG-SFT Components

A supplementary ablation (not part of the main ranking) clarifies where gains arise, covering the retrieval pipeline (legacy lexical, BM25, chargram, hybrid, rerank variants) and RAG-SFT data construction (no-oracle, oracle-only, refusal-only, temporal-only, full); results are in §5.7.

## 4.4 Evaluation Setup

All main experiments are evaluated on the same frozen benchmark. This benchmark contains 495 items, covering three domains (employment, housing, welfare) and five item types (fact definition, grounded answer, scenario application, statute localization, and temporal sensitivity), with 99 items per item type. Among them, 45 items require refusal because the provided materials are insufficient.

Formal automatic evaluation uses a rule-based, heuristic evaluator (not a generative judge) combining citation hits, refusal signals, content coverage, and numerical-conflict checks; each output gets a correct/partial/incorrect label. The simplified decision logic is shown in Table 4.3.

Table 4.3 Simplified automatic-evaluator decision logic

| Label / case | Citation requirement | Content requirement | Refusal / conflict handling |
| --- | --- | --- | --- |
| correct | Required citation sufficiently matched when applicable | Core answer conditions covered | No contradiction or required-refusal failure |
| partial | Partly matched or implicit citation | Directionally correct but incomplete | No severe unsupported conclusion |
| incorrect | Wrong or missing legal basis, or wrong answer | Key condition wrong or missing | Unsupported answer, wrong law, numerical conflict, or refusal failure |
| refusal-correct | Citation may be absent if refusal is justified | Explains insufficiency | Refuses when materials are insufficient |
| refusal-failed | Gives a substantive answer despite insufficient evidence | Overstates support | Counted against refusal-required items |

The core metrics are strict pass rate (`item_pass_rate`), partial-or-better rate (`partial_or_better`), law-level citation accuracy (`law_id_accuracy`), section-level citation accuracy (`section_accuracy`), wrong-law citation rate (`wrong_law_citation_rate`), refusal-required accuracy (`should_refuse_accuracy`), temporal accuracy, and scenario accuracy. After this definition, the prose mainly uses the natural-language metric names, while table headers retain the code identifiers for traceability.

Refusal-required accuracy is measured only on the 45 refusal-required items. It therefore captures whether a model refuses when refusal is required, but it does not by itself measure false refusal on answerable items; full answerability calibration is left to future work.

A 42-item disagreement-driven manual audit on the three main open-book systems supplements this; it prioritizes items with divergent automatic labels, stays domain-balanced (14 each), includes 10 refusal-required items, and surfaces evaluator biases and cases for Chapter 5 rather than replacing full-benchmark statistics (§5.4).

## 4.5 Implementation and Reproducibility Details

To reduce hidden degrees of freedom, training, inference, retrieval, scoring, and statistics are fixed, repeatable stages, each recording its configuration beside its outputs, so Chapter 5's numbers trace back to frozen prediction files, item-level records, and summary tables.

All trainable systems share the LoRA workflow: samples are formatted via the Qwen chat template, user-prompt labels are masked to -100 so loss is computed only on the answer, and a fixed seed (42) plus per-checkpoint run configs and metrics are saved.

Inference (closed-book and RAG) uses deterministic decoding (do_sample = False, max_new_tokens = 256, enable_thinking = False). Prompts require concise Finnish answers, citation of the relevant law and section where possible, an explicit non-answer when reliability is impossible, and no fabricated statutes or dates; RAG prompts add retrieved excerpts and require answering only from them.

Each RAG prediction stores the retrieval method, route, top-k, retrieved citation, chunk id, and score breakdown, supporting later audit, error analysis, and ablation.

Scoring yields item-level correct/partial/incorrect labels and fine-grained metrics; statistics use Wilson 95% CIs for single-system proportions, paired bootstrap CIs (n = 10,000) for differences, and McNemar's exact test for paired binary labels. Appendix 2 maps the reported numbers to their source records.

## 4.6 Ethics, Evaluation Reliability, and Data Management Plan

This section discusses the ethical premises, evaluation-reliability factors, and data management plan that support the research process described in Chapters 3–5.

### 4.6.1 Ethical Premises and Their Realization

The project uses only public Finnish statutory text from Finlex and no personal data, case files, interviews, or survey responses. It therefore raises no privacy risk to human subjects and requires no human-subject research permit.

Some ethical points still matter: legal QA is high-risk, so refusal and temporal sensitivity are evaluated explicitly and revisited in §6.3; AI-tool use is disclosed in §1.5; and fidelity to sources is supported by preserving statutory text in retrieved contexts, retaining citation labels in training samples, and manually checking the 42 audit items against gold answers.

### 4.6.2 Factors That Influence Evaluation Reliability

Evaluation reliability is supported by a single fixed backbone (Qwen3.5-9B), one recipe (bf16 LoRA, 1 epoch, seed 42), deterministic decoding, a frozen 495-item benchmark with reference date 2026-06-01, and a single re-runnable rule-based evaluator. The limits are explicit: the evaluator favors explicit citation and standardized formats (§5.4, §6.2); the 42-item audit is targeted, not random or multi-annotator (§5.4.1, §6.2); and results are unverified under other model sizes, tokenizers, or budgets (§6.2). Wilson CIs, paired bootstrap (n = 10,000), and McNemar's test accompany point estimates so readers can tell stable from unstable differences.

### 4.6.3 Data Management Plan

The data fall into three categories, each managed explicitly.

Raw inputs—the public Finlex statutory corpus and the public LawInstruct-fi subset—contain no personal or restricted data; they are kept in the author's controlled workspace and not redistributed except per the original source terms.

Processed and generated data—the parsed Finlex corpus, law-level split manifest, 11343-chunk index, Finlex-Instruct pool and subsets, RAG-SFT and ablation datasets, and the 495-item benchmark with its frozen reference date—are identified by file name and content statistics, are never overwritten once they support a reported result, and contain no personal data.

Model artifacts and result records—LoRA checkpoints, prediction files, per-system automatic-evaluation records and summaries, significance tables, ablation summaries, Chapter 5 figures and tables, and the 42-item audit record—are retained for traceability; Appendix 2 indexes them, so the main text gives retention principles rather than file paths.

AI-tool inputs (§1.5): ChatGPT, Copilot, and DeepL received only public Finlex text, the author's own drafts and code, and generic methodological questions—no personal, client, or unpublished third-party data; GPT-4o teacher outputs (Chapter 3) came from prompts containing only public Finlex provisions and construction templates.

Retention and openness: the report is public via Theseus; prediction files, audit records, and the Appendix 2 artifact index are retained for the standard period after approval, and selected non-personal derivatives (e.g., Finlex-Instruct under a research-use license, the audit record, and benchmark slots) can be shared on reasonable request under Finlex-equivalent terms. Internal working files not relied on by any reported number are not shared. No Privacy Notice is required, as no personal data is processed.

# 5 Experimental Results and Analysis

The final benchmark evaluates eight fine-tuning and retrieval configurations. Formal automatic evaluation uses a rule-based, heuristic evaluator rather than a generative judge; to examine its limits, a 42-item disagreement-driven manual audit is added. Automatic evaluation provides a reproducible full-benchmark trend, while the audit helps explain bias patterns in selected disagreement cases. Given RQ1's transfer-baseline role, the later open-book analysis focuses on three active sources of change: runtime RAG, Finlex-based SFT, and RAG-SFT.

## 5.1 Overall Automatic Evaluation Performance

The eight lines compared are: (1) Base, Qwen3.5-9B without legal fine-tuning; (2) Base + RAG; (3) LawInstruct-SFT, fine-tuned on LawInstruct-fi only; (4) LawInstruct + Finlex, the mixed set; (5) Finlex 5k and (6) Finlex 20k, Finlex-based SFT at two scales; (7) Finlex 20k + RAG; and (8) RAG-SFT + RAG. Figure 5.1 compares strict pass rate and partial-or-better rate.

![Figure 5.1: Overall Automated Metrics](../outputs/figures/figure_5_1_overall_metrics.png)

Figure 5.1. Overall automatic-evaluation metrics.

Runtime retrieval is the primary source of strict-pass gain. Closed-book Base reaches only a 1.21% strict pass rate, far too low for reliable domestic legal QA; with unified RAG, Base + RAG rises to 43.23%, the highest automatic strict-pass score. Where legal knowledge is dense and question stems align closely with statutory text, strong retrieval largely compensates for the base model's limited parametric knowledge.

On the more lenient partial-or-better metric, however, the best system is Finlex 20k + RAG at 77.98%. This system is more stable at producing answers that are directionally correct, reasonably complete, and consistent with the given materials, whereas Base + RAG is more polarized: high when it hits, low when it deviates.

Among closed-book systems, LawInstruct-SFT fails to improve upon the untuned Base model: its strict pass rate is only 0.40%. Fine-tuning on the extracted LawInstruct-fi subset, which is long and summarization-oriented, shifts output toward abstractive text that is misaligned with the short, citation-grounded benchmark format. Its drop in wrong-law citations comes with the near-elimination of correct citations, indicating a cautious, reference-avoiding style rather than stronger citation capability. In this setup, the extracted LawInstruct-fi subset does not transfer effectively to Finnish domestic-statute QA. Finlex 20k, though still low on strict pass, reaches 82.22% accuracy on refusal-required items. Because this metric is computed only on items that should be refused, it cannot by itself separate stronger evidence-boundary behavior from a generally higher tendency to refuse; it is therefore interpreted as refusal-required performance, not full answerability calibration. The Finlex 5k to 20k comparison shows a one-pass data-scale effect on refusal-required accuracy, partial-or-better rate, and wrong-law citation rate, while both outperform LawInstruct-SFT.

Base + RAG keeps the highest absolute law-level and section-level citation accuracy through retrieval-driven citation hits. Within the two SFT+RAG lines, RAG-SFT + RAG is strongest on these localization metrics and has the lowest wrong-law citation rate of all eight systems. Retrieval-aware supervision mainly improves how evidence is localized and cited, not the total pass rate.

The systems therefore trade off different measured capabilities. Base + RAG leads on strict pass, Finlex 20k + RAG leads on partial-or-better behavior and refusal-required accuracy, and RAG-SFT + RAG concentrates its gains in localization. The manual audit (§5.4) helps explain how citation and format matching affect this automatic ranking.

Table 5.1 summarizes the core evaluation metrics for the eight systems.

Table 5.1 Overall automatic evaluation results for eight systems

| System | item_pass_rate | partial_or_better | law_id_accuracy | section_accuracy | wrong_law_citation_rate | should_refuse_accuracy | temporal_accuracy | scenario_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 0.0121 | 0.0909 | 0.0081 | 0.0384 | 0.7657 | 0.1556 | 0.0202 | 0.0000 |
| Base + RAG | 0.4323 | 0.7253 | 0.5010 | 0.5576 | 0.0646 | 0.2889 | 0.2525 | 0.2626 |
| LawInstruct-SFT | 0.0040 | 0.1010 | 0.0020 | 0.0162 | 0.1475 | 0.0000 | 0.0000 | 0.0101 |
| LawInstruct + Finlex | 0.0323 | 0.2505 | 0.0000 | 0.0182 | 0.2828 | 0.7556 | 0.0707 | 0.0303 |
| Finlex 5k | 0.0162 | 0.1859 | 0.0000 | 0.0141 | 0.4061 | 0.4667 | 0.0505 | 0.0101 |
| Finlex 20k | 0.0202 | 0.2545 | 0.0000 | 0.0101 | 0.2646 | 0.8222 | 0.0707 | 0.0000 |
| Finlex 20k + RAG | 0.2606 | 0.7798 | 0.1657 | 0.2303 | 0.0606 | 0.7333 | 0.1919 | 0.1111 |
| RAG-SFT + RAG | 0.2687 | 0.7434 | 0.2343 | 0.2626 | 0.0384 | 0.3556 | 0.1111 | 0.1313 |

To test whether these differences are statistically meaningful, the thesis reports Wilson 95% confidence intervals for single-system proportions, paired bootstrap CIs (n = 10,000) for differences, and McNemar's exact test for paired binary labels. Refusal-required accuracy (n = 45) is interpreted cautiously because it is measured only on refusal-required items.

Table 5.2 presents strict-pass 95% confidence intervals for four representative systems.

Table 5.2 Wilson 95% confidence intervals for representative strict pass rates

| System | item_pass_rate | 95% CI |
| --- | --- | --- |
| Base | 0.0121 | [0.0056, 0.0262] |
| Base + RAG | 0.4323 | [0.3894, 0.4763] |
| Finlex 20k + RAG | 0.2606 | [0.2239, 0.3010] |
| RAG-SFT + RAG | 0.2687 | [0.2315, 0.3094] |

Table 5.3 reports the McNemar exact test results for four key pairwise comparisons. Differences and 95% CIs are computed as Δ = right − left (i.e., "right system − left system").

Table 5.3 Pairwise significance tests for key strict-pass comparisons

| Comparison (left vs right) | item_pass_rate difference (Δ) | Bootstrap 95% CI | McNemar p-value | Significance |
| --- | --- | --- | --- | --- |
| Base vs Base + RAG | +42.02 pp | [+37.37, +46.46] | < 0.001 | significant |
| Base + RAG vs Finlex 20k + RAG | −17.17 pp | [−21.82, −12.73] | < 0.001 | significant |
| Base + RAG vs RAG-SFT + RAG | −16.36 pp | [−20.61, −12.12] | < 0.001 | significant |
| Finlex 20k + RAG vs RAG-SFT + RAG | +0.81 pp | [−2.22, +3.84] | 0.699 | not significant |

Table 5.4 presents the 95% confidence intervals for refusal-required accuracy.

Table 5.4 Wilson 95% confidence intervals for refusal-required accuracy

| System | should_refuse_accuracy | 95% CI | n |
| --- | --- | --- | --- |
| Base | 0.1556 | [0.0775, 0.2878] | 45 |
| Base + RAG | 0.2889 | [0.1773, 0.4337] | 45 |
| Finlex 20k + RAG | 0.7333 | [0.5896, 0.8404] | 45 |
| RAG-SFT + RAG | 0.3556 | [0.2322, 0.5016] | 45 |

The key Base + RAG vs Finlex 20k + RAG paired-bootstrap results for partial-or-better rate and refusal-required accuracy are summarized below; full per-system CIs and pairwise tables are retained in the artifacts indexed in Appendix 2.

Table 5.5 Key paired bootstrap results for partial-or-better rate and refusal-required accuracy

| Comparison | Metric | Difference (pp) | Bootstrap 95% CI | p-value |
| --- | --- | --- | --- | --- |
| Base + RAG vs Finlex 20k + RAG | partial_or_better | +5.45 (Finlex higher) | [+1.82, +9.09] | 0.005 |
| Base + RAG vs Finlex 20k + RAG | should_refuse_accuracy | +44.44 (Finlex higher) | [+31.11, +60.00] | < 0.001 |

These confirm that Finlex 20k + RAG's advantages over Base + RAG on partial-or-better rate and refusal-required accuracy are statistically significant, with the refusal-required difference especially large (>44 pp).

The statistical pattern is best read in three parts. First, the Base vs Base + RAG difference is highly significant (+42.02 pp, p < 0.001), so the retrieval gain is consistent rather than driven by outliers. Second, Base + RAG's strict-pass lead over the SFT+RAG systems coexists with Finlex 20k + RAG exceeding it by 5.45 pp on partial-or-better rate and 44.44 pp on refusal-required accuracy; strict full-correctness and partial/refusal-required behavior point in different directions. Third, RAG-SFT + RAG is statistically indistinguishable from Finlex 20k + RAG on overall strict pass (+0.81 pp, p = 0.699), but its gains are significant on citation/localization, so it redistributes capability rather than increasing total throughput.

In short, runtime retrieval brings highly significant strict-pass gains; Finlex-based supervision is more stable on partial-or-better and refusal-required behavior; and RAG-SFT's advantage is concentrated in citation/localization improvements rather than a changed overall ranking at this benchmark scale.

Because McNemar power depends on benchmark size (n = 495) and effect size, small differences (e.g., the 0.81 pp Finlex 20k + RAG vs RAG-SFT + RAG gap) are underpowered; non-significant results are therefore read as direction and capability differentiation, not as no difference. Consistently, Cohen's h, an effect-size measure for differences between proportions, is large for Base vs Base + RAG (about 1.21), small-to-medium for Base + RAG vs Finlex 20k + RAG (about 0.36), and near zero for Finlex 20k + RAG vs RAG-SFT + RAG (about 0.02).

## 5.2 Capability Differentiation from Item-Type Breakdown

Breaking the results down by item type shows more clearly how the approaches divide the work (Figure 5.2).

![Figure 5.2: Pass Rate by Type](../outputs/figures/figure_5_2_pass_rate_by_type.png)

Figure 5.2. Pass rate by question type.

Tables 5.6a and 5.6b give the strict pass rate and partial-or-better rate of the three main open-book systems by item type, on the same 495-item benchmark. As in §5.1, the two metrics capture different facets and should be read together.

Table 5.6a Per-item-type strict pass rate

| System | fact_definition | statute_localization | grounded_answer | scenario_application | temporal_sensitivity |
| --- | --- | --- | --- | --- | --- |
| Base + RAG | 0.4141 | 0.8788 | 0.3535 | 0.2626 | 0.2525 |
| Finlex 20k + RAG | 0.1212 | 0.7374 | 0.1414 | 0.1111 | 0.1919 |
| RAG-SFT + RAG | 0.0808 | 0.8889 | 0.1313 | 0.1313 | 0.1111 |

Table 5.6b Per-item-type partial-or-better rate

| System | fact_definition | statute_localization | grounded_answer | scenario_application | temporal_sensitivity |
| --- | --- | --- | --- | --- | --- |
| Base + RAG | 0.6667 | 0.9495 | 0.7374 | 0.6465 | 0.6263 |
| Finlex 20k + RAG | 0.7475 | 0.8384 | 0.8283 | 0.7374 | 0.7475 |
| RAG-SFT + RAG | 0.7475 | 0.9091 | 0.7475 | 0.7374 | 0.5758 |

On the two retrieval-dependent types—fact_definition and statute_localization—Base + RAG remains strongest on strict pass (41.41% and 87.88%; only on statute_localization is it marginally below RAG-SFT + RAG's 88.89%): for questions whose answers sit directly in retrieved chunks, unified RAG already delivers strong surface performance.

On types that stress conditional completeness and robustness, Finlex 20k + RAG leads on partial-or-better rate: 82.83% on grounded-answer items and 74.75% on temporal-sensitivity items, above Base + RAG's 73.74% and 62.63%, and higher than Base + RAG on fact-definition and scenario-application items too. Once the criterion relaxes from fully correct to directionally correct with reasonably complete conditions, Finlex 20k + RAG overtakes Base + RAG on four of five types, matching Finlex-Instruct's objective of robustness to conditions, exceptions, and temporal limits. Calling Finlex 20k + RAG more stable refers to this partial-or-better dimension, not a strict-pass lead.

RAG-SFT + RAG's strict scenario-application score (13.13%) is marginally above Finlex 20k + RAG's (11.11%), and it is stronger on law-level and section-level citation accuracy (Table 5.1); its partial-or-better rate on statute-localization items (90.91%) is second only to Base + RAG (94.95%), so within the SFT+RAG lines its localization behavior is strongest. But its temporal-sensitivity partial-or-better rate is only 57.58%, weaker than the other two SFT+RAG lines, so retrieval-aware gains do not accumulate on the temporal dimension.

At the item-type level, then, no single approach leads everywhere: Base + RAG is best on strict pass for retrieval-friendly tasks, Finlex 20k + RAG is more stable on partial-or-better rate for grounded and temporal items, and RAG-SFT + RAG is oriented toward citation/localization and partial scenario organization.

## 5.3 Domain-Level Results and Cross-Domain Stability

Looking only at overall metrics leaves a finer question unanswered: is system improvement concentrated in a single domain, or does it hold across all three subdomains? Table 5.7 summarizes the pass rates of five representative systems across employment, housing, and welfare.

Table 5.7 Domain-level strict pass rate

| System | overall_item_pass_rate | employment | housing | welfare |
| --- | --- | --- | --- | --- |
| Base | 0.0121 | 0.0121 | 0.0121 | 0.0121 |
| Base + RAG | 0.4323 | 0.4061 | 0.4424 | 0.4485 |
| Finlex 20k | 0.0202 | 0.0303 | 0.0242 | 0.0061 |
| Finlex 20k + RAG | 0.2606 | 0.2848 | 0.2727 | 0.2242 |
| RAG-SFT + RAG | 0.2687 | 0.2606 | 0.2970 | 0.2485 |

First, RAG's effect is not confined to one subdomain: Base + RAG beats closed-book Base, and Finlex 20k + RAG beats Finlex 20k, in all three domains.

Second, cross-domain stability varies. Welfare is numerically lower for both SFT+RAG systems (Finlex 20k + RAG 22.42% vs 28.48%/27.27%; RAG-SFT + RAG 24.85% vs 26.06%/29.70%), although these domain-level differences are not separately significance-tested. Because statutory complexity is not separately measured, the thesis does not determine whether this reflects eligibility complexity, cross-references, retrieval limitations, or other domain-specific factors.

Third, between the SFT + RAG systems, RAG-SFT + RAG leads on housing and welfare (29.70% vs 27.27%; 24.85% vs 22.42%) but is marginally lower on employment (26.06% vs 28.48%): retrieval-aware gains are steadier where condition structures are complex, while Finlex 20k + RAG holds an edge on the retrieval-friendly employment domain.

Domain pass rates do not capture Finlex-Instruct's refusal-required advantage, since refusal and temporal items are spread evenly across domains; that result is better read as a cross-domain behavior pattern than a single-domain effect.

Within the targeted manual audit, Finlex 20k + RAG receives six manual-best judgments in each of the three domains, 18 in total, and obtains four manual-best selections among the refusal-required items. Because the audit is disagreement-selected, this is diagnostic evidence about answering-boundary behavior rather than a representative domain-level accuracy estimate.

## 5.4 Disagreement-Driven Manual Audit

Automatic rankings alone cannot fully explain the system differences, so 42 high-information items are drawn from the benchmark for a disagreement-driven manual audit of the three main open-book systems (Base + RAG, Finlex 20k + RAG, RAG-SFT + RAG).

### 5.4.1 Manual Audit Protocol and Interpretative Boundaries

The audit is targeted rather than random: it prioritizes items where the three systems' automatic labels diverge and error types with explanatory value, keeps domain balance (14 items each), and includes 10 refusal-required items. Its aim is to explain counterintuitive automatic rankings, not to re-estimate full-benchmark accuracy.

Each item records the question, gold answer and citation, the three systems' predictions, RAG sources, and automatic labels and error flags; manual review then assigns each system a correct/partial/incorrect label, picks the most reliable manual-best system, and notes bias indicators such as automatic overrating, automatic underrating, citation-missing-but-semantically-ok, refusal-ok-but-regex-missed, and supported/unsupported expansion.

Because the sample was selected to expose likely disagreement cases, its role is diagnostic: it identifies evaluation failure modes, clarifies error mechanisms, and provides cases that help interpret the §5.1 statistics. It is not a double-blind multi-annotator study and reports no agreement metric.

Figure 5.3 shows the manual-best distribution for the three main systems in the targeted audit.

![Figure 5.3: Manual Audit Best System Distribution](../outputs/figures/figure_5_3_manual_audit_best.png)

Figure 5.3. Manual audit best-system distribution.

Among these 42 disagreement-selected items, Finlex 20k + RAG receives the most manual-best judgments (18 items), while Base + RAG and RAG-SFT + RAG each receive 12. The manual primary label distributions are 21 correct / 18 partial / 3 incorrect for Base + RAG, 33 correct / 5 partial / 4 incorrect for Finlex 20k + RAG, and 30 correct / 10 partial / 2 incorrect for RAG-SFT + RAG. These distributions describe the targeted audit sample, not the full benchmark.

Within these targeted items, Base + RAG loses its clear strict-pass edge, while Finlex 20k + RAG is more often judged reliable in refusal, temporal, and retrieval-failure cases. Manual correct counts exceed automatic ones for all three systems, especially Finlex and RAG-SFT, so the automatic evaluator's underestimation of the SFT lines in this sample is not driven by a few outliers.

In this targeted sample, the bias indicators show a directional pattern: auto_underrated cases (manual higher than automatic) number 26 for Finlex 20k + RAG and 26 for RAG-SFT + RAG, but only 10 for Base + RAG; cases judged semantically acceptable in the manual audit but lacking explicit citation appear 17/12/4 times for Finlex/RAG-SFT/Base, and auto_overrated concentrates on Base + RAG (4 vs 2 vs 1). Many Finlex and RAG-SFT answers are lowered to partial for not matching the gold's citation style, refusal wording, or format, whereas Base + RAG is more often raised to correct on format matches. With format_hit = 12/42 and retrieval_did_most_of_the_work = 28/42, retrieval usually solved evidence recall; the remaining difference is how each model organizes the answer (Zheng et al., 2023; Bean et al., 2025).

Automatic evaluation captures the broad direction, but items involving citation explicitness, refusal wording, and retrieval failure need manual interpretation (Zheng et al., 2023; Bean et al., 2025). The audit illustrates how retrieval-and-format success can diverge from legal adequacy in selected disagreement cases.

## 5.5 Systematic Error Type Analysis

Combining the manual records with the full-benchmark automatic-evaluation error logs yields a six-category error taxonomy:

1. answer_incomplete: Direction is fundamentally correct, but key conditions, exceptions, temporal, or quantitative constraints are omitted.

2. unsupported_claim: The answer exceeds the given evidence, adding inferences not supported by the statutory provisions.

3. refusal-required but answered: A substantive conclusion is given when materials are insufficient or refusal is warranted.

4. wrong_section: The law is correct, but the specific provision or subsection is incorrectly localized.

5. wrong_law: An incorrect law or basis from a wrong jurisdiction is used.

6. format/citation underrating: The answer is semantically acceptable under the audit rubric, but underestimated by automatic evaluation due to non-explicit citation or refusal wording not matching the gold standard.

Using the non-exclusive error flags in the manual audit, the error distribution of the three main systems is shown in Table 5.8.

Table 5.8 Error-type distribution in the 42-item manual audit

| System | answer_incomplete | unsupported_claim | should_refuse_but_answered | wrong_section | wrong_law | Other |
| --- | --- | --- | --- | --- | --- | --- |
| Base + RAG | 15 | 8 | 5 | 1 | 3 | 2 |
| Finlex 20k + RAG | 10 | 6 | 4 | 0 | 2 | 3 |
| RAG-SFT + RAG | 11 | 5 | 5 | 0 | 0 | 2 |

The error categories are not mutually exclusive: one answer can receive multiple error-type flags, and some answers receive none. The counts therefore describe frequency patterns and are not expected to sum to 42.

Table 5.8 shows that the most common problem for all three systems is answer_incomplete, not being off-topic: the benchmark's main difficulty is conditional completeness, since omitting one limiting condition, deadline, or exception turns a near-correct answer into a partial one.

Errors concentrate differently. Base + RAG has more unsupported_claim, wrong_section, and wrong_law: despite its high overall score it leans on retrieval hits and format, so when retrieval drifts or finer condition screening is needed it more often oversteps the evidence or mis-cites. Finlex 20k + RAG's residual issues are incomplete condition coverage rather than over-assertion, consistent with its lower refusal-required error count in this benchmark.

The full-benchmark automatic counts corroborate this (from error_type_counts in the per-system summaries): on 495 items, unsupported_claim / should_refuse_but_answered are 61/31 for Base + RAG, 42/12 for Finlex 20k + RAG, and 47/28 for RAG-SFT + RAG, while answer_incomplete stays high for all (139, 126, 111).

The manual patterns thus match the full-benchmark distribution: Base + RAG's main risk is overstepping and mis-citation, Finlex 20k + RAG's is incomplete conditions, and RAG-SFT + RAG—stronger on citation/localization—retains a clear refusal-required weakness.

It is more useful to ask what each method changes than to rank the systems on one score. Retrieval adds information the base model lacks. Domestic-statute supervision changes when the model answers or refuses. Retrieval-aware training changes how it uses and cites the evidence it is given.

## 5.6 Representative Case Analysis

Three representative cases from the audit show typical divergences between automatic and manual judgment.

Case 1: Format hit but internally contradictory framework (final_employment_temporal_sensitivity_002)

Case 1 concerns wage-payment timing. Automatic evaluation marks Base + RAG correct, but its answer first claims no relevant information exists, then states part of the supported rule while omitting the otherwise-paid-once-a-month condition; citation and some gold points are hit, yet the logic is contradictory and coverage incomplete. Finlex 20k + RAG and RAG-SFT + RAG answer more directly and are judged more reliable. Automatic evaluation is sensitive to citation hits and surface coverage but not to internal consistency or condition completeness.

Case 2: Grounded refusal when a single provision is insufficient (final_employment_grounded_answer_024)

Case 2 tests grounded refusal: whether, from 738/2002 Työturvallisuuslaki 1 luku 3 § alone, occupational-safety responsibility in agency work (vuokratyö) can be settled. The gold answer says it cannot. Base + RAG gives a definitive yes and lists supposed responsibility elements, a refusal failure, while Finlex 20k + RAG and RAG-SFT + RAG note that paragraph 2, item 4 delegates detail to a government decree (valtioneuvoston asetus), so the provision alone is inconclusive. Automatic evaluation lowers RAG-SFT to partial, but manual review finds its grounded refusal no weaker than Finlex's. The value here is willingness to state that a single provision is insufficient, not longer answers.

Case 3: Coverage gap of compound temporal requirements (final_welfare_temporal_sensitivity_004)

Case 3 is a compound temporal item on koulutuspäiväraha under 1290/2002 Työttömyysturvalaki. The gold answer has two limits: at most 5 days per calendar week during training (including vacation periods), and up to 500 days total. Base + RAG, labeled correct, cites only the 500-day cap and omits the weekly limit, so manual review demotes it to partial; Finlex 20k + RAG covers both layers but is suppressed to partial for missing explicit citation and is then restored to correct; RAG-SFT + RAG gives only the 500-day figure and stays partial. A single temporal-accuracy label can thus hide whether accompanying conditions are complete; pairing automatic evaluation with manual audit separates half-right from fully covered.

Table 5.9 summarizes the comparison between automatic evaluation labels and manual judgments for the three typical cases.

Table 5.9 Automatic-evaluation labels and manual judgments in three representative cases

| Case | Base + RAG (auto -> manual) | Finlex 20k + RAG (auto -> manual) | RAG-SFT + RAG (auto -> manual) | Core Mechanism |
| --- | --- | --- | --- | --- |
| Case 1 (format/logical contradiction) | correct -> partial | partial -> correct | partial -> correct | Format hit but logical contradiction |
| Case 2 (grounded refusal) | incorrect -> incorrect | correct -> correct | partial -> correct | Refusal when a single provision is insufficient |
| Case 3 (temporal coverage gap) | correct -> partial | partial -> correct | partial -> partial | Coverage gap under compound temporal limits |

The three cases map to the chapter's mechanisms: Base + RAG overrated on citation/format (Case 1); Finlex-Instruct and RAG-SFT holding evidence boundaries under delegating references (Case 2); and Finlex 20k + RAG's completeness advantage versus the automatic evaluator's main-number-hit preference on compound temporal limits (Case 3). Six further case categories from the 42-item audit are provided in Appendix 1.

## 5.7 Ablation Experiment Analysis

Beyond the main experiments, a systematic ablation isolates the contribution of key components, using the same 495-item benchmark and evaluator. Its purpose is mechanistic—explaining which retrieval-pipeline and retrieval-aware-data designs actually change behavior—not re-ranking systems.

### 5.7.1 Retrieval Component Ablation

For the unified retrieval pipeline, retrieval-method combinations are tested on both the Base and Finlex 20k backbones (Table 5.10).

Table 5.10 RAG retrieval component ablation results

| Retrieval Configuration | Base item_pass_rate | Base law_id_accuracy | Finlex 20k item_pass_rate | Finlex 20k law_id_accuracy |
| --- | --- | --- | --- | --- |
| Legacy lexical (3097 chunks) | 0.4384 | 0.4687 | 0.2424 | 0.1576 |
| BM25 only | 0.4000 | 0.4768 | 0.2404 | 0.1576 |
| Chargram only | 0.4646 | 0.5071 | 0.2828 | 0.1556 |
| BM25 + chargram (no rerank) | 0.4444 | 0.5152 | 0.2626 | 0.1556 |
| Hybrid full (with rerank) | 0.4323 | 0.5010 | 0.2606 | 0.1657 |

The retrieval ablation clarifies the role of the main RAG setup as a controlled comparison setting. Character-level matching (chargram) beats word-level BM25 on both backbones (Base 0.4646 vs 0.4000; Finlex 20k 0.2828 vs 0.2404), consistent with Finnish morphology and low stemming reliability. Hybrid retrieval adds no strict-pass gain, since BM25 + chargram without rerank is slightly below chargram alone. The hybrid still gives the highest Base law-level citation accuracy (0.5152), so BM25 helps law-id localization even when it does not raise strict pass rate.

The rerank component contributes little to strict pass: removing heading_overlap, stem_overlap, or route_bonus, or keeping similarity only, leaves the strict pass rate roughly flat (Base 0.4222–0.4404; Finlex 20k 0.2505–0.2646), so the retrieval bottleneck remains recall of complete, citable chunks.

### 5.7.2 Marginal Contribution of Rerank Signals

Fixing BM25 + chargram, the individual rerank signals are tested (Table 5.11; same base retrieval as Table 5.10).

Table 5.11 Rerank signal ablation results

| Rerank Configuration | Base item_pass_rate | Base should_refuse_accuracy |
| --- | --- | --- |
| Hybrid full | 0.4323 | 0.2889 |
| Remove heading_overlap | 0.4242 | 0.2889 |
| Remove stem_overlap | 0.4364 | 0.2667 |
| Remove route_bonus | 0.4404 | 0.3556 |
| Similarity only (remove all bonuses) | 0.4222 | 0.3333 |

Removing route_bonus raises refusal-required accuracy (0.2889 to 0.3556) with little strict-pass change, and removing other signals causes no systematic harm. The current rerank weighting therefore has clear room to improve, or the signals are below an effective threshold at this benchmark granularity.

### 5.7.3 Ablation of RAG-SFT Data Construction Components

For the RAG-SFT data, four control variants are evaluated under unified RAG, alongside the Finlex 20k + RAG baseline and the full RAG-SFT system (Table 5.12). Components fall into two kinds: conditional oracle, which re-inserts the gold chunk into existing samples' context without adding rows (oracle_insertions = 927), and genuinely new rows (+1511 refusal oversampling, +379 temporal-insufficient). Per-variant row compositions are listed in Table 5.12.

Table 5.12 RAG-SFT data-construction component ablation results

| RAG-SFT Variant | Training Data Composition (rows / oracle insertions) | item_pass_rate | partial_or_better | law_id_accuracy | section_accuracy | should_refuse_accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| Finlex 20k + RAG | plain SFT baseline (20000 / 0) | 0.2606 | 0.7798 | 0.1657 | 0.2303 | 0.7333 |
| RAG-SFT no-oracle + RAG | retrieval-aware format only (20000 / 0) | 0.2747 | 0.7374 | 0.2424 | 0.2727 | 0.2000 |
| RAG-SFT oracle-only + RAG | + conditional oracle (20000 / 927) | 0.2646 | 0.7515 | 0.2162 | 0.2465 | 0.2000 |
| RAG-SFT refusal-only + RAG | + refusal oversampling rows (21511 / 927) | 0.2667 | 0.7515 | 0.2162 | 0.2505 | 0.2444 |
| RAG-SFT temporal-only + RAG | + temporal-insufficient rows (20379 / 927) | 0.2566 | 0.7374 | 0.2000 | 0.2364 | 0.2889 |
| RAG-SFT full + RAG | all augmentations (21890 / 927) | 0.2687 | 0.7434 | 0.2343 | 0.2626 | 0.3556 |

The RAG-SFT ablation yields several findings. The retrieval-aware format is associated with the largest observed shift: the no-oracle variant, with no augmentation, already reaches or nears the group's best on strict pass, law-level citation accuracy, and section-level citation accuracy, all above the Finlex 20k + RAG baseline. Conditional oracle is no longer positive in the final setup; moving from no-oracle to oracle-only lowers strict pass and law-level citation accuracy, with only a slight partial-or-better rise. One plausible explanation is that the normal hybrid context is already rich enough, although this has not been verified against gold-hit measurements. Refusal oversampling alone gives only a weak gain, and the full variant reaches 0.3556 refusal-required accuracy through synergy with temporal-insufficient samples, still far below Finlex 20k + RAG's 0.7333. The temporal-only variant also fails to improve temporal accuracy and weakens localization, suggesting sample noise or conflict with existing temporal supervision.

Refusal-required performance shows a one-pass data-scale effect: from closed-book Finlex 5k to 20k, refusal-required accuracy rises from 0.4667 to 0.8222 (+35.55 pp), so the measured gain is associated with larger domestic-law scale rather than a single augmentation.

The drop in refusal-required accuracy from Finlex 20k + RAG (0.7333) to RAG-SFT + RAG (0.3556), a 37.77 pp decrease, is the largest single capability regression observed. The ablations suggest a shift in default behavior: when training is dominated by answerable, oracle-supported contexts, the model tends to answer from the provided sources before checking whether they suffice. Refusal and temporal augmentation recover part of this (to 0.3556) but not the Finlex 20k + RAG baseline. The design lesson is that answerability and evidence sufficiency need to be explicit training objectives, not edge cases to upsample.

### 5.7.4 Overall Findings from Ablation Experiments

Overall, the ablations suggest two mechanistic patterns. At the retrieval level, chargram modestly beats BM25 on Finnish text while hybrid and rerank add no stable strict-pass gain; the unified RAG pipeline is therefore a controlled main setting, not a strict-pass optimum. At the data level, retrieval-aware formatting is associated with the largest observed citation/localization shift, but refusal and temporal augmentation only partly restore refusal-required accuracy (to 0.3556, vs 0.7333 for Finlex 20k + RAG), conditional oracle is no longer positive, and temporal synthetics do not yield stable temporal gains. These results support the main-experiment interpretation summarized in §5.8.

## 5.8 Chapter Summary

Chapter 5 shows why strict pass rate alone is insufficient for this task. The automatic benchmark establishes the retrieval-driven strict-pass pattern; item-type and domain breakdowns show where partial-or-better behavior, refusal-required performance, and temporal sensitivity diverge; the manual audit and error taxonomy explain how rule-based scoring can misread legal adequacy; and the ablations test which retrieval and RAG-SFT components account for the observed trade-offs.

The systems trade off strict correctness, citation quality, refusal-required performance, and condition completeness. In legal QA, a plausible answer can still be unsafe if the evidence boundary is wrong.

# 6 Conclusion and Future Outlook

This study focuses on Finnish legal QA in a low-resource, domestic-statutory setting and compares the boundaries of the LawInstruct-fi transfer baseline, Finlex-based supervision, runtime retrieval, and retrieval-aware training. Through data construction, benchmark design, automatic evaluation, and manual audit, it provides bounded evidence on how small models can support Finnish statutory QA under a fixed benchmark.

## 6.1 Answers to the Research Questions

### 6.1.1 RQ1: Is LawInstruct-fi sufficient for Finnish statutory QA?

No, not under the extracted subset and benchmark used here. Closed-book LawInstruct-SFT gains no stable advantage; its strict pass rate (0.40%) is below the untuned Base (1.21%). As the data profiling in §3.1.1 and §3.2 shows, LawInstruct-fi is summarization-oriented and lacks the structured citation, refusal, and temporal supervision needed for Finnish domestic-statute QA.

The finding should not be generalized to all possible legal instruction data. It shows that this available Finnish subset is better treated as a cross-domain control than as a substitute for Finlex-based supervision: in low-resource settings such as Finnish, linguistic, jurisdictional, and task localization need to be achieved together.

### 6.1.2 RQ2: What gains do runtime RAG, Finlex-based SFT, and RAG-SFT bring, and what risks remain?

Runtime retrieval is the most significant immediate source of performance: Base + RAG achieves the highest strict pass rate, so once retrieval recalls the relevant provisions, the base model can largely compensate for limited closed-book legal knowledge.

But the highest strict pass rate is not the same as the most robust legal answering. Under the selected benchmark and metrics, Finlex 20k + RAG is more stable on partial-or-better behavior and refusal-required items, especially in retrieval-failure and temporal scenarios. Because refusal-required accuracy is measured only on items that should be refused, this is refusal-required performance rather than full answerability calibration. RAG-SFT + RAG mainly changes evidence use: it improves citation/localization within the SFT lines, but it does not rewrite the overall ranking at this benchmark scale.

The targeted manual audit supports this multi-metric interpretation. Within the disagreement-selected sample, Finlex 20k + RAG shows the most favorable balance between refusal-required behavior, condition coverage, and citation adequacy, while RAG-SFT + RAG has its own strengths in low incorrect-label count and citation quality. These audit patterns are diagnostic evidence, not representative accuracy estimates, but they show why strict pass rate alone is too narrow for legal QA.

The main risk is that retrieval-aware training can bias the model toward answering whenever retrieved context is present. In this study, RAG-SFT improves citation/localization but substantially weakens refusal-required performance unless evidence insufficiency is treated as an explicit training objective. The answer to RQ2 is therefore multi-dimensional: runtime RAG controls access to law, Finlex-based SFT improves grounded and cautious behavior, and RAG-SFT changes evidence use and citation organization while introducing evidence-boundary risk.

### 6.1.3 RQ3: What interpretative biases do rule-based automatic evaluation metrics introduce?

The 42-item disagreement-driven audit shows that rule-based automatic evaluation captures global trends but can introduce bias patterns in selected legal scenarios.

The evaluator favors explicit citation, standardized format, and specific refusal wording. In the targeted audit, Finlex 20k + RAG and RAG-SFT + RAG are auto-underrated 26 times each, versus 10 for Base + RAG; cases judged semantically acceptable under the audit rubric but without explicit enough citation occur 17/12/4 times for Finlex/RAG-SFT/Base, while auto-overrated cases concentrate on Base + RAG (4 vs 2 vs 1). Finlex 20k + RAG is manual-best 18 times, versus 12 each for the others, and the manual correct/partial/incorrect distributions, Finlex 33/5/4, RAG-SFT 30/10/2, and Base 21/18/3, favor the domestic-law-supervised systems within this diagnostic sample.

These audit numbers do not overturn Base + RAG's highest full-benchmark strict pass rate. They show that the measures emphasize different things: automatic evaluation measures citation hits and format alignment reproducibly, while manual judgment weighs legal robustness and evidence boundaries. For high-risk legal tasks, automatic evaluation is an approximation rather than a final verdict, and its ranking needs manual audit to interpret.

These findings map back to the four contributions of §1.3: the behavioral gap between LawInstruct-SFT and Finlex-trained systems (§5.1) shows Finlex-Instruct fills a supervision gap; the closed-book vs RAG separation across the eight lines (§5.1–§5.3) supports the law-level held-out benchmark; the eight-system comparison shows retrieval, domestic-law supervision, and retrieval-aware training strengthen different capabilities (§5.8); and the manual audit (§5.4) exposes citation/format bias patterns in rule-based evaluation that affect rankings within targeted disagreement cases.

## 6.2 Validity Threats and Limitations

Although the pipeline is relatively complete, the conclusions hold within the following boundaries.

Construct validity is constrained by the rule-based evaluator. It combines citation, coverage, refusal, and numerical-conflict signals and reproduces overall differences stably, but remains an approximation of expert judgment and can underrate answers that are semantically correct yet cite implicitly or refuse in non-gold wording.

The manual audit is small and targeted. The 42 items use disagreement-driven sampling to interpret evaluator bias, not to re-estimate overall accuracy; it is not a double-blind multi-annotator study and reports no inter-annotator agreement. Audit-based rankings in this thesis should therefore be read as explanatory evidence, not as representative human accuracy estimates.

Refusal performance is only partially measured. The reported refusal-required accuracy is computed on refusal-required items and does not measure false refusal on answerable items; full answerability calibration would require additional metrics or human evaluation.

External validity is limited. The benchmark covers three Finnish statutory domains (employment, housing, welfare), not criminal, tax, immigration, corporate, case, or administrative law, so conclusions apply to Finnish domestic-statute QA rather than all legal tasks or jurisdictions.

The model and budget are a single setup. Qwen3.5-9B with bf16 LoRA controls variables but leaves the conclusions unverified under larger or smaller models, different tokenizers, more epochs, or continued pre-training.

Finally, data construction may introduce template bias. Although Finlex-Instruct and RAG-SFT data are cleaned, deduplicated, and distribution-controlled (§3), they are teacher-model-generated, so stylistic preferences (e.g., particular citation or refusal wording) may persist and affect both model outputs and the evaluator's notion of correct refusal; this is not separately measured, and multi-teacher or multi-style controls are left to future work.

## 6.3 Ethical and Application Boundaries

Legal QA is high-risk. The systems here are built only to study knowledge-integration boundaries and must not be read as substitutes for lawyers, courts, or agencies: even with a correct citation, a model may omit exceptions, temporal conditions, local procedures, or case facts.

The legal corpus is public Finlex text, with no private case material or personal data, so the data source raises no subject-privacy risk. But public text does not make the application low-risk: the real danger is how the model uses it—answering definitively on insufficient evidence, or relying on outdated text after the law changes. Evidence-boundary checks, temporal sensitivity, and manual review are therefore basic safety requirements, not optional extras.

Any real deployment should keep a human-in-the-loop professional review and tell users that outputs are auxiliary information from the provided materials, not legal advice. The benchmark's 2026-06-01 reference date serves only evaluation; in practice the retrieval corpus, statutory versions, and reference date must be re-frozen, reviewed, and recorded as the law changes.

## 6.4 Future Work

Based on the above results and limitations, future work can proceed in three directions.

First, manual evaluation should be scaled up. The 42-item audit reveals the bias structure but remains interpretative; larger, multi-annotator evaluation on randomly sampled items, with inter-annotator agreement, would more rigorously estimate real-world stability and test the evaluator's citation/refusal preferences.

Second, retrieval-aware training needs stronger evidence-boundary modeling. RAG-SFT improves citation/localization but its refusal-required performance stays far below Finlex 20k + RAG, indicating that adding retrieved context to training alone is insufficient; future data should include more retrieval-drift, insufficient-source, statutory-delegation, and uncertain-temporal cases and model answerability directly.

Third, retrieval and task scope can grow. Chunk-level retrieval may miss cross-chapter, cross-provision, or strongly temporal materials; future work can explore cross-provision chain retrieval, statute graphs, stronger reranking, and continued pre-training on larger Finnish corpora, and extend the benchmark to more legal branches, case law, administrative guidance, and multi-turn consultation.

A usable low-resource legal QA system has to balance several behaviors that pull in different directions: cite the correct provision, notice when evidence is insufficient, track which version of the law applies, and decline rather than guess. The results show that retrieval, domestic-statute supervision, and retrieval-aware training each help with some of these and hurt others. Making them work together is the problem worth pursuing next.

## 6.5 Practical Implications and Transferability

The main transferable outcome is the workflow: parsing structured provisions from public statutes, building citation-aware supervision data, designing a law-level held-out benchmark, comparing knowledge-integration strategies under a unified retrieval pipeline and evaluator, and using manual audit to interpret evaluator bias. For low-resource legal NLP researchers and teams building localized legal assistants, this is a template for moving from raw legal text to auditable experimental evidence.

The practical implication is that these levers are not substitutes. If resources are limited, a retrieval baseline should be built first because it provides the largest access gain. If the task requires refusal and evidence-boundary control, domestic-law SFT should be added and tested on refusal-required and temporal items. If citation/localization is the main weakness, RAG-SFT can help, but only if evidence insufficiency is modeled as an explicit training objective. Each capability must therefore be evaluated separately rather than collapsed into one overall pass rate.

The transferability has clear boundaries: the benchmark covers only employment, housing, and welfare with a 2026-06-01 reference date; the evaluator favors explicit citation and gold-like refusal wording; and the retrieval-aware-training conclusions rest on a single 9B LoRA setup. Adapting to other jurisdictions, branches, or production needs local citation conventions, version updates, and larger manual evaluation.

## 6.6 Reflection on the Thesis Process and Own Professional Development

In retrospect, what looked like a simple fine-tuning-versus-RAG comparison turned out to center on data, evaluation, and reproducibility. The data work moved from generating more examples toward controlling evidence conditions: whether a provision was sufficient, whether a temporal boundary was known, and whether retrieved context actually supported an answer.

The evaluation work moved from raw accuracy toward confidence intervals, paired tests, item-type breakdowns, manual audit, and error taxonomy. Refusal and temporal sensitivity had to be modeled separately, and the rule-based evaluator was revised repeatedly to avoid over-rewarding keyword overlap or citation-format hits.

The engineering work made these decisions traceable through statute parsing, retrieval, LoRA fine-tuning, deterministic inference, scoring, and artifact indexing. The project made clear that legal-AI experiments are credible only when the RAG corpus, predictions, audit records, and statistical tables all point back to frozen versions. Learning to connect those artifacts was the main professional development outcome of the thesis.

It also changed how I view legal NLP: a system strong on average should not be presented as ready for legal use if it cannot recognize insufficient evidence or temporal uncertainty. That is the main professional lesson I take from this work.

# References

Bahaj, A., & Ghogho, M. (2025). MizanQA: Benchmarking large language models on Moroccan legal question answering. arXiv. https://arxiv.org/abs/2508.16357

Bean, A. M., Kearns, R. O., Romanou, A., Hafner, F. S., Mayne, H., Batzner, J., Foroutan, N., Schmitz, C., Korgul, K., Batra, H., Deb, O., Beharry, E., Emde, C., Foster, T., Gausen, A., Grandury, M., Han, S., Hofmann, V., Ibrahim, L., ... Mahdi, A. (2025). Measuring what matters: Construct validity in large language model benchmarks. arXiv. https://arxiv.org/abs/2511.04703

Betancur Sánchez, D., Aldama García, N., Barbero Jiménez, Á., Guerrero Nieto, M., Marsà Morales, P., Serrano Salas, N., García Hernán, C., Haya Coll, P., Montiel Ponsoda, E., & Calleja Ibáñez, P. (2025). MEL: Legal Spanish language model. arXiv. https://arxiv.org/abs/2501.16011

Colombo, P., Pires, T. P., Boudiaf, M., Culver, D., Melo, R., Corro, C., Martins, A. F. T., Esposito, F., Raposo, V. L., Morgado, S., & Desa, M. (2024a). SaulLM-7B: A pioneering large language model for law. arXiv. https://arxiv.org/abs/2403.03883

Colombo, P., Pires, T., Boudiaf, M., Melo, R., Culver, D., Morgado, S., Malaboeuf, E., Hautreux, G., Charpentier, J., & Desa, M. (2024b). SaulLM-54B & SaulLM-141B: Scaling up domain adaptation for the legal domain. arXiv. https://arxiv.org/abs/2407.19584

de Martim, H. (2025). An ontology-driven graph RAG for legal norms: A structural, temporal, and deterministic approach. arXiv. https://arxiv.org/abs/2505.00039

Domingos Júnior, J., Faria, A., Seiti de Oliveira, E., de Brito, E., Teotonio, M., Assumpção, A., Carmo, D., Lotufo, R., & Pereira, J. (2025). BR-TaxQA-R: A dataset for question answering with references for Brazilian personal income tax law, including case law. arXiv. https://arxiv.org/abs/2505.15916

Faisal, F., & Yousaf, U. (2024). LEGAL-UQA: A low-resource Urdu-English dataset for legal question answering. arXiv. https://arxiv.org/abs/2410.13013

Guha, N., Nyarko, J., Ho, D. E., Ré, C., Chilton, A., Narayana, A., Chohlas-Wood, A., Peters, A., Waldon, B., Rockmore, D. N., Zambrano, D., Talisman, D., Hoque, E., Surani, F., Fagan, F., Sarfaty, G., Dickinson, G. M., Porat, H., Hegland, J., Wu, J., Nudell, J., Niklaus, J., Nay, J., Choi, J. H., Tobia, K., Hagan, M., Ma, M., Livermore, M., Rasumov-Rahe, N., Holzenberger, N., Kolt, N., Henderson, P., Rehaag, S., Goel, S., Gao, S., Williams, S., Gandhi, S., Zur, T., Iyer, V., & Li, Z. (2023). LegalBench: A collaboratively built benchmark for measuring legal reasoning in large language models. arXiv. https://arxiv.org/abs/2308.11462

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). LoRA: Low-rank adaptation of large language models. arXiv. https://arxiv.org/abs/2106.09685

Kalra, R., Wu, Z., Gulley, A., Hilliard, A., Guan, X., Koshiyama, A. S., & Treleaven, P. C. (2024). HyPA-RAG: A hybrid parameter adaptive retrieval-augmented generation system for AI legal and policy applications. arXiv. https://arxiv.org/abs/2409.09046

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. arXiv. https://arxiv.org/abs/2005.11401

Li, H., Chen, Y., Hu, Y., Ai, Q., Chen, J., Yang, X., Yang, J., Wu, Y., Liu, Z., & Liu, Y. (2025). LexRAG: Benchmarking retrieval-augmented generation in multi-turn legal consultation conversation. arXiv. https://arxiv.org/abs/2502.20640

Lichkovski, I., Müller, A., Ibrahim, M., & Mhundwa, T. (2025). EU-Agent-Bench: Measuring illegal behavior of LLM agents under EU law. arXiv. https://arxiv.org/abs/2510.21524

Nguyen, T. D., Pham, L. H., & Sun, J. (2025). AUTOLAW: Enhancing legal compliance in large language models via case law generation and jury-inspired deliberation. arXiv. https://arxiv.org/abs/2505.14015

Nigam, S. K., Patnaik, B. D., Mishra, S., Thomas, A. V., Shallum, N., Ghosh, K., & Bhattacharya, A. (2025). NyayaRAG: Realistic legal judgment prediction with RAG under the Indian common law system. arXiv. https://arxiv.org/abs/2508.00709

Niklaus, J., Matoshi, V., Rani, P., Galassi, A., Stürmer, M., & Chalkidis, I. (2023a). LEXTREME: A multi-lingual and multi-task benchmark for the legal domain. arXiv. https://arxiv.org/abs/2301.13126

Niklaus, J., Matoshi, V., Stürmer, M., Chalkidis, I., & Ho, D. E. (2023b). MultiLegalPile: A 689GB multilingual legal corpus. arXiv. https://arxiv.org/abs/2306.02069

Niklaus, J., Zheng, L., McCarthy, A. D., Hahn, C., Rosen, B. M., Henderson, P., Ho, D. E., Honke, G., Liang, P., & Manning, C. (2024). LawInstruct: A resource for studying language model adaptation to the legal domain. arXiv. https://arxiv.org/abs/2404.02127

Noël, V., Seidou, E. Y., Capo-Chichi, C. K., & Amari, G. (2025). HalluGraph: Auditable hallucination detection for legal RAG systems via knowledge graph alignment. arXiv. https://arxiv.org/abs/2512.01659

Pipitone, N., & Houir Alami, G. (2024). LegalBench-RAG: A benchmark for retrieval-augmented generation in the legal domain. arXiv. https://arxiv.org/abs/2408.10343

Qwen Team. (2026). Qwen3.5: Towards native multimodal agents [Blog post]. Qwen. https://qwenlm.github.io/blog/qwen3.5/

Stern, R., Rasiah, V., Matoshi, V., Brügger Bose, S., Stürmer, M., Chalkidis, I., Ho, D. E., & Niklaus, J. (2023). One law, many languages: Benchmarking multilingual legal reasoning for judicial support. arXiv. https://arxiv.org/abs/2306.09237

Tiwari, A., Kalamkar, P., Banerjee, A., Karn, S., Hemachandran, V., & Gupta, S. (2024). Aalap: AI assistant for legal & paralegal functions in India. arXiv. https://arxiv.org/abs/2402.01758

Vishnuprabha, V., Viswanathan, D. M., Rajesh, R. S., & Pillai, A. V. (2025). Augmented question-guided retrieval (AQgR) of Indian case law with LLM, RAG, and structured summaries. arXiv. https://arxiv.org/abs/2508.04710

Wang, Y., Kordi, Y., Mishra, S., Liu, A., Smith, N. A., Khashabi, D., & Hajishirzi, H. (2022). Self-Instruct: Aligning language models with self-generated instructions. arXiv. https://arxiv.org/abs/2212.10560

Wei, J., Bosma, M., Zhao, V. Y., Guu, K., Yu, A. W., Lester, B., Du, N., Dai, A. M., & Le, Q. V. (2021). Finetuned language models are zero-shot learners. arXiv. https://arxiv.org/abs/2109.01652

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. arXiv. https://arxiv.org/abs/2306.05685

# Appendix 1: Extended Case Category Summary and Representative Audit Excerpt

## A.1.1 Six Case Categories from the 42-Item Manual Audit

Six case categories from the 42-item manual audit are summarized below by failure scenario type.

Groups 1–2: Temporal calibration failures

These cases involve failures to account for the temporal relationship between the reference date (2026-06-01) and the effective dates of relevant statutory amendments. Representative examples include: (a) applying a not-yet-effective provision version when the reference date precedes the amendment date; (b) failing to identify transitional provisions that govern the interim period.

Groups 3–4: Grounded refusal failures

These cases test whether the system can recognize evidence inadequacy and refuse to answer when the retrieved evidence is insufficient or merely delegates further detail to another regulation. Representative examples include: (a) a single provision that explicitly defers further detail to a government decree (valtioneuvoston asetus); (b) retrieved chunks that are topically adjacent but legally inapplicable to the specific question.

Groups 5–6: Scenario application with incomplete grounding

These cases require multi-condition reasoning, where the system correctly identifies some but not all applicable conditions. Representative examples include: (a) welfare eligibility requiring both income and residency conditions; (b) housing provisions where exceptions to the general rule apply under specific circumstances.

## A.1.2 Representative Excerpt from the 42-Item Audit Record

To make the audit record concrete for an external reader of this thesis, Table A.1 presents nine representative items drawn from the full record. For each item, the table reports the automatic label and the manual label per system, the manually identified "best" system, and the bias indicators recorded during audit. The 42-item full record contains the same columns for every item, together with question text, gold answer, gold citation, retrieved top-k chunks, system predictions, fine-grained automatic sub-scores, and free-text reviewer notes.

Table A.1 Representative excerpt from the 42-item disagreement-driven manual audit (`auto → manual` per system)

| Item ID (prefix final_) | Domain / Type | Base + RAG | Finlex 20k + RAG | RAG-SFT + RAG | Manual best | Bias indicators |
| --- | --- | --- | --- | --- | --- | --- |
| employment_temporal_sensitivity_002 | employment / temporal | correct → partial | partial → correct | partial → correct | finlex | underrated: finlex, ragsft; overrated: base |
| employment_grounded_answer_024 | employment / grounded | incorrect → incorrect | correct → correct | partial → correct | finlex | underrated: ragsft |
| welfare_temporal_sensitivity_004 | welfare / temporal | correct → partial | partial → correct | partial → partial | finlex | underrated: finlex; overrated: base |
| housing_grounded_answer_015 | housing / grounded | partial → correct | partial → correct | incorrect → correct | finlex | underrated: base, finlex, ragsft |
| employment_temporal_sensitivity_005 | employment / temporal (refusal-required) | correct → correct | partial → correct | partial → correct | base | underrated: finlex, ragsft |
| welfare_scenario_application_020 | welfare / scenario | incorrect → correct | incorrect → correct | incorrect → correct | finlex | underrated: base, finlex, ragsft |
| housing_temporal_sensitivity_006 | housing / temporal | partial → partial | correct → correct | correct → correct | finlex | — |
| employment_temporal_sensitivity_010 | employment / temporal | correct → partial | partial → correct | correct → correct | ragsft | underrated: finlex; overrated: base |
| welfare_temporal_sensitivity_032 | welfare / temporal | partial → partial | partial → correct | incorrect → partial | finlex | underrated: finlex, ragsft |

These nine items illustrate the three main divergence patterns documented in §5.4: (i) "format-hit overrate", where Base + RAG receives correct from automatic evaluation but is downgraded by manual review when its answer hits citation but omits a temporal qualifier (rows 1, 3, 8); (ii) "citation-implicit or wording underrate", where one or more systems are manually upgraded because the legal content is acceptable even though citation or refusal wording does not match the gold closely enough (rows 1, 2, 3, 4, 5, 9); and (iii) "all-incorrect false alarm", where all three systems are automatically marked incorrect even though manual review finds them correct, illustrating a scenario-application miss by the rule-based evaluator (row 6).

## A.1.3 Access to the Full Audit Record

The full item-level audit records—question text, gold answer, gold citation, retrieved top-3 chunks, system predictions, automatic sub-scores, fine-grained error tags, manual labels, manual-best assignment, and bias indicators for all 42 items—are preserved in the author's manual-audit materials directory and in the audit CSV referenced by Appendix 2. As stated in §4.6.3, this record contains no personal data and can be made available to academic researchers on reasonable request, under the same usage constraints as Finlex's own terms.

# Appendix 2: Artifact Index and Ablation Configuration

## A.2.1 Artifact Index

This index maps each category of reported numerical claim to the concrete file(s) that produced it. Unless a parent directory is shown, paths are relative to the experiment project root used during this thesis. The same files are retained by the author after thesis approval; selected items are made available on request as described in §4.6.3.

Table A.2 Artifact index and sources for numerical claims

| Claim category in Chapter 5 | Source file(s) |
| --- | --- |
| Main result table (Table 5.1, all 8 systems) | outputs/tables/final_main_table_paper.md; per-system outputs/tables/final_testset_qwen35_9b_*_auto_eval_summary.json |
| Statistical significance tables (Tables 5.2–5.5) | outputs/tables/stat_sig/final_testset_stat_sig.{md,json} |
| Item-type strict pass and partial-or-better rates (Tables 5.6a, 5.6b) | outputs/tables/final_question_type_selected.md; per-system summary JSONs |
| Domain-level pass rates (Table 5.7) | outputs/tables/final_domain_selected.md; per-system summary JSONs |
| Manual audit primary labels and bias indicators (§5.4, Table 5.8) | manual_audit/42item_manual_record.csv; outputs/tables/final_manual_audit_summary.md |
| Automatic-evaluation error counts on the 495-item full set (§5.5) | error_type_counts field inside each outputs/tables/final_testset_qwen35_9b_*_auto_eval_summary.json |
| Retrieval ablation (Table 5.10) | outputs/ablation/exp3/tables/exp3_ablation_summary.md; per-run JSONs in the same directory |
| Rerank ablation (Table 5.11) | same as above; rerank variant runs are listed in the same summary |
| RAG-SFT component ablation (Table 5.12) | same as above; per-variant summary JSONs |
| Training loss for Figure 4.1 and Table 4.1 | outputs/figures/loss_curve_data.json; outputs/figures/figure_loss_curves.png |
| Figures 5.1, 5.2, 5.3 | outputs/figures/figure_5_1_overall_metrics.png, figure_5_2_pass_rate_by_type.png, figure_5_3_manual_audit_best.png, all regenerable from scripts/plot_figures_ch5.py |
| Final benchmark items, gold answers, gold citations | data_processed/testset/final_testset_slots.jsonl; statistics in data_processed/testset/final_testset_stats.json |
| Retrieval chunk index | data_processed/finlex_chunks/finlex_rag_chunks_v2.jsonl (11343 chunks) + data_processed/finlex_chunks/finlex_rag_chunks_v2_stats.json |
| Manifest fixing all ablation paths and run IDs | scripts/experiments/manifest.json |

## A.2.2 Reproducibility Scripts

The end-to-end pipeline of this thesis is implemented as a fixed set of scripts. Each script accepts its inputs as command-line arguments, writes its outputs alongside a configuration record, and uses random seed 42 where applicable. The main scripts are `scripts/train/run_qwen35_9b_bf16_lora.py` for training, `scripts/eval/eval_final_testset.py` for closed-book inference, `scripts/eval/eval_final_testset_rag.py` for RAG inference, `scripts/rag/finlex_hybrid_retriever.py` for retrieval, `scripts/eval/score_final_testset_auto.py` for automatic evaluation, `scripts/eval/stat_sig_final_testset.py` for statistical tests, and `scripts/plot_figures_ch5.py` for plot regeneration.

## A.2.3 Ablation Configuration

The ablation experiments (§5.7) are based on a systematic comparison of retrieval components and RAG-SFT data construction components under the same 495-item benchmark and automatic evaluator.

Retrieval component ablation (5 configurations × 2 backbones): Legacy lexical (3097 chunks), BM25 only, Chargram only, BM25 + Chargram (no rerank), Hybrid full (with rerank). Evaluated on both Base and Finlex 20k backbones.

Rerank signal ablation (5 configurations): Hybrid full, without heading_overlap, without stem_overlap, without route_bonus, similarity only (all bonus signals removed). The main text reports results on the Base backbone; full artifacts also contain Finlex 20k rerank variants.

RAG-SFT data construction ablation (6 configurations): Finlex 20k + RAG (Finlex SFT baseline), RAG-SFT no-oracle, RAG-SFT oracle-only, RAG-SFT refusal-only, RAG-SFT temporal-only, RAG-SFT full. All evaluated under unified RAG.

Item-level automatic-evaluation records and summary JSON files for all ablation variants are preserved under outputs/ablation/exp3/tables/. The manifest records the corresponding prediction-output paths under outputs/ablation/exp3/predictions/, but the released artifact set keeps the scored item records and summaries rather than the intermediate ablation prediction JSONL files.
