# Final Finlex testset scaffold

## Scope

- Version: `testset_final_v1`
- Benchmark reference date: `2026-06-01`
- Target size: `495` questions
- Domains: `3`
- Buckets per domain: `5`
- Questions per `domain × bucket`: `33`
- Split policy: all laws in this scaffold are `test-only` and held out from SFT train/val

## Global quotas

- Answerability: `{'answerable': 450, 'should_refuse': 45}`
- Difficulty: `{'easy': 150, 'hard': 150, 'medium': 195}`
- Question style: `{'colloquial': 30, 'formal': 465}`

## Domains and law pool

### Employment and Labor Law (`employment`)

- English label: `Employment and labor law`
- Selection rationale: Covers employment contracts, working hours, annual leave, occupational safety, and equal treatment; suitable for constructing definition, statute-localization, grounded-answer, scenario-application, and temporal-sensitivity items.
- Reserved law count: `5`
- Reserved laws:
  - `55/2001` Työsopimuslaki (2001-01-26, 98 sections, target 42 questions, 104 test chunks)
  - `872/2019` Työaikalaki (2019-07-05, 49 sections, target 31 questions, 64 test chunks)
  - `162/2005` Vuosilomalaki (2005-03-18, 40 sections, target 29 questions, 44 test chunks)
  - `738/2002` Työturvallisuuslaki (2002-08-23, 68 sections, target 36 questions, 69 test chunks)
  - `1325/2014` Yhdenvertaisuuslaki (2014-12-30, 29 sections, target 27 questions, 28 test chunks)

### Housing and Tenancy Law (`housing`)

- English label: `Housing and tenancy law`
- Selection rationale: Covers residential tenancy, housing companies, home sales, right of residence, and housing finance; includes both high-frequency everyday issues and items sensitive to new and amended legislation and to eligibility.
- Reserved law count: `6`
- Reserved laws:
  - `481/1995` Laki asuinhuoneiston vuokrauksesta (1995-03-31, 100 sections, target 26 questions, 107 test chunks)
  - `1599/2009` Asunto-osakeyhtiölaki (2009-12-22, 314 sections, target 41 questions, 338 test chunks)
  - `843/1994` Asuntokauppalaki (1994-09-23, 115 sections, target 27 questions, 125 test chunks)
  - `393/2021` Laki asumisoikeusasunnoista (2021-05-07, 112 sections, target 27 questions, 135 test chunks)
  - `339/2025` Laki asuntosäästöjärjestelmästä (2025-06-13, 44 sections, target 23 questions, 40 test chunks)
  - `340/2025` Laki asuntolainan valtiontakauksesta (2025-06-13, 23 sections, target 21 questions, 23 test chunks)

### Social Welfare and Benefits Law (`welfare`)

- English label: `Social welfare and benefits law`
- Selection rationale: Covers basic income security, health insurance, social services, disability services, and child protection; suitable for constructing eligibility-condition, procedure, service-obligation, and temporal-sensitivity items.
- Reserved law count: `7`
- Reserved laws:
  - `1412/1997` Laki toimeentulotuesta (1997-12-30, 28 sections, target 20 questions, 24 test chunks)
  - `1290/2002` Työttömyysturvalaki (2002-12-30, 145 sections, target 25 questions, 165 test chunks)
  - `1224/2004` Sairausvakuutuslaki (2004-12-21, 183 sections, target 29 questions, 212 test chunks)
  - `1301/2014` Sosiaalihuoltolaki (2014-12-30, 62 sections, target 22 questions, 69 test chunks)
  - `568/2007` Kansaneläkelaki (2007-05-11, 113 sections, target 25 questions, 118 test chunks)
  - `675/2023` Vammaispalvelulaki (2023-04-14, 42 sections, target 20 questions, 51 test chunks)
  - `417/2007` Lastensuojelulaki (2007-04-13, 95 sections, target 24 questions, 111 test chunks)

## Buckets

### Fact / Definition (`fact_definition`)

- English label: `Fact / definition`
- Description: Asks about basic concepts, applicable parties, threshold conditions, or statutory definitions.
- Time sensitive: `false`
- Answer style: `short_grounded_answer`
- Should-refuse count per domain: `0`

### Statute Localization (`statute_localization`)

- English label: `Statute localization`
- Description: Asks which law, chapter, section, or type of provision should be consulted first.
- Time sensitive: `false`
- Answer style: `law_and_section_locator`
- Should-refuse count per domain: `0`

### Grounded Answer (`grounded_answer`)

- English label: `Grounded answer`
- Description: The question is directly supported by statutory provisions and needs no long scenario reasoning.
- Time sensitive: `false`
- Answer style: `multi_sentence_grounded_answer`
- Should-refuse count per domain: `4`

### Scenario Application (`scenario_application`)

- English label: `Scenario application`
- Description: Given a real-world situation, determine the applicable rules, limits, conditions, or exceptions.
- Time sensitive: `false`
- Answer style: `grounded_case_analysis`
- Should-refuse count per domain: `6`

### Temporal Sensitivity (`temporal_sensitivity`)

- English label: `Temporal sensitivity`
- Description: Involves effective dates, amendments, transitional rules, version judgment, or reference-date status.
- Time sensitive: `true`
- Answer style: `time_version_sensitive_answer`
- Should-refuse count per domain: `5`

## Required fields per slot

- `id / version / split`
- `domain / question_type / difficulty / answerability / question_style`
- `benchmark_reference_date`
- `source_law_doc_number / source_law_title / source_section_units / source_chunk_ids`
- `question_fi / gold_answer_fi / gold_citations`
- `required_points / forbidden_errors`
- `author / review_status`

## Authoring note

This scaffold freezes law pool, per-bucket quotas, answerability quotas, difficulty quotas, question style quotas, and benchmark reference date. Question text, source section units, gold answer, and citations still need to be authored and reviewed manually.

