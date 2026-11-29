# Product Discovery and Review QA — Evaluation

## Scope

This report covers project parts 1 and 2 only.
The backend uses full-scale Yalda product and review indexes.
Product search is semantic; attribute-specific review retrieval
uses focused BM25 with a semantic fallback.

## Retrieval Baseline Comparison

Macro averages over three questions: weight, infrared, price.
All questions refer to one product (ID 21342).

| Method | Precision@3 | Precision@8 |
|---|---:|---:|
| Focused BM25 | 1.0000 | 0.7500 |
| BM25 | 0.7778 | 0.5833 |
| Yalda | 0.4444 | 0.5417 |

The evaluation uses manually assigned relevance labels.
These small-sample results do not establish global performance.

## Attribute-Aware Review Retrieval

| Attribute | Precision@3 | Precision@8 |
|---|---:|---:|
| power | 0.6667 | 0.7500 |
| weight | 1.0000 | 0.8750 |
| infrared | 1.0000 | 0.7500 |
| price | 1.0000 | 0.6250 |

## Price-Relevance Improvement

- Focused BM25 price Precision@8: 0.6250
- Filtered price Precision@3: 1.0000
- Filtered price Precision@8: 0.8750
- Labels for the filtered evidence were manually assigned.
- Review 8723159 was treated as insufficiently specific.

## Real LLM Answer Evaluation

| Attribute | Retrieved | Cited | Tokens | Latency (s) |
|---|---:|---:|---:|---:|
| weight | 8 | 3 | 1647 | 5.20 |
| infrared | 8 | 4 | 1686 | 5.73 |
| price | 8 | 3 | 1840 | 5.96 |

- Discovery example tokens: 804
- QA example tokens: 5173
- Representative total tokens: 5977
- All evaluated final answers passed citation ID validation.
- Citation validity does not guarantee semantic faithfulness.
- API billing cost was not independently measured.
- The token total covers representative final answers,
  not all development experiments.

## Failure Analysis

1. Power QA initially confused infrared criticism with
   criticism of massage power. Attribute-aware retrieval
   and grounding instructions corrected the tested case.
2. Price QA initially cited generic quality reviews as
   evidence of value for money. Price-aware filtering
   removed these irrelevant reviews in the tested case.
3. Historical price references require careful wording;
   no verified current market price is supplied to QA.

## Limitations

- Retrieval evaluation covers a small manually labeled
  sample, not an exhaustive benchmark.
- End-to-end Product Discovery ranking has not received
  a separate large-scale relevance benchmark.
- Semantic grounding was inspected manually in examples;
  no corpus-wide factuality score is claimed.
- Macro F1 belongs to the separate classification task
  and is not a metric for these two components.


## Assistant-Assisted Grounding Audit

- Evaluated cases: 12 of 24.
- Sampling: all six value cases plus six other cases.
- Scoring: 0 = unsupported/poor, 1 = partial, 2 = strong.
- Reviewer: AI-assisted qualitative evidence inspection.
- Independent human validation has not been performed.

- Mean Answer Quality: 1.83/2
- Mean Grounding: 1.50/2
- Fully grounded cases: 6/12
- Partially grounded cases: 6/12

| Case | Quality | Grounding |
|---|---:|---:|
| 5666762_value | 2 | 1 |
| 5666762_weaknesses | 2 | 2 |
| 1141722_value | 2 | 1 |
| 1141722_weaknesses | 1 | 1 |
| 4899519_quality | 2 | 2 |
| 4899519_value | 2 | 2 |
| 529736_strengths | 2 | 1 |
| 529736_value | 2 | 1 |
| 177621_strengths | 2 | 2 |
| 177621_value | 2 | 2 |
| 81128_quality | 2 | 2 |
| 81128_value | 1 | 1 |

### Observed Failure Patterns

- Unsupported generalizations from small review samples.
- Confusion between delivery complaints and product defects.
- Overinterpretation of ambiguous price-related evidence.

### Limitations

- The sample is deliberately weighted toward value questions.
- Citation validity does not guarantee semantic grounding.
- Results are diagnostic and not corpus-wide estimates.


## Final 40-Scenario Benchmark

### Review-Based QA

- Scenarios: 24
- Answered: 24/24
- Citation ID validity: 100% among answered cases
- Average latency: 5.68 seconds
- Recorded tokens: 36,458
- AI-assisted Answer Quality: 1.83/2 on 12 audited cases
- AI-assisted Grounding: 1.50/2 on 12 audited cases

### Product Discovery

- Scenarios: 16
- Retrieval coverage: 68.75%
- Answers with citations: 10/16
- Queries with no results: 5
- Responses without citations: 1
- Execution errors: 0
- Mean end-to-end latency: 4.94 seconds
- Recorded tokens: 11,097

### Combined API Evaluation

- Total scenarios: 40
- Recorded tokens: 47,555
- New API requests reported by benchmark runs: 35
- API cost: not independently verified

### Limitations

- Citation ID validity does not establish factual correctness.
- Grounding was assessed on a targeted 12-case AI-assisted sample.
- Discovery suffers from limited product-type coverage and false negatives.
- Some catalog categories may be incomplete or inconsistent.
- Retrieval Precision@K results come from a small labeled sample.
- These benchmarks do not establish corpus-wide performance.
