# Product Discovery and Review-Based QA

## Scope

This contribution implements parts 1 and 2 of the
QBC13 Digikala Intelligent Shopping Assistant.

## Components

- Product Discovery: Persian query understanding,
  semantic product retrieval, metadata filtering,
  review-based recommendation statistics, and LLM answers.
- Review QA: product-scoped review retrieval,
  attribute-aware BM25, price-relevance filtering,
  and citation-validated LLM answers.

## Data Requirements

The system uses the full-scale Yalda vector indexes
and SQLite metadata databases under `data/shared/`.

These data assets are local and excluded from Git.
They must be prepared separately before execution.

## Setup

Install the project in the Python environment:

    python -m pip install -e .

Additional model, notebook, and API dependencies
must be installed in the execution environment.

Set `QBC13_API_KEY` in the local environment.
Never commit API credentials.

## Execution

Run `notebooks/03_integration.ipynb` after preparing
the shared data assets and installing dependencies.

The notebook contains retrieval experiments,
regression checks, real LLM examples, and benchmarks.

## Evaluation Artifacts

- `parts_1_2_evaluation.md`
- `parts_1_2_qa_batch.jsonl`
- `parts_1_2_discovery_batch.jsonl`
- `parts_1_2_grounding_audit.json`
- `parts_1_2_benchmark_cases.json`

## Limitations

The full-scale catalog has imperfect product-type
coverage. Citation validation does not guarantee
semantic grounding. Reported benchmark results are
limited to the evaluated scenarios.
