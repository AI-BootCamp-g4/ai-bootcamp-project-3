# Digikala Intelligent Shopping Assistant

QBC13 final project, group 4. A Persian shopping assistant and analytics system
built on 1.28 M Digikala product rows and 6.16 M Persian user comments
([pinned dataset revision](https://huggingface.co/datasets/RadeAI/Digikala_comments_products/tree/89c3133b169c8d3793db8834f56f32fee33d9db0)).

| Part of the brief | What it does | Code | Owner |
|---|---|---|---|
| Data and vector database | Yalda embeddings for all products and comments (768-d, INT8) | `notebooks/vectorization/` | Sepehr Ghorashi |
| 1. Product discovery | Persian need → filtered semantic product search → answer | `src/digikala_assistant/discovery/`, `retrieval/` | Mohammad Mahdi Taghi pour |
| 2. Review-based QA | Answers about one product with cited review IDs | `src/digikala_assistant/review_qa/`, `retrieval/` | Mohammad Mahdi Taghi pour |
| 3. Product comparison | Data facts / cited review evidence / labelled model inference | `src/digikala_assistant/comparison_analytics/compare.py` | Mahdi Tarrah |
| 4. Manager analytics | Complaints, praises, low-recommendation products, brands, yearly trend | `src/digikala_assistant/comparison_analytics/manager.py` | Mahdi Tarrah |
| Section 3. Recommendation status | 3-class prediction from comment text, Macro F1 | `src/digikala_assistant/classification/`, `notebooks/q3_*` | Shahab Alijani |
| Section 4. Evaluation | Quality, grounding, retrieval, Macro F1, latency, cost, failures | per part (see below) | each owner |

## Design principles

- **Numbers come from code, not from the LLM.** Prices, rates and percentages
  are computed with pandas on the full data; the LLM explains them.
- **Every claim is checkable.** Answers cite original Digikala comment IDs, and
  citations that were not in the retrieved evidence are rejected.
- **A simple baseline for every part**, so each design choice is justified by a
  measured improvement.
- **One shared semantic space.** All parts that retrieve text use the same
  Persian embedding model (Yalda) and settings.

## Repository layout

```
notebooks/
  vectorization/        Yalda vector datasets (products, comments) and report
  00-03_*.ipynb         discovery and review QA development and integration
  q3_part1-3_*.ipynb    recommendation-status data, TF-IDF, FaBERT, evaluation
src/digikala_assistant/
  retrieval/            BM25, Yalda vector and hybrid retrievers, adapters
  discovery/            product discovery service
  review_qa/            review-based QA service
  comparison_analytics/ product comparison + manager analytics + their evaluation
  comparison/, analytics/   entry points: compare(), ask()
  classification/       recommendation-status classifier (FaBERT)
reports/                evaluation artifacts of parts 1-2, presentation dashboard
evaluation/             LLM runner used for the classification comparison
```

## Setup

```bash
python -m pip install -e ".[comparison]"     # core + comparison/analytics extras
pip install torch transformers numpy           # classifier and Yalda
cp .env.example .env                           # then fill in the values below
```

`.env` (never committed):

| Variable | Meaning |
|---|---|
| `QBC13_API_KEY` | bootcamp LLM gateway key (requests must come from an Iranian IP) |
| `QBC13_API_BASE_URL` | `https://193.93.169.12/v1` |
| `DIGIKALA_DATA_DIR` | folder with `digikala-products.csv` and `digikala-comments.csv` |
| `DIGIKALA_RECO_MODEL_DIR` | folder with the FaBERT weights (see `classification/README.md`) |

Large assets are not in Git: the CSV files, the Yalda vector datasets (links in
`notebooks/vectorization/README.md`), the FaBERT weights (link in
`classification/README.md`) and the Yalda model (downloaded from Hugging Face
on first use).

## Running each part

| Part | How to run | Details |
|---|---|---|
| Vector datasets | notebooks in `notebooks/vectorization/` (`MODE="use"`) | `notebooks/vectorization/README.md` |
| Discovery + review QA | `notebooks/03_integration.ipynb` | `reports/parts_1_2_README.md` |
| Comparison + manager analytics | `python -m digikala_assistant.comparison_analytics.data_prep` once, then `compare()` / `ask()` or `streamlit run src/digikala_assistant/comparison_analytics/app.py` | `src/digikala_assistant/comparison_analytics/README.md` |
| Recommendation status | `from digikala_assistant.classification import predict_recommendation` | `src/digikala_assistant/classification/README.md` |

```python
from digikala_assistant.comparison import compare
from digikala_assistant.analytics import ask
from digikala_assistant.classification import predict_recommendation

compare([1644810, 5536401], "کدوم برای پوست چرب بهتره؟")["answer"]
ask("پرتکرارترین شکایت کاربران در دسته‌ی مراقبت پوست چیست؟")["answer"]
predict_recommendation("جنسش عالیه ولی سایزش کوچیکه")
```

## Results summary

### Recommendation status (Macro F1, product-level split, 394,954 test comments)

| Model | Macro F1 |
|---|---:|
| Majority class | 0.2875 |
| TF-IDF + logistic regression | 0.7102 |
| Star rating only (reference, not text) | 0.7299 |
| FaBERT fine-tuned, 300k comments | 0.7471 |
| **FaBERT fine-tuned, 1.1 M comments (final)** | **0.7565** |
| gpt-4o-mini few-shot (600 comments) | 0.6754 |

### Discovery and review QA (40-scenario benchmark)

| Metric | Value |
|---|---|
| Review QA answered / citation ID validity | 24/24 / 100% |
| Review QA mean latency | 5.68 s |
| Discovery retrieval coverage | 68.75% |
| Focused BM25 review retrieval, Precision@3 / @8 | 1.00 / 0.75 |

### Comparison and manager analytics (baseline = zero-shot on sampled comments)

| Metric | Baseline | System |
|---|---:|---:|
| Manager: key finding correct (50 questions) | 52% | 100% |
| Manager: numbers matching the data | 50% | 100% |
| Comparison: no false winner on near-tied pairs | 0% | 100% |
| Comparison: citation validity | – | 99% |
| Judge faithfulness, manager / comparison (1-5) | 1.7 / 4.0 | 5.0 / 5.0 |
| Cost per answer, manager / comparison (gpt-4o-mini) | – | $0.00035 / $0.00048 |

Full tables, failure analysis and limitations are in each part's README and in
`reports/`.

## Presentation

`reports/presentation_dashboard.html` is a single offline page that walks
through the project in 30 minutes (open it in any browser).

Its last tab, **Live Demo**, runs product comparison and manager analytics
live. Start the local server, then open http://127.0.0.1:8765:

```bash
python -m digikala_assistant.comparison_analytics.demo_server
```

It needs `.env`, the cleaned data and the Yalda model (see the comparison
README). Without the server, the tab replays a recorded run of the example
questions (`reports/demo_recorded.json`, made with `demo_record`), clearly
labelled as recorded.
