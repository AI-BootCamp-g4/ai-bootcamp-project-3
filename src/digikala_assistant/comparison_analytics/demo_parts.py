"""Team parts for the live demo: product discovery, review QA and
recommendation-status prediction, each called through its owner's own code.

Each part switches on only when its data is on this computer:

* discovery / review QA: the full Yalda vector database in data/shared
  (Sepehr's datasets, as in notebooks/03_integration.ipynb); without it, the
  BM25 retriever over the dev sample in data/sample (5,060 products);
* recommendation: the FaBERT weights in DIGIKALA_RECO_MODEL_DIR or
  models/recommendation (see classification/README.md).
"""

from __future__ import annotations

import sqlite3
import time
from functools import lru_cache
from pathlib import Path

from . import llm_client
from .config import ROOT, env

SHARED = ROOT / "data" / "shared"
SAMPLE = ROOT / "data" / "sample"
_FULL_FILES = ("metadata.sqlite3", "products/vectors.npy", "products/products.npz",
               "comments_metadata.sqlite3", "comments/vectors.npy", "comments/comments.npz")


def reco_dir() -> Path | None:
    for path in (env("DIGIKALA_RECO_MODEL_DIR"), ROOT / "models" / "recommendation"):
        if path and (Path(path) / "final_config.json").exists():
            return Path(path)
    return None


def availability() -> dict:
    full = all((SHARED / f).exists() for f in _FULL_FILES)
    sample = (SAMPLE / "products_dev.csv").exists() and (SAMPLE / "reviews_dev.csv").exists()
    source = "Yalda vector DB (full data)" if full else ("dev sample · BM25" if sample else None)
    return {"discovery": source, "qa": source,
            "recommendation": "FaBERT" if reco_dir() else None}


# ------------------------------------------------------------ retrieval backend

@lru_cache(maxsize=1)
def backend():
    """The shared retrieval backend the team's services were built on."""
    if all((SHARED / f).exists() for f in _FULL_FILES):
        import torch
        from sentence_transformers import SentenceTransformer

        from ..retrieval.adapters.yalda_backend import YaldaRetrievalBackend
        from ..retrieval.adapters.yalda_products import YaldaProductIndex

        cuda = torch.cuda.is_available()
        model = SentenceTransformer(  # own instance: the product index sets 128 tokens
            env("YALDA_MODEL_DIR", str(ROOT / "models" / "Yalda-Embedding")
                if (ROOT / "models" / "Yalda-Embedding").exists() else "Yaldat/Yalda-Embedding"),
            device="cuda" if cuda else "cpu",
            model_kwargs={"torch_dtype": torch.float16} if cuda else {})
        index = YaldaProductIndex(data_dir=SHARED, model=model)
        return YaldaRetrievalBackend(product_index=index, data_dir=SHARED, model=model)
    from ..retrieval.bm25 import BM25Retriever

    return BM25Retriever(SAMPLE / "products_dev.csv", SAMPLE / "reviews_dev.csv")


@lru_cache(maxsize=1)
def _parser():
    from ..discovery.query import QueryUnderstanding

    b = backend()
    if hasattr(b, "product_index"):
        with sqlite3.connect(b.product_index.db_path) as conn:
            brands = [r[0] for r in conn.execute(
                "SELECT DISTINCT brand FROM products WHERE brand IS NOT NULL")]
            categories = [r[0] for r in conn.execute(
                "SELECT category1 FROM products WHERE category1 IS NOT NULL UNION "
                "SELECT category2 FROM products WHERE category2 IS NOT NULL UNION "
                "SELECT sub_category FROM products WHERE sub_category IS NOT NULL")]
    else:
        products = b._products.values()
        brands = [p.brand for p in products if p.brand]
        categories = [c for p in products for c in (p.category1, p.category2, p.sub_category) if c]
    return QueryUnderstanding(brands=brands, categories=categories)


def _usage(start: float, tokens) -> dict:
    return {"latency_s": round(time.perf_counter() - start, 2), "tokens": tokens or 0,
            "llm_calls": 1 if tokens else 0, "cached_calls": 0}


# ------------------------------------------------------------------- discovery

def discover(query: str) -> dict:
    from ..discovery.answer import ProductAnswerGenerator
    from ..discovery.service import ProductDiscoveryService

    start = time.perf_counter()
    plan = _parser().parse(query)
    suggestions = ProductDiscoveryService(backend()).search(
        plan.search_query, filters=plan.filters, top_k=5,
        min_recommendation_rate=plan.min_recommendation_rate,
        min_labeled_reviews=plan.min_labeled_reviews)
    result = ProductAnswerGenerator(backend(), llm_client.client()).generate(query, suggestions)
    f = plan.filters
    return {"answer": result.answer,
            "filters": {k: v for k, v in {"category": f.category, "brand": f.brand,
                                          "min_price": f.min_price, "max_price": f.max_price,
                                          "min_satisfaction": plan.min_recommendation_rate}.items()
                        if v is not None},
            "products": [{"id": s.product.product_id, "title": s.product.title,
                          "brand": s.product.brand, "labelled": s.labeled_count,
                          "satisfaction_pct": None if s.recommendation_rate is None
                          else round(100 * s.recommendation_rate)} for s in suggestions],
            "citations": {"cited": len(result.cited_review_ids),
                          "valid": len(set(result.cited_review_ids) & set(result.available_review_ids))},
            "usage": _usage(start, result.total_tokens)}


# ------------------------------------------------------------------- review QA

def qa_search(text: str) -> list[dict]:
    hits = backend().search_products(text, top_k=12)
    out = []
    for h in hits:
        n = len(backend().get_product_reviews(h.item.product_id))
        out.append({"id": h.item.product_id, "title": h.item.title, "n_comments": n})
    return out


def answer_question(product_id: int, question: str) -> dict:
    from ..retrieval.adapters.attribute_reviews import AttributeAwareReviewBackend
    from ..review_qa.service import ReviewQAService

    start = time.perf_counter()
    service = ReviewQAService(AttributeAwareReviewBackend(backend()), llm_client.client())
    result = service.answer(question, product_id=product_id, top_k=8)
    evidence_ids = {h.item.review_id for h in result.evidence}
    product = backend().get_product(product_id)
    return {"answer": result.answer, "title": product.title if product else f"#{product_id}",
            "evidence": [{"comment_id": h.item.review_id, "text": h.item.body[:350],
                          "source": h.source} for h in result.evidence],
            "citations": {"cited": len(result.cited_review_ids),
                          "valid": len(set(result.cited_review_ids) & evidence_ids)},
            "usage": _usage(start, result.total_tokens)}


# -------------------------------------------------------------- recommendation

@lru_cache(maxsize=1)
def _classifier():
    from ..classification import RecommendationClassifier

    return RecommendationClassifier(model_dir=str(reco_dir()))


def predict(comment: str) -> dict:
    start = time.perf_counter()
    result = _classifier().predict([comment])[0]
    return {"label": result["label"], "confidence": result["confidence"],
            "probs": result["probs"], "usage": _usage(start, 0)}
