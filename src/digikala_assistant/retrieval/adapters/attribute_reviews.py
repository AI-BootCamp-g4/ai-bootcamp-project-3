from rank_bm25 import BM25Okapi

from digikala_assistant.discovery.query import normalize_text
from digikala_assistant.retrieval.base import RetrievalBackend
from digikala_assistant.schemas import Product, Review, SearchFilters, SearchHit


class AttributeAwareReviewBackend:
    ATTRIBUTES = {
        "power": {
            "terms": ("قدرت", "قوی", "ضعیف", "لرزش"),
            "query": "قدرت ماساژ",
        },
        "weight": {
            "terms": ("وزن", "سنگین", "سبک", "خوش دست"),
            "query": "وزن سنگین سبک دسته",
        },
        "infrared": {
            "terms": ("مادون قرمز", "حرارت", "گرما", "گرمای"),
            "query": "مادون قرمز حرارت گرما",
        },
        "price": {
            "terms": ("قیمت", "ارزش خرید", "گران", "گرون"),
            "query": "قیمت ارزش خرید",
        },
    }

    def __init__(self, backend: RetrievalBackend):
        self.backend = backend

    def _focused_query(self, question: str) -> str | None:
        normalized = normalize_text(question)

        matches = [
            config["query"]
            for config in self.ATTRIBUTES.values()
            if any(term in normalized for term in config["terms"])
        ]

        if len(matches) != 1:
            return None

        return matches[0]

    def search_products(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        top_k: int = 10,
    ) -> list[SearchHit[Product]]:
        return self.backend.search_products(
            query,
            filters=filters,
            top_k=top_k,
        )

    def get_product(self, product_id: int) -> Product | None:
        return self.backend.get_product(product_id)

    def get_product_reviews(
        self,
        product_id: int,
        *,
        limit: int | None = None,
    ) -> list[Review]:
        return self.backend.get_product_reviews(
            product_id,
            limit=limit,
        )

    def search_reviews(
        self,
        query: str,
        *,
        product_id: int,
        top_k: int = 10,
    ) -> list[SearchHit[Review]]:
        if not query.strip() or top_k <= 0:
            return []

        focused_query = self._focused_query(query)

        if focused_query is None:
            return self.backend.search_reviews(
                query,
                product_id=product_id,
                top_k=top_k,
            )

        reviews = self.backend.get_product_reviews(product_id)

        if not reviews:
            return []

        documents = [
            normalize_text(review.body).split() or ["__empty__"]
            for review in reviews
        ]

        bm25 = BM25Okapi(documents)

        tokens = normalize_text(focused_query).split()
        scores = bm25.get_scores(tokens)

        order = sorted(
            range(len(reviews)),
            key=lambda index: (-float(scores[index]), index),
        )

        hits = [
            SearchHit(
                item=reviews[index],
                score=float(scores[index]),
                source="attribute-bm25",
            )
            for index in order
            if scores[index] > 0
        ][:top_k]

        if len(hits) >= top_k:
            return hits

        semantic_hits = self.backend.search_reviews(
            query,
            product_id=product_id,
            top_k=top_k,
        )

        seen = {hit.item.review_id for hit in hits}

        for hit in semantic_hits:
            if hit.item.review_id in seen:
                continue

            hits.append(hit)
            seen.add(hit.item.review_id)

            if len(hits) == top_k:
                break

        return hits
