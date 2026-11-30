import sqlite3
from pathlib import Path

import numpy as np

from digikala_assistant.retrieval.adapters.yalda_products import YaldaProductIndex
from digikala_assistant.schemas import Product, Review, SearchFilters, SearchHit


class YaldaRetrievalBackend:
    def __init__(
        self,
        product_index: YaldaProductIndex,
        data_dir: str | Path,
        model,
    ):
        self.product_index = product_index
        self.data_dir = Path(data_dir)
        self.model = model

        self.review_db_path = (
            self.data_dir / "comments_metadata.sqlite3"
        )

        self.review_vectors = np.load(
            self.data_dir / "comments" / "vectors.npy",
            mmap_mode="r",
        )

        with np.load(
            self.data_dir / "comments" / "comments.npz",
            allow_pickle=False,
        ) as data:
            self.review_scales = data["scales"]
            self.review_valid = data["valid"]
            self.review_source_rows = data["source_row"]

        if (
            self.review_vectors.ndim != 2
            or self.review_vectors.shape[1] != 768
            or any(
                len(array) != len(self.review_vectors)
                for array in (
                    self.review_scales,
                    self.review_valid,
                    self.review_source_rows,
                )
            )
        ):
            raise ValueError("Invalid review vector dataset.")

    @staticmethod
    def _to_review(row: sqlite3.Row) -> Review:
        fields = (
            ("عنوان نظر", row["title"]),
            ("متن نظر", row["body"]),
            ("نقاط قوت", row["advantages"]),
            ("نقاط ضعف", row["disadvantages"]),
        )

        text = "\n".join(
            f"{label}: {value}"
            for label, value in fields
            if value is not None and str(value).strip()
        )

        buyer_value = row["is_buyer"]
        buyer_text = (
            str(buyer_value).strip().lower()
            if buyer_value is not None
            else ""
        )

        if buyer_text in {"true", "1", "1.0"}:
            is_buyer = True
        elif buyer_text in {"false", "0", "0.0"}:
            is_buyer = False
        else:
            is_buyer = None

        return Review(
            review_id=int(row["review_id"]),
            product_id=int(row["product_id"]),
            body=text,
            recommendation_status=row["recommendation_status"],
            rating=(
                float(row["rating"])
                if row["rating"] is not None
                else None
            ),
            is_buyer=is_buyer,
        )

    def search_products(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        top_k: int = 10,
    ) -> list[SearchHit[Product]]:
        return self.product_index.search_products(
            query,
            filters=filters,
            top_k=top_k,
        )

    def get_product(self, product_id: int) -> Product | None:
        return self.product_index.get_product(product_id)

    def get_product_reviews(
        self,
        product_id: int,
        *,
        limit: int | None = None,
    ) -> list[Review]:
        if limit is not None and limit < 0:
            raise ValueError("Review limit cannot be negative.")

        if limit == 0:
            return []

        sql = (
            "SELECT * FROM reviews "
            "WHERE product_id = ? "
            "ORDER BY source_row"
        )

        params = [int(product_id)]

        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        with sqlite3.connect(self.review_db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, params).fetchall()

        return [self._to_review(row) for row in rows]

    def _embed_review_query(self, query: str) -> np.ndarray:
        previous_length = self.model.max_seq_length

        try:
            self.model.max_seq_length = 512

            embedding = self.model.encode(
                [query],
                prompt_name="query",
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
        finally:
            self.model.max_seq_length = previous_length

        if embedding.ndim != 2 or embedding.shape[1] < 768:
            raise ValueError("Invalid query embedding dimensions.")

        vector = embedding[0, :768].astype(np.float32)
        norm = np.linalg.norm(vector)

        if not np.isfinite(vector).all() or norm == 0:
            raise ValueError("Invalid query embedding.")

        return vector / norm

    def search_reviews(
        self,
        query: str,
        *,
        product_id: int,
        top_k: int = 10,
    ) -> list[SearchHit[Review]]:
        if not query.strip() or top_k <= 0:
            return []

        with sqlite3.connect(self.review_db_path) as conn:
            conn.row_factory = sqlite3.Row

            rows = conn.execute(
                """
                SELECT *
                FROM reviews
                WHERE product_id = ?
                ORDER BY source_row
                """,
                (int(product_id),),
            ).fetchall()

        candidates = [
            row
            for row in rows
            if self.review_valid[int(row["source_row"])]
            and row["review_id"] is not None
        ]

        if not candidates:
            return []

        source_rows = np.asarray(
            [row["source_row"] for row in candidates],
            dtype=np.int64,
        )

        if not np.array_equal(
            self.review_source_rows[source_rows],
            source_rows,
        ):
            raise ValueError("Review source-row alignment mismatch.")

        query_vector = self._embed_review_query(query)

        matrix = self.review_vectors[source_rows].astype(
            np.float32
        )

        matrix *= self.review_scales[source_rows, None]

        norms = np.linalg.norm(matrix, axis=1)
        nonzero = np.isfinite(norms) & (norms > 0)

        matrix = matrix[nonzero]
        norms = norms[nonzero]

        candidates = [
            row
            for row, keep in zip(candidates, nonzero)
            if keep
        ]

        if not candidates:
            return []

        scores = (matrix @ query_vector) / norms

        ranked_indices = np.argsort(
            -scores,
            kind="stable",
        )[:top_k]

        return [
            SearchHit(
                item=self._to_review(candidates[index]),
                score=float(scores[index]),
                source="yalda-review",
            )
            for index in ranked_indices
        ]
