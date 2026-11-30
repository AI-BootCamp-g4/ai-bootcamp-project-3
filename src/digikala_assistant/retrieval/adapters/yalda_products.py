import heapq
import sqlite3
from pathlib import Path

import numpy as np

from digikala_assistant.schemas import Product, SearchFilters, SearchHit


class YaldaProductIndex:
    def __init__(self, data_dir, model, batch_size=8192):
        self.data_dir = Path(data_dir)
        self.db_path = self.data_dir / "metadata.sqlite3"
        self.model = model
        self.batch_size = batch_size

        self.vectors = np.load(
            self.data_dir / "products" / "vectors.npy",
            mmap_mode="r",
        )

        with np.load(self.data_dir / "products" / "products.npz") as data:
            self.scales = data["scales"]
            self.source_rows = data["source_row"]
            self.valid = data["valid"]

        if (
            self.vectors.ndim != 2
            or self.vectors.shape[1] != 768
            or not all(
                len(array) == len(self.vectors)
                for array in (self.scales, self.source_rows, self.valid)
            )
        ):
            raise ValueError("Invalid product vector dataset.")

        if np.any(self.source_rows < 0):
            raise ValueError("Invalid source rows.")

        self.model.max_seq_length = 128

    @staticmethod
    def _to_product(row):
        return Product(
            product_id=int(row["product_id"]),
            title=row["title"] or "",
            price=row["price"],
            brand=row["brand"],
            category1=row["category1"],
            category2=row["category2"],
            sub_category=row["sub_category"],
            rating=row["rating"],
            rating_count=int(row["rating_count"] or 0),
        )

    def _embed_query(self, query):
        embedding = self.model.encode(
            [query],
            prompt_name="query",
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )

        if embedding.shape[1] < 768:
            raise ValueError("Unexpected query embedding dimension.")

        vector = embedding[0, :768].astype(np.float32)
        norm = np.linalg.norm(vector)

        if not np.isfinite(vector).all() or norm == 0:
            raise ValueError("Invalid query embedding.")

        return vector / norm

    def _allowed_rows(self, filters):
        if filters is None or filters == SearchFilters():
            return None

        clauses = []
        params = []

        if filters.min_price is not None:
            clauses.append("price >= ?")
            params.append(filters.min_price)

        if filters.max_price is not None:
            clauses.append("price <= ?")
            params.append(filters.max_price)

        if filters.brand:
            clauses.append("brand LIKE ?")
            params.append(f"%{filters.brand}%")

        if filters.category:
            clauses.append(
                "(category1 LIKE ? OR category2 LIKE ? "
                "OR sub_category LIKE ?)"
            )
            params.extend([f"%{filters.category}%"] * 3)

        mask = np.zeros(
            int(self.source_rows.max()) + 1,
            dtype=bool,
        )

        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT source_row FROM products WHERE "
                + " AND ".join(clauses),
                params,
            )

            for (source_row,) in rows:
                mask[int(source_row)] = True

        return mask

    def get_product(self, product_id):
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row

            row = conn.execute(
                "SELECT * FROM products WHERE product_id = ? LIMIT 1",
                (int(product_id),),
            ).fetchone()

        return self._to_product(row) if row else None

    def search_products(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        top_k: int = 10,
    ) -> list[SearchHit[Product]]:
        if not query.strip() or top_k <= 0:
            return []

        query_vector = self._embed_query(query)
        allowed = self._allowed_rows(filters)

        best = []

        for start in range(0, len(self.vectors), self.batch_size):
            end = min(start + self.batch_size, len(self.vectors))

            mask = self.valid[start:end].copy()

            if allowed is not None:
                mask &= allowed[self.source_rows[start:end]]

            local_positions = np.flatnonzero(mask)

            if len(local_positions) == 0:
                continue

            matrix = self.vectors[start:end][local_positions].astype(
                np.float32
            )

            matrix *= self.scales[start:end][local_positions, None]

            norms = np.linalg.norm(matrix, axis=1)
            nonzero = norms > 0

            matrix = matrix[nonzero]
            positions = local_positions[nonzero] + start
            norms = norms[nonzero]

            if len(matrix) == 0:
                continue

            scores = (matrix @ query_vector) / norms

            count = min(top_k, len(scores))
            candidate_indices = np.argpartition(
                scores,
                -count,
            )[-count:]

            for index in candidate_indices:
                source_row = int(self.source_rows[positions[index]])
                score = float(scores[index])
                entry = (score, -source_row, source_row)

                if len(best) < top_k:
                    heapq.heappush(best, entry)
                elif entry > best[0]:
                    heapq.heapreplace(best, entry)

        ranked = sorted(best, key=lambda item: (-item[0], item[2]))

        hits = []

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row

            for score, _, source_row in ranked:
                row = conn.execute(
                    "SELECT * FROM products WHERE source_row = ?",
                    (source_row,),
                ).fetchone()

                if row is None:
                    raise ValueError(
                        f"Metadata not found for source_row={source_row}"
                    )

                hits.append(
                    SearchHit(
                        item=self._to_product(row),
                        score=score,
                        source="yalda-vector",
                    )
                )

        return hits
