"""Phase 1: SigLIP 2 semantic embedding storage + back-end search.

Storage: one 768-d float16 vector per file in ``semantic_embeddings``
with a model tag, plus the anchor scores JSON. Two-signal verdicts live
in ``utility_verdicts`` (utility_type/status/method/scores only — never
OCR text, never passport numbers/MRZ).

Search: there is no search surface in the Gallery UI today, and the
Gallery front end must remain exactly the same, so Phase 1 ships the
back-end query functions only:
  - ``search_by_anchor`` — rank a run's files by a Utility anchor score
  - ``search_by_embedding`` — rank by cosine to a query embedding
    (free-text queries need the SigLIP text tower, which does not ship;
    a future on-demand text model can supply query embeddings here)
  - ``similar_to_file`` — nearest semantic neighbours of one file
All queries filter by model tag so vectors from different models or
providers never mix. Ranking is blocked NumPy cosine over stored
vectors (same pattern as dedupe pair search); at 500K files this is a
few hundred ms, and an ANN index is a later optimisation, not Phase 1.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from mitodam.core.two_signal import UtilityVerdict
from mitodam.db.connection import DatabaseManager
from mitodam.workers.siglip_embedder import (
    AnchorScores,
    embedding_to_fp16_blob,
    fp16_blob_to_embedding,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SemanticIndex:
    """SQLite-backed SigLIP 2 embedding + verdict store."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    # -- writes ---------------------------------------------------------

    def store_embeddings(
        self,
        run_id: int,
        model_tag: str,
        items: list[tuple[int, np.ndarray, AnchorScores]],
    ) -> int:
        """Upsert (file_id, embedding, anchor scores) rows. Returns count."""
        if not items:
            return 0
        now = _utc_now()
        rows = [
            (
                int(file_id),
                int(run_id),
                model_tag,
                embedding_to_fp16_blob(vec),
                int(np.asarray(vec).reshape(-1).shape[0]),
                scores.to_json(),
                now,
            )
            for file_id, vec, scores in items
        ]
        with self._db.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO semantic_embeddings
                    (file_id, run_id, model_tag, embedding, dim, utility_scores, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_id) DO UPDATE SET
                    run_id = excluded.run_id,
                    model_tag = excluded.model_tag,
                    embedding = excluded.embedding,
                    dim = excluded.dim,
                    utility_scores = excluded.utility_scores,
                    updated_utc = excluded.updated_utc
                """,
                rows,
            )
        return len(rows)

    def store_verdicts(self, run_id: int, file_id: int, verdicts: list[UtilityVerdict]) -> int:
        """Upsert two-signal verdicts for one file (no OCR text, ever)."""
        if not verdicts:
            return 0
        now = _utc_now()
        rows = [
            (
                int(file_id),
                int(run_id),
                v.utility_type,
                v.status.value,
                float(v.confidence),
                float(v.signal1_score),
                v.verification_method,
                now,
            )
            for v in verdicts
        ]
        with self._db.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO utility_verdicts
                    (file_id, run_id, utility_type, status, confidence,
                     signal1_score, verification_method, updated_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_id, utility_type) DO UPDATE SET
                    run_id = excluded.run_id,
                    status = excluded.status,
                    confidence = excluded.confidence,
                    signal1_score = excluded.signal1_score,
                    verification_method = excluded.verification_method,
                    updated_utc = excluded.updated_utc
                """,
                rows,
            )
        return len(rows)

    # -- reads ------------------------------------------------------------

    def get_embedding(self, file_id: int) -> tuple[str, np.ndarray] | None:
        """(model_tag, 768-d float32 vector) for one file, or None."""
        with self._db.read_cursor() as cur:
            row = cur.execute(
                "SELECT model_tag, embedding FROM semantic_embeddings WHERE file_id = ?",
                (int(file_id),),
            ).fetchone()
        if row is None:
            return None
        return str(row["model_tag"]), fp16_blob_to_embedding(row["embedding"])

    def get_verdicts(self, file_id: int) -> list[dict[str, object]]:
        with self._db.read_cursor() as cur:
            rows = cur.execute(
                """
                SELECT utility_type, status, confidence, signal1_score,
                       verification_method, user_verified
                FROM utility_verdicts WHERE file_id = ?
                ORDER BY utility_type
                """,
                (int(file_id),),
            ).fetchall()
        return [dict(r) for r in rows]

    def _iter_vector_blocks(
        self,
        run_id: int,
        model_tag: str | None,
        *,
        include_vectors: bool = True,
        block_size: int = 4096,
    ):
        """Yield (file_ids, normalized float32 matrix, scores_json) blocks.

        Phase B memory ceiling: the previous implementation fetchall()-ed
        every embedding blob plus a float32 copy of the whole run
        (768-d: ~1.5 KB blob + ~3 KB matrix per file -> >2 GB at 500K).
        Keyset paging bounds this to one block (~12 MB) regardless of
        library size; ranking results are unchanged.
        """
        cols = "file_id, embedding, utility_scores" if include_vectors else "file_id, utility_scores"
        last_file_id = 0
        while True:
            sql = (
                f"SELECT {cols} FROM semantic_embeddings "
                "WHERE run_id = ? AND file_id > ?"
            )
            params: list[object] = [int(run_id), int(last_file_id)]
            if model_tag:
                sql += " AND model_tag = ?"
                params.append(model_tag)
            sql += " ORDER BY file_id LIMIT ?"
            params.append(int(block_size))
            with self._db.read_cursor() as cur:
                rows = cur.execute(sql, tuple(params)).fetchall()
            if not rows:
                return
            last_file_id = int(rows[-1]["file_id"])
            file_ids = [int(r["file_id"]) for r in rows]
            scores = [r["utility_scores"] for r in rows]
            if include_vectors:
                mat = np.stack(
                    [fp16_blob_to_embedding(r["embedding"]) for r in rows]
                ).astype(np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                mat = mat / np.maximum(norms, 1e-8)
            else:
                mat = np.zeros((0, 0), dtype=np.float32)
            yield file_ids, mat, scores

    def search_by_embedding(
        self,
        run_id: int,
        query_embedding: np.ndarray,
        *,
        model_tag: str | None = None,
        limit: int = 50,
        min_cosine: float | None = None,
    ) -> list[tuple[int, float]]:
        """Rank a run's files by cosine to a query embedding.

        The query embedding must come from the same SigLIP 2 space
        (anchor vector, another file's vector, or a future text-tower
        encoding). Returns [(file_id, cosine)] best first.
        """
        query = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        qnorm = float(np.linalg.norm(query))
        if qnorm <= 1e-8:
            return []
        query = query / qnorm
        keep = max(0, int(limit))
        if keep == 0:
            return []
        ranked: list[tuple[int, float]] = []
        for file_ids, mat, _scores in self._iter_vector_blocks(run_id, model_tag):
            if mat.shape[0] == 0 or mat.shape[1] != query.shape[0]:
                return []
            sims = mat @ query
            if min_cosine is not None:
                hit_idx = np.nonzero(sims >= float(min_cosine))[0]
            else:
                # Only this block's top-`keep` can reach the global top.
                n_top = min(keep, int(sims.shape[0]))
                hit_idx = np.argpartition(-sims, n_top - 1)[:n_top]
            ranked.extend(
                (file_ids[int(i)], float(sims[int(i)])) for i in hit_idx
            )
            if len(ranked) > max(keep * 4, 8192):
                ranked.sort(key=lambda item: -item[1])
                del ranked[keep:]
        ranked.sort(key=lambda item: -item[1])
        return ranked[:keep]

    def search_by_anchor(
        self,
        run_id: int,
        anchor_label: str,
        *,
        model_tag: str | None = None,
        limit: int = 50,
        min_probability: float | None = None,
    ) -> list[tuple[int, float]]:
        """Rank a run's files by stored anchor probability (Signal 1)."""
        ranked: list[tuple[int, float]] = []
        for file_ids, _mat, scores_json in self._iter_vector_blocks(
            run_id, model_tag, include_vectors=False
        ):
            for file_id, raw in zip(file_ids, scores_json):
                if not raw:
                    continue
                try:
                    prob = float(json.loads(str(raw))["prob"][anchor_label])
                except (ValueError, TypeError, KeyError):
                    continue
                if min_probability is not None and prob < min_probability:
                    continue
                ranked.append((file_id, prob))
            keep = max(0, int(limit))
            if len(ranked) > max(keep * 4, 8192):
                ranked.sort(key=lambda item: -item[1])
                del ranked[keep:]
        ranked.sort(key=lambda item: -item[1])
        return ranked[: max(0, int(limit))]

    def similar_to_file(
        self,
        file_id: int,
        *,
        limit: int = 50,
        min_cosine: float | None = None,
    ) -> list[tuple[int, float]]:
        """Semantic nearest neighbours of one file within its run.

        Semantic similarity is NOT duplicate identity — this is for
        search/browse, never for dedupe decisions (DINOv3 owns those).
        """
        found = self.get_embedding(file_id)
        if found is None:
            return []
        model_tag, vec = found
        with self._db.read_cursor() as cur:
            row = cur.execute(
                "SELECT run_id FROM semantic_embeddings WHERE file_id = ?",
                (int(file_id),),
            ).fetchone()
        if row is None:
            return []
        results = self.search_by_embedding(
            int(row["run_id"]),
            vec,
            model_tag=model_tag,
            limit=int(limit) + 1,
            min_cosine=min_cosine,
        )
        return [(fid, cos) for fid, cos in results if fid != int(file_id)][: int(limit)]
