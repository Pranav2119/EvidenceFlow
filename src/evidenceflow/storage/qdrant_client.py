"""
qdrant_client.py: Search client interface for Qdrant with single-stage version payload filtering.
"""

import argparse
import logging
from typing import List, Dict, Any, Optional
from qdrant_client.http import models
from evidenceflow.config import get_settings
from evidenceflow.storage import get_qdrant_client
from evidenceflow.storage.embeddings import get_embedding, get_sparse_embedding

logger = logging.getLogger(__name__)


class EvidenceQdrantClient:
    """
    Production search interface wrapping Qdrant with single-stage version and payload filtering,
    supporting both legacy dense search and native Qdrant hybrid (dense + sparse) fusion.
    """

    def __init__(self):
        self.settings = get_settings()
        # D2-5: use shared factory — connection params in one place
        self.client = get_qdrant_client()
        self.collection_name = self.settings.QDRANT_COLLECTION
        self._has_named_dense: Optional[bool] = None

    def _uses_named_dense(self) -> bool:
        if self._has_named_dense is not None:
            return self._has_named_dense
        try:
            info = self.client.get_collection(self.collection_name)
            vectors = info.config.params.vectors
            self._has_named_dense = isinstance(vectors, dict) and "dense" in vectors
        except Exception:
            self._has_named_dense = True
        return self._has_named_dense

    @staticmethod
    def _build_version_filter(version: Optional[str]) -> Optional[models.Filter]:
        if not version:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="version",
                    match=models.MatchValue(value=str(version)),
                )
            ]
        )

    @staticmethod
    def _points_to_results(points: List[Any]) -> List[Dict[str, Any]]:
        results = []
        for point in points:
            cid = point.payload.get("chunk_id", str(point.id))
            doc_name = point.payload.get("doc_name", "")
            doc_type = point.payload.get("doc_type") or (
                "release_notes"
                if str(doc_name).startswith("release-") or "-release-" in str(cid)
                else "configuration"
            )
            results.append({
                "chunk_id": cid,
                "version": point.payload.get("version", ""),
                "doc_name": doc_name,
                "doc_type": doc_type,
                "section": point.payload.get("section", ""),
                "title": point.payload.get("title", ""),
                "content": point.payload.get("content", ""),
                "score": float(point.score),
                "sha256": point.payload.get("sha256", ""),
            })
        return results

    def search(
        self,
        query: str,
        version: Optional[str] = None,
        limit: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes a dense vector similarity search over documentation chunks.
        Applies single-stage payload filtering for documentation version during HNSW traversal.
        """
        query_vector = get_embedding(query)
        query_filter = self._build_version_filter(version)
        using = "dense" if self._uses_named_dense() else None

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using=using,
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
        )
        return self._points_to_results(response.points)

    def hybrid_search(
        self,
        query: str,
        version: Optional[str] = None,
        limit: int = 20,
        prefetch_limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes native Qdrant hybrid retrieval fusing named dense ('dense') and
        sparse BM25 ('sparse') prefetch queries inside Qdrant via Fusion.RRF.
        """
        dense_vec = get_embedding(query)
        sp_indices, sp_values = get_sparse_embedding(query)
        query_filter = self._build_version_filter(version)
        branch_limit = max(limit, int(prefetch_limit or getattr(self.settings, "HYBRID_PREFETCH_LIMIT", 20)))

        if not sp_indices:
            return self.search(query=query, version=version, limit=limit)

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using="dense",
                    filter=query_filter,
                    limit=branch_limit,
                ),
                models.Prefetch(
                    query=models.SparseVector(indices=sp_indices, values=sp_values),
                    using="sparse",
                    filter=query_filter,
                    limit=branch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return self._points_to_results(response.points)

    def get_passage(self, passage_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves a single passage point by its unique chunk_id payload.
        Returns dict containing chunk_id, sha256, content, doc_name, section, title or None.
        """
        try:
            scroll_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="chunk_id",
                        match=models.MatchValue(value=str(passage_id)),
                    )
                ]
            )
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=1,
                with_payload=True,
            )
            if records:
                p = records[0].payload
                return {
                    "status": "success",
                    "chunk_id": p.get("chunk_id", str(records[0].id)),
                    "version": p.get("version", ""),
                    "doc_name": p.get("doc_name", ""),
                    "section": p.get("section", ""),
                    "title": p.get("title", ""),
                    "content": p.get("content", ""),
                    "sha256": p.get("sha256", ""),
                }
            return None
        except Exception as e:
            logger.warning("Error fetching passage '%s' from Qdrant: %s", passage_id, e)
            return None


# D3-3: Module-level singleton — one connection pool shared across all retriever_node calls.
# Never reassigned after first use; safe for single-process benchmark and API workloads.
_qdrant_client_instance: Optional[EvidenceQdrantClient] = None


def get_evidence_qdrant_client() -> EvidenceQdrantClient:
    """Returns the shared EvidenceQdrantClient singleton."""
    global _qdrant_client_instance
    if _qdrant_client_instance is None:
        _qdrant_client_instance = EvidenceQdrantClient()
    return _qdrant_client_instance


def main():
    parser = argparse.ArgumentParser(description="Query Qdrant vector store with version filtering.")
    parser.add_argument("--query", type=str, required=True, help="Search query string")
    parser.add_argument("--version", type=str, default=None, help="Optional version filter (e.g. 14, 15, 16)")
    parser.add_argument("--limit", type=int, default=3, help="Max results to return (default: 3)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    client = get_evidence_qdrant_client()

    print(f"\nSearching for: '{args.query}' (version filter: {args.version or 'None'})...\n")
    results = client.search(query=args.query, version=args.version, limit=args.limit)

    for i, r in enumerate(results, 1):
        print(f"[{i}] Score: {r['score']:.4f} | v{r['version']} | {r['chunk_id']}")
        print(f"    Section: {r['section']}")
        print(f"    Title:   {r['title']}")
        print(f"    Content: {r['content'][:140]}...")
        print("-" * 70)


if __name__ == "__main__":
    main()
