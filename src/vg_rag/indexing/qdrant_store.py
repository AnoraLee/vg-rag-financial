"""Qdrant Local Embedded store supporting Hybrid Dense + Sparse RRF search and filtering."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from vg_rag.schemas import ChunkMetadata, DocumentChunk, RetrievalFilter, RetrievedChunk

from .embedder import HybridVector

_ID_NAMESPACE = uuid.UUID("6f9f4b2a-9a3e-4f0b-b72c-84a6e3e91a10")


def chunk_id_to_uuid(chunk_id: str) -> str:
    """Derive a deterministic UUID5 string from a chunk_id for idempotent upserts."""
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def build_qdrant_filter(retrieval_filter: RetrievalFilter | None) -> models.Filter | None:
    """Convert a RetrievalFilter into a Qdrant payload Filter."""
    if retrieval_filter is None or retrieval_filter.is_empty():
        return None

    conditions: list[models.Condition] = []
    for field_name in ("dataset", "company", "year", "period", "scope", "section", "note_ref"):
        value = getattr(retrieval_filter, field_name)
        if value is not None:
            conditions.append(
                models.FieldCondition(key=field_name, match=models.MatchValue(value=value))
            )
    return models.Filter(must=conditions) if conditions else None


class QdrantHybridStore:
    """Local embedded Qdrant vector store with named dense + sparse vectors."""

    def __init__(self, path: str | Path = "storage/qdrant") -> None:
        self.path = str(path)
        if self.path == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            Path(self.path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=self.path)

    def __enter__(self) -> QdrantHybridStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self.client.close()

    def ensure_collection(
        self,
        collection_name: str,
        dense_dim: int = 1024,
        recreate: bool = False,
    ) -> None:
        exists = self.client.collection_exists(collection_name)
        if exists and recreate:
            self.client.delete_collection(collection_name)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(),
                },
            )

    def upsert_chunks(
        self,
        collection_name: str,
        chunks: list[DocumentChunk],
        vectors: list[HybridVector],
        batch_size: int = 64,
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError(f"Length mismatch: {len(chunks)} chunks vs {len(vectors)} vectors")
        if not chunks:
            return 0

        points: list[models.PointStruct] = []
        for chunk, vec in zip(chunks, vectors, strict=True):
            payload = chunk.metadata.model_dump()
            payload["chunk_id"] = chunk.chunk_id
            payload["text"] = chunk.text
            points.append(
                models.PointStruct(
                    id=chunk_id_to_uuid(chunk.chunk_id),
                    vector={
                        "dense": vec.dense,
                        "sparse": models.SparseVector(
                            indices=vec.sparse_indices,
                            values=vec.sparse_values,
                        ),
                    },
                    payload=payload,
                )
            )

        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=collection_name,
                points=points[start : start + batch_size],
            )
        return len(points)

    def search(
        self,
        collection_name: str,
        query_vector: HybridVector,
        top_k: int = 5,
        prefetch_limit: int = 20,
        retrieval_filter: RetrievalFilter | None = None,
        use_dense: bool = True,
        use_sparse: bool = True,
    ) -> list[RetrievedChunk]:
        q_filter = build_qdrant_filter(retrieval_filter)
        has_sparse = use_sparse and bool(query_vector.sparse_indices)
        has_dense = use_dense and bool(query_vector.dense)

        if has_dense and has_sparse:
            prefetch = [
                models.Prefetch(
                    query=query_vector.dense,
                    using="dense",
                    filter=q_filter,
                    limit=max(prefetch_limit, top_k),
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=query_vector.sparse_indices,
                        values=query_vector.sparse_values,
                    ),
                    using="sparse",
                    filter=q_filter,
                    limit=max(prefetch_limit, top_k),
                ),
            ]
            response = self.client.query_points(
                collection_name=collection_name,
                prefetch=prefetch,
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )
            source = "hybrid"
        elif has_dense:
            response = self.client.query_points(
                collection_name=collection_name,
                query=query_vector.dense,
                using="dense",
                query_filter=q_filter,
                limit=top_k,
                with_payload=True,
            )
            source = "dense"
        elif has_sparse:
            response = self.client.query_points(
                collection_name=collection_name,
                query=models.SparseVector(
                    indices=query_vector.sparse_indices,
                    values=query_vector.sparse_values,
                ),
                using="sparse",
                query_filter=q_filter,
                limit=top_k,
                with_payload=True,
            )
            source = "sparse"
        else:
            return []

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = dict(point.payload or {})
            chunk_id = str(payload.pop("chunk_id", point.id))
            text = str(payload.pop("text", ""))
            meta = ChunkMetadata(**payload)
            results.append(
                RetrievedChunk(
                    chunk=DocumentChunk(chunk_id=chunk_id, text=text, metadata=meta),
                    score=float(point.score or 0.0),
                    retrieval_source=source,
                )
            )
        return results

    def count(self, collection_name: str) -> int:
        if not self.client.collection_exists(collection_name):
            return 0
        return int(self.client.count(collection_name=collection_name, exact=True).count)
