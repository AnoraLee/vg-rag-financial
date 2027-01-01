"""Unit tests for QdrantHybridStore (:memory:) and HybridRetriever filter relaxation."""

from __future__ import annotations

from vg_rag.indexing import HybridVector, QdrantHybridStore
from vg_rag.retrieval import HybridRetriever
from vg_rag.schemas import ChunkMetadata, DocumentChunk, RetrievalFilter


class _FakeEmbedder:
    """Deterministic 4-dim dense + token-hash sparse embedder for offline tests."""

    def _encode_one(self, text: str) -> HybridVector:
        low = text.lower()
        dense = [
            1.0 if "revenue" in low else 0.1,
            1.0 if "debt" in low or "note 14" in low else 0.1,
            1.0 if "2023" in low else 0.1,
            1.0 if "viet" in low or "doanh thu" in low else 0.1,
        ]
        tokens = set(low.split())
        indices = sorted({abs(hash(tok)) % 1000 for tok in tokens})
        values = [1.0 for _ in indices]
        return HybridVector(dense=dense, sparse_indices=indices, sparse_values=values)

    def encode_queries(self, queries: list[str]) -> list[HybridVector]:
        return [self._encode_one(q) for q in queries]

    def encode_corpus(self, texts: list[str]) -> list[HybridVector]:
        return [self._encode_one(t) for t in texts]


def test_qdrant_hybrid_rrf_and_filtering() -> None:
    from unittest.mock import patch

    embedder = _FakeEmbedder()
    chunks = [
        DocumentChunk(
            chunk_id="c_rev_2023",
            text="Acme consolidated revenue in 2023 was 1250 million USD",
            metadata=ChunkMetadata(company="Acme", year=2023, scope="consolidated", section="income_statement"),
        ),
        DocumentChunk(
            chunk_id="c_debt_note14",
            text="Note 14 debt maturity schedule in 2023 totaled 500 million USD",
            metadata=ChunkMetadata(company="Acme", year=2023, scope="consolidated", section="notes", note_ref="note_14"),
        ),
        DocumentChunk(
            chunk_id="c_rev_2022",
            text="Acme separate revenue in 2022 was 1000 million USD",
            metadata=ChunkMetadata(company="Acme", year=2022, scope="separate", section="income_statement"),
        ),
    ]

    with QdrantHybridStore(path=":memory:") as store:
        store.ensure_collection("test_col", dense_dim=4, recreate=True)
        vecs = embedder.encode_corpus([c.text for c in chunks])
        count = store.upsert_chunks("test_col", chunks, vecs)
        assert count == 3
        assert store.count("test_col") == 3

        retriever = HybridRetriever(
            embedder=embedder,
            store=store,
            collection_name="test_col",
            top_k=2,
            prefetch_limit=5,
            fallback_unfiltered=True,
        )

        # Unfiltered hybrid RRF query should return revenue chunk first
        hits = retriever.retrieve("revenue 2023")
        assert len(hits) >= 1
        assert hits[0].chunk.chunk_id == "c_rev_2023"
        assert hits[0].retrieval_source == "hybrid"

        # Filtered query for note_14 returns exact footnote chunk
        note_hits = retriever.retrieve(
            "debt maturity",
            retrieval_filter=RetrievalFilter(company="Acme", note_ref="note_14"),
        )
        assert len(note_hits) == 1
        assert note_hits[0].chunk.chunk_id == "c_debt_note14"

        # Strict non-existent filter gracefully falls back when fallback_unfiltered=True
        with patch.object(embedder, "encode_queries", wraps=embedder.encode_queries) as encode:
            fallback_hits = retriever.retrieve(
                "revenue 2023",
                retrieval_filter=RetrievalFilter(company="Acme", year=2023, note_ref="note_99"),
            )
            encode.assert_not_called()
        assert len(fallback_hits) >= 1
        assert any(h.chunk.chunk_id == "c_rev_2023" for h in fallback_hits)
