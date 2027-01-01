"""Hybrid Dense + Sparse retriever with progressive metadata filter relaxation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from functools import lru_cache

from vg_rag.config import AppConfig
from vg_rag.indexing.embedder import BGEM3Embedder, EmbedderProtocol, HybridVector
from vg_rag.indexing.qdrant_store import QdrantHybridStore
from vg_rag.schemas import RetrievalFilter, RetrievedChunk


class HybridRetriever:
    """Retrieves financial document chunks using BGE-M3 dense+sparse RRF via Qdrant."""

    def __init__(
        self,
        embedder: EmbedderProtocol,
        store: QdrantHybridStore,
        collection_name: str = "vg_rag_financial",
        top_k: int = 5,
        prefetch_limit: int = 20,
        use_dense: bool = True,
        use_sparse: bool = True,
        fallback_unfiltered: bool = True,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.collection_name = collection_name
        self.top_k = top_k
        self.prefetch_limit = prefetch_limit
        self.use_dense = use_dense
        self.use_sparse = use_sparse
        self.fallback_unfiltered = fallback_unfiltered

        @lru_cache(maxsize=64)
        def query_vector(query: str) -> HybridVector:
            return embedder.encode_queries([query])[0]

        self._query_vector = query_vector

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        limit = self.top_k if top_k is None else top_k
        query_vec = self._query_vector(query)

        filters = [retrieval_filter]
        if self.fallback_unfiltered and retrieval_filter and not retrieval_filter.is_empty():
            if retrieval_filter.note_ref is not None or retrieval_filter.section is not None:
                relaxed = retrieval_filter.model_copy(update={"note_ref": None, "section": None})
                if not relaxed.is_empty():
                    filters.append(relaxed)
            filters.append(None)

        for active_filter in filters:
            hits = self.store.search(
                collection_name=self.collection_name,
                query_vector=query_vec,
                top_k=limit,
                prefetch_limit=self.prefetch_limit,
                retrieval_filter=active_filter,
                use_dense=self.use_dense,
                use_sparse=self.use_sparse,
            )
            if hits:
                return hits
        return []


@contextmanager
def open_retriever(cfg: AppConfig) -> Iterator[HybridRetriever]:
    """Open the configured local index and release the embedder even if evaluation fails."""
    embedder = BGEM3Embedder(
        model_name=cfg.embedder.model_name,
        device=cfg.embedder.device,
        batch_size=cfg.embedder.batch_size,
        max_length=cfg.embedder.max_length,
        use_fp16=cfg.embedder.use_fp16,
    )
    with closing(embedder), QdrantHybridStore(path=cfg.paths.qdrant_storage) as store:
        yield HybridRetriever(embedder, store, **cfg.retrieval.model_dump())
