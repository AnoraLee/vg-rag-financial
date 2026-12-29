"""Hybrid Dense + Sparse retriever with progressive metadata filter relaxation."""

from __future__ import annotations

from vg_rag.indexing.embedder import EmbedderProtocol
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

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> list[RetrievedChunk]:
        limit = self.top_k if top_k is None else top_k
        query_vec = self.embedder.encode_queries([query])[0]

        hits = self.store.search(
            collection_name=self.collection_name,
            query_vector=query_vec,
            top_k=limit,
            prefetch_limit=self.prefetch_limit,
            retrieval_filter=retrieval_filter,
            use_dense=self.use_dense,
            use_sparse=self.use_sparse,
        )
        if hits or not self.fallback_unfiltered or retrieval_filter is None or retrieval_filter.is_empty():
            return hits

        # Relax fine-grained constraints (note_ref / section) before dropping all filters.
        if retrieval_filter.note_ref is not None or retrieval_filter.section is not None:
            relaxed = retrieval_filter.model_copy(update={"note_ref": None, "section": None})
            if not relaxed.is_empty():
                hits = self.store.search(
                    collection_name=self.collection_name,
                    query_vector=query_vec,
                    top_k=limit,
                    prefetch_limit=self.prefetch_limit,
                    retrieval_filter=relaxed,
                    use_dense=self.use_dense,
                    use_sparse=self.use_sparse,
                )
                if hits:
                    return hits

        return self.store.search(
            collection_name=self.collection_name,
            query_vector=query_vec,
            top_k=limit,
            prefetch_limit=self.prefetch_limit,
            retrieval_filter=None,
            use_dense=self.use_dense,
            use_sparse=self.use_sparse,
        )
