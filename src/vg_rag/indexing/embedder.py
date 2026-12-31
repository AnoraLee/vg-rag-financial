"""BAAI/bge-m3 wrapper producing both Dense (1024-dim) and Sparse/Lexical vectors."""

from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class HybridVector:
    """Combined dense + sparse embedding output from BGE-M3."""

    dense: list[float]
    sparse_indices: list[int] = field(default_factory=list)
    sparse_values: list[float] = field(default_factory=list)


class EmbedderProtocol(Protocol):
    """Minimal embedder interface so tests can inject deterministic fake embedders."""

    def encode_queries(self, queries: list[str]) -> list[HybridVector]: ...

    def encode_corpus(self, texts: list[str]) -> list[HybridVector]: ...


def _lexical_dict_to_sparse(lexical_weights: dict[Any, Any]) -> tuple[list[int], list[float]]:
    indices: list[int] = []
    values: list[float] = []
    for raw_key, raw_val in lexical_weights.items():
        try:
            idx = int(raw_key)
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if val > 0.0:
            indices.append(idx)
            values.append(val)
    return indices, values


class BGEM3Embedder:
    """Lazy-loading `BAAI/bge-m3` embedder backed by `FlagEmbedding.BGEM3FlagModel`."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        batch_size: int = 8,
        max_length: int = 4096,
        use_fp16: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.use_fp16 = use_fp16 and device.lower() != "cpu"
        self._model: Any = None

    def _get_model(self) -> Any:
        if self._model is None:
            from FlagEmbedding import BGEM3FlagModel

            self._model = BGEM3FlagModel(
                model_name_or_path=self.model_name,
                use_fp16=self.use_fp16,
                devices=self.device,
                batch_size=self.batch_size,
                query_max_length=min(512, self.max_length),
                passage_max_length=self.max_length,
            )
        return self._model

    def _to_hybrid_vectors(self, output: dict[str, Any]) -> list[HybridVector]:
        dense_vecs = output["dense_vecs"]
        lexical_list = output.get("lexical_weights") or [{} for _ in range(len(dense_vecs))]
        results: list[HybridVector] = []
        for dense_row, lex_dict in zip(dense_vecs, lexical_list, strict=True):
            dense_list = dense_row.tolist() if hasattr(dense_row, "tolist") else [float(x) for x in dense_row]
            sp_idx, sp_val = _lexical_dict_to_sparse(lex_dict or {})
            results.append(
                HybridVector(dense=dense_list, sparse_indices=sp_idx, sparse_values=sp_val)
            )
        return results

    def encode_queries(self, queries: list[str]) -> list[HybridVector]:
        if not queries:
            return []
        model = self._get_model()
        output = model.encode_queries(
            list(queries),
            batch_size=self.batch_size,
            max_length=min(512, self.max_length),
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        return self._to_hybrid_vectors(output)

    def encode_corpus(self, texts: list[str]) -> list[HybridVector]:
        if not texts:
            return []
        model = self._get_model()
        output = model.encode_corpus(
            list(texts),
            batch_size=self.batch_size,
            max_length=self.max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        return self._to_hybrid_vectors(output)

    def close(self) -> None:
        """Release worker pool and model weights explicitly before interpreter shutdown."""
        if self._model is None:
            return
        stop_pool = getattr(self._model, "stop_self_pool", None)
        if callable(stop_pool):
            try:
                stop_pool()
            except Exception:
                pass
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
