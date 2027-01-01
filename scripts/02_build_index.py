"""Build Qdrant Local Embedded hybrid index using BAAI/bge-m3 (Dense + Sparse)."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from vg_rag.config import load_config
from vg_rag.indexing import BGEM3Embedder, QdrantHybridStore
from vg_rag.ingestion import load_chunks_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build BGE-M3 + Qdrant Local hybrid index.")
    parser.add_argument("--dataset", default="financebench", help="Dataset prefix in data/processed.")
    parser.add_argument("--chunks-file", default=None, help="Explicit JSONL chunks path.")
    parser.add_argument("--collection", default=None, help="Qdrant collection name override.")
    parser.add_argument("--device", default=None, help="Override EMBEDDER_DEVICE (e.g. cuda or cpu).")
    parser.add_argument("--batch-size", type=int, default=None, help="Embedding batch size.")
    parser.add_argument("--recreate", action="store_true", help="Drop and rebuild collection.")
    parser.add_argument("--base-config", help="Override the base config selected for this dataset.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(dataset=args.dataset, base_config_path=args.base_config)
    device = args.device or cfg.embedder.device
    batch_size = cfg.embedder.batch_size if args.batch_size is None else args.batch_size
    collection = args.collection or cfg.retrieval.collection_name

    chunks_path = (
        Path(args.chunks_file)
        if args.chunks_file
        else Path(cfg.paths.processed_data) / f"{args.dataset}_chunks.jsonl"
    )
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {chunks_path}. "
            "Run scripts/00_crawl_raw_data.py and scripts/01_clean_and_prepare_data.py first."
        )

    if batch_size < 1:
        raise ValueError("Embedding batch size must be positive")
    chunks = load_chunks_jsonl(chunks_path)
    if not chunks:
        raise ValueError(f"No chunks to index in {chunks_path}")
    print(f"[02] Loaded {len(chunks)} chunks from {chunks_path}")

    embedder = BGEM3Embedder(
        model_name=cfg.embedder.model_name,
        device=device,
        batch_size=batch_size,
        max_length=cfg.embedder.max_length,
        use_fp16=cfg.embedder.use_fp16,
    )

    with QdrantHybridStore(path=cfg.paths.qdrant_storage) as store:
        store.ensure_collection(
            collection_name=collection,
            dense_dim=cfg.embedder.dense_dim,
            recreate=args.recreate,
        )
        for start in tqdm(range(0, len(chunks), batch_size), desc="Indexing"):
            batch_chunks = chunks[start : start + batch_size]
            vectors = embedder.encode_corpus([c.text for c in batch_chunks])
            store.upsert_chunks(collection, batch_chunks, vectors, batch_size=batch_size)
        total = store.count(collection)

    print(f"[02] Done. Collection '{collection}' now holds {total} points at {cfg.paths.qdrant_storage}")


if __name__ == "__main__":
    main()
