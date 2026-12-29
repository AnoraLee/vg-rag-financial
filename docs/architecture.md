# System Architecture — VG-RAG Financial

## Overview

`vg-rag-financial` implements a **Verifier-Guided Multi-Step Retrieval-Augmented Generation (VG-RAG)** pipeline designed for English and Vietnamese financial reports on modest local hardware (RTX 2050 4 GB VRAM, 16 GB RAM).

```mermaid
flowchart LR
    Q[Financial Question] --> REQ[Query Requirements Extractor]
    REQ --> RET[Hybrid Retriever: BGE-M3 + Qdrant RRF]
    RET --> LLM[OpenAI-Compatible LLM: qwen3:4b / Gemini]
    LLM --> DRAFT[Structured DraftAnswer JSON]
    DRAFT --> VER[Rule-Based Verifier R1-R5 + AST Calculator]
    VER -- Pass --> OUT[Verified Final Answer + Trace]
    VER -- "Fail: R4 only" --> AUTO[Deterministic Python Auto-Correct]
    AUTO --> VER
    VER -- "Fail: R1/R5 re_retrieve" --> RET
    VER -- "Fail: R2/R3 re_reason" --> LLM
```

## Hardware & Stack Strategy

| Component | Choice | Rationale |
|---|---|---|
| LLM (Primary) | Ollama `qwen3:4b` (OpenAI-compatible) | Fits in 4 GB VRAM; zero API cost for multi-step loops and ablations |
| LLM (Comparison) | Gemini `gemini-2.5-flash` (OpenAI-compatible) | Free-tier benchmark comparing SLM vs. frontier LLM |
| Embeddings | `BAAI/bge-m3` (`FlagEmbedding`) | Bilingual EN/VI, 8K context, unified Dense (1024-d) + Sparse/Lexical |
| Vector Store | Qdrant Local Embedded (`storage/qdrant/`) | Native Dense+Sparse RRF + payload filtering, no Docker required |
| Arithmetic | Python AST sandbox (`calculator.py`) | Eliminates arithmetic errors common in 4B SLMs |

### VRAM Separation Rule
1. **Indexing (`02_build_index.py`)**: Stop Ollama (`ollama stop qwen3:4b`) and run `bge-m3` FP16 on `cuda`.
2. **RAG / Eval (`03`, `04`)**: Set `EMBEDDER_DEVICE=cpu` so `qwen3:4b` has full GPU VRAM while `bge-m3` encodes short queries on CPU.

## Module Layout

- `src/vg_rag/schemas.py`: Pydantic contracts shared across all stages.
- `src/vg_rag/config.py`: YAML + `.env` loader (`AppConfig`).
- `src/vg_rag/ingestion/`: Dataset normalizers (FinanceBench, VietFinTab, OCR Annual Financials) and table-preserving chunker.
- `src/vg_rag/indexing/`: `BGEM3Embedder` and `QdrantHybridStore`.
- `src/vg_rag/retrieval/`: `HybridRetriever` with progressive filter relaxation.
- `src/vg_rag/verifier/`: AST evaluator + `R1`–`R5` rules + `RuleBasedVerifier`.
- `src/vg_rag/pipeline/`: `BaselineRAGPipeline`, `MultiStepRAGPipeline`, `VerifierGuidedRAGPipeline`.
- `src/vg_rag/eval/`: Metrics (`numerical_match`, `evidence_recall`) and JSONL/Markdown runner.
