"""Pydantic data models shared across ingestion, indexing, retrieval, verifier, and eval."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    """Structured metadata stored as Qdrant payload for rule-based filtering."""

    dataset: str = "financebench"
    doc_id: str = ""
    company: str = ""
    year: int | None = None
    period: str | None = None
    scope: str | None = None  # "consolidated" | "separate" | None
    section: str | None = None  # "income_statement" | "balance_sheet" | "cash_flow" | "notes" | "mdna"
    note_ref: str | None = None  # e.g., "note_14"
    unit: str | None = None  # e.g., "millions", "billions", "thousands", "percent"
    currency: str | None = None  # e.g., "USD", "VND", "EUR"
    page: int | None = None
    is_table: bool = False


class DocumentChunk(BaseModel):
    """Normalized document chunk across English and Vietnamese financial datasets."""

    chunk_id: str
    text: str
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)


class RetrievedChunk(BaseModel):
    """Chunk returned by hybrid retrieval with relevance score."""

    chunk: DocumentChunk
    score: float
    retrieval_source: str = "hybrid"


class RetrievalFilter(BaseModel):
    """Optional metadata filter applied during Qdrant retrieval."""

    dataset: str | None = None
    company: str | None = None
    year: int | None = None
    period: str | None = None
    scope: str | None = None
    section: str | None = None
    note_ref: str | None = None

    def is_empty(self) -> bool:
        return all(
            value is None
            for value in (
                self.dataset,
                self.company,
                self.year,
                self.period,
                self.scope,
                self.section,
                self.note_ref,
            )
        )


class ExtractedFact(BaseModel):
    """Single grounded numeric fact extracted by the LLM from a retrieved chunk."""

    label: str
    value: float
    raw_text: str = ""
    unit: str | None = None
    currency: str | None = None
    period: str | None = None
    company: str | None = None
    scope: str | None = None
    chunk_id: str = ""


class QueryRequirements(BaseModel):
    """Structured constraints parsed from the user question for verification."""

    company: str | None = None
    years: list[int] = Field(default_factory=list)
    periods: list[str] = Field(default_factory=list)
    scope: str | None = None
    expected_unit: str | None = None
    expected_currency: str | None = None
    requested_sections: list[str] = Field(default_factory=list)
    requested_note_refs: list[str] = Field(default_factory=list)
    requires_calculation: bool = False


class DraftAnswer(BaseModel):
    """Structured candidate answer produced by the LLM before verification."""

    answer_text: str
    numeric_answer: float | None = None
    unit: str | None = None
    currency: str | None = None
    formula: str | None = None
    facts: list[ExtractedFact] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    reasoning: str = ""


class RuleViolation(BaseModel):
    """Violation raised by one of the R1-R5 financial verification rules."""

    rule_id: Literal["R1", "R2", "R3", "R4", "R5"]
    severity: Literal["error", "warning"] = "error"
    message: str
    action: Literal["re_retrieve", "re_reason", "re_calculate"] = "re_reason"
    suggested_query: str | None = None
    suggested_filter: RetrievalFilter | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Aggregated output of running the rule-based verifier over a draft answer."""

    passed: bool
    violations: list[RuleViolation] = Field(default_factory=list)
    computed_value: float | None = None
    feedback_prompt: str = ""


class StepTrace(BaseModel):
    """Execution trace of a single step inside a multi-step or VG-RAG run."""

    step: int
    query: str
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    draft: DraftAnswer | None = None
    verification: VerificationResult | None = None
    action_taken: str = ""


class EvalSample(BaseModel):
    """Standardized evaluation item across FinanceBench, VietFinTab, and OCR financials."""

    sample_id: str
    dataset: str
    question: str
    gold_answer: str
    gold_numeric: float | None = None
    gold_unit: str | None = None
    company: str | None = None
    year: int | None = None
    gold_evidence_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class StagedDocument(BaseModel):
    """Silver-layer cleaned, validated, deduplicated financial document before chunking."""

    doc_id: str
    dataset: str
    company: str = ""
    year: int | None = None
    period: str | None = None
    scope: str | None = None
    section: str | None = None
    note_ref: str | None = None
    unit: str | None = None
    currency: str | None = None
    number_locale: str = "en_US"  # "en_US" | "vi_VN"
    source_path: str = ""
    content_sha256: str = ""
    text: str
    is_table: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class QuarantinedRecord(BaseModel):
    """Rejected record captured during Silver-layer data quality gating."""

    doc_id: str
    dataset: str
    source_path: str = ""
    reasons: list[str] = Field(default_factory=list)
    raw_preview: str = ""


class RAGResult(BaseModel):
    """Complete result returned by any RAG pipeline."""

    sample_id: str = ""
    mode: str
    question: str
    final_answer: str
    final_numeric: float | None = None
    final_unit: str | None = None
    final_currency: str | None = None
    cited_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    verified: bool = False
    num_steps: int = 1
    latency_seconds: float = 0.0
    self_corrected: bool = False
    steps: list[StepTrace] = Field(default_factory=list)
