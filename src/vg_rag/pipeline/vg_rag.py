"""Verifier-Guided Multi-Step RAG (VG-RAG) pipeline with R1-R5 self-correction loop."""

from __future__ import annotations

import time

from vg_rag.llm.client import LLMClientProtocol
from vg_rag.llm.prompts import (
    EXTRACT_AND_ANSWER_SYSTEM,
    REFINE_WITH_VERIFIER_SYSTEM,
    build_extract_prompt,
    build_refine_prompt,
)
from vg_rag.retrieval.hybrid_retriever import HybridRetriever
from vg_rag.schemas import (
    DraftAnswer,
    RAGResult,
    RetrievalFilter,
    RetrievedChunk,
    StepTrace,
    VerificationResult,
)
from vg_rag.verifier.engine import RuleBasedVerifier
from vg_rag.verifier.rules import extract_query_requirements

from .common import merge_chunks, parse_draft_answer


class VerifierGuidedRAGPipeline:
    """Core VG-RAG loop: retrieve -> extract -> verify (R1-R5) -> targeted repair."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMClientProtocol,
        verifier: RuleBasedVerifier,
        top_k: int = 5,
        max_steps: int = 3,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.verifier = verifier
        self.top_k = top_k
        self.max_steps = max(1, max_steps)

    def _is_r4_only_failure(self, verification: VerificationResult) -> bool:
        if verification.passed or verification.computed_value is None:
            return False
        error_rules = {v.rule_id for v in verification.violations if v.severity == "error"}
        return error_rules == {"R4"}

    def run(
        self,
        question: str,
        sample_id: str = "",
        known_company: str | None = None,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RAGResult:
        t0 = time.perf_counter()
        requirements = extract_query_requirements(question, known_company=known_company)

        initial_filter = retrieval_filter
        if initial_filter is None and (requirements.company or requirements.scope):
            initial_filter = RetrievalFilter(
                company=requirements.company,
                scope=requirements.scope,
                year=requirements.years[0] if len(requirements.years) == 1 else None,
            )

        evidence_pool: list[RetrievedChunk] = self.retriever.retrieve(
            query=question,
            top_k=self.top_k,
            retrieval_filter=initial_filter,
        )

        raw = self.llm.generate_json(
            user_prompt=build_extract_prompt(question, evidence_pool),
            system_prompt=EXTRACT_AND_ANSWER_SYSTEM,
        )
        draft: DraftAnswer = parse_draft_answer(raw)
        verification = self.verifier.verify(requirements, draft, evidence_pool)

        steps: list[StepTrace] = [
            StepTrace(
                step=1,
                query=question,
                retrieved_chunk_ids=[c.chunk.chunk_id for c in evidence_pool],
                draft=draft,
                verification=verification,
                action_taken="initial_extract_verify",
            )
        ]

        initial_failed = not verification.passed
        step_idx = 1
        attempted_re_retrieves: set[tuple[str, str]] = set()

        while not verification.passed and step_idx < self.max_steps:
            # Fast deterministic repair when ONLY symbolic arithmetic (R4) failed.
            if self.verifier.config.auto_correct_r4_only and self._is_r4_only_failure(verification):
                step_idx += 1
                assert verification.computed_value is not None
                unit_suffix = f" {draft.unit}" if draft.unit else ""
                draft = draft.model_copy(
                    update={
                        "numeric_answer": verification.computed_value,
                        "answer_text": f"{verification.computed_value:.4g}{unit_suffix}".strip(),
                    }
                )
                verification = self.verifier.verify(requirements, draft, evidence_pool)
                steps.append(
                    StepTrace(
                        step=step_idx,
                        query="(auto_correct_r4)",
                        retrieved_chunk_ids=[],
                        draft=draft,
                        verification=verification,
                        action_taken="auto_correct_r4",
                    )
                )
                continue

            # Identify un-attempted targeted re-retrieval actions.
            error_violations = [v for v in verification.violations if v.severity == "error"]
            pending_re_retrieves: list[tuple[str, RetrievalFilter | None, tuple[str, str]]] = []
            for violation in error_violations:
                if violation.action == "re_retrieve":
                    sub_query = violation.suggested_query or question
                    sub_filter = violation.suggested_filter
                    filter_key = sub_filter.model_dump_json() if sub_filter is not None else ""
                    key = (sub_query, filter_key)
                    if key not in attempted_re_retrieves:
                        attempted_re_retrieves.add(key)
                        pending_re_retrieves.append((sub_query, sub_filter, key))

            # Avoid futile loops when all errors require re-retrieval that was already tried.
            all_re_retrieve = bool(error_violations) and all(
                v.action == "re_retrieve" for v in error_violations
            )
            if all_re_retrieve and not pending_re_retrieves:
                break

            step_idx += 1
            newly_retrieved_ids: list[str] = []
            used_queries: list[str] = []
            for sub_query, sub_filter, _ in pending_re_retrieves:
                used_queries.append(sub_query)
                new_hits = self.retriever.retrieve(
                    query=sub_query,
                    top_k=self.top_k,
                    retrieval_filter=sub_filter,
                )
                before_count = len(evidence_pool)
                evidence_pool = merge_chunks(evidence_pool, new_hits)
                if len(evidence_pool) > before_count:
                    newly_retrieved_ids.extend(
                        c.chunk.chunk_id for c in evidence_pool[before_count:]
                    )

            if all_re_retrieve and not newly_retrieved_ids:
                steps.append(
                    StepTrace(
                        step=step_idx,
                        query=" | ".join(used_queries),
                        retrieved_chunk_ids=[],
                        draft=draft,
                        verification=verification,
                        action_taken="re_retrieve_exhausted",
                    )
                )
                break

            refine_prompt = build_refine_prompt(
                question=question,
                chunks=evidence_pool,
                previous_draft=draft,
                verification=verification,
            )
            raw = self.llm.generate_json(
                user_prompt=refine_prompt,
                system_prompt=REFINE_WITH_VERIFIER_SYSTEM,
            )
            draft = parse_draft_answer(raw)
            verification = self.verifier.verify(requirements, draft, evidence_pool)

            action_label = "re_retrieve_and_refine" if used_queries else "refine_reasoning"
            steps.append(
                StepTrace(
                    step=step_idx,
                    query=" | ".join(used_queries) if used_queries else question,
                    retrieved_chunk_ids=newly_retrieved_ids,
                    draft=draft,
                    verification=verification,
                    action_taken=action_label,
                )
            )

        latency = time.perf_counter() - t0
        return RAGResult(
            sample_id=sample_id,
            mode="vg_rag",
            question=question,
            final_answer=draft.answer_text,
            final_numeric=draft.numeric_answer,
            final_unit=draft.unit,
            final_currency=draft.currency,
            cited_chunk_ids=draft.cited_chunk_ids,
            retrieved_chunk_ids=[c.chunk.chunk_id for c in evidence_pool],
            verified=verification.passed,
            num_steps=len(steps),
            latency_seconds=latency,
            self_corrected=initial_failed and verification.passed,
            steps=steps,
        )
