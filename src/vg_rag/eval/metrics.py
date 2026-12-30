"""Evaluation metrics for numerical accuracy, evidence recall, and verifier diagnostics."""

from __future__ import annotations

import math
from typing import Any

from vg_rag.ingestion.loaders import _try_parse_numeric
from vg_rag.schemas import EvalSample, RAGResult
from vg_rag.verifier.calculator import parse_financial_number


def extract_numeric_answer(text: str) -> float | None:
    """Extract the leading numeric answer from a free-text prediction or gold answer."""
    return parse_financial_number(text)


def numerical_match(
    pred: float | None,
    gold: float | None,
    rel_tol: float = 0.02,
    abs_tol: float = 0.05,
) -> bool:
    """Compare predicted and gold numeric answers within tolerance."""
    if pred is None or gold is None:
        return False
    return math.isclose(pred, gold, rel_tol=rel_tol, abs_tol=abs_tol)


def evidence_recall(retrieved_ids: list[str], gold_ids: list[str]) -> float | None:
    """Compute recall of gold evidence chunk IDs inside retrieved chunk IDs."""
    if not gold_ids:
        return None
    gold_set = set(gold_ids)
    hits = len(gold_set.intersection(retrieved_ids))
    return hits / len(gold_set)


def summarize_results(
    samples: list[EvalSample],
    results: list[RAGResult],
    rel_tol: float = 0.02,
    abs_tol: float = 0.05,
) -> dict[str, Any]:
    """Aggregate benchmark metrics and R1-R5 verifier diagnostics across a run."""
    total = len(results)
    if total == 0:
        return {"total_samples": 0}

    sample_map = {s.sample_id: s for s in samples}
    num_correct = 0
    num_evaluable = 0
    recalls: list[float] = []
    verified_count = 0
    self_corrected_count = 0
    total_steps = 0
    total_latency = 0.0
    violation_counts: dict[str, int] = {f"R{i}": 0 for i in range(1, 6)}

    for res in results:
        total_steps += res.num_steps
        total_latency += res.latency_seconds
        if res.verified:
            verified_count += 1
        if res.self_corrected:
            self_corrected_count += 1

        # Count unique rule violations observed in step 1 (initial failure profile)
        if res.steps and res.steps[0].verification is not None:
            for v in res.steps[0].verification.violations:
                if v.rule_id in violation_counts:
                    violation_counts[v.rule_id] += 1

        sample = sample_map.get(res.sample_id)
        if sample is None:
            continue

        gold_num = sample.gold_numeric
        if gold_num is None:
            gold_num = _try_parse_numeric(sample.gold_answer)
        pred_num = res.final_numeric
        if pred_num is None:
            pred_num = extract_numeric_answer(res.final_answer)

        if gold_num is not None:
            num_evaluable += 1
            if numerical_match(pred_num, gold_num, rel_tol=rel_tol, abs_tol=abs_tol):
                num_correct += 1

        rec = evidence_recall(res.retrieved_chunk_ids, sample.gold_evidence_ids)
        if rec is not None:
            recalls.append(rec)

    mode = results[0].mode
    return {
        "mode": mode,
        "total_samples": total,
        "numeric_evaluable": num_evaluable,
        "numeric_accuracy": (num_correct / num_evaluable) if num_evaluable else None,
        "mean_evidence_recall": (sum(recalls) / len(recalls)) if recalls else None,
        "verified_pass_rate": verified_count / total,
        "self_correction_rate": self_corrected_count / total,
        "avg_steps": total_steps / total,
        "avg_latency_seconds": total_latency / total,
        "initial_violation_counts": violation_counts,
    }
