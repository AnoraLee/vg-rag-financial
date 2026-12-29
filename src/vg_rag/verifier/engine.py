"""RuleBasedVerifier engine orchestrating R1-R5 checks and feedback generation."""

from __future__ import annotations

from vg_rag.config import VerifierRulesConfig
from vg_rag.schemas import (
    DraftAnswer,
    QueryRequirements,
    RetrievedChunk,
    RuleViolation,
    VerificationResult,
)

from .rules import (
    check_r1_period_entity_scope,
    check_r2_unit_scale,
    check_r3_numerical_grounding,
    check_r4_symbolic_arithmetic,
    check_r5_section_note_completeness,
)


def format_feedback_prompt(violations: list[RuleViolation]) -> str:
    """Format rule violations as actionable structured instructions for LLM refinement."""
    if not violations:
        return ""
    lines = ["The previous draft failed the following verification rules:"]
    for idx, v in enumerate(violations, start=1):
        lines.append(f"{idx}. [{v.rule_id} | {v.action}] {v.message}")
    return "\n".join(lines)


class RuleBasedVerifier:
    """Runs configurable R1-R5 financial verification checks on a DraftAnswer."""

    def __init__(self, config: VerifierRulesConfig | None = None) -> None:
        self.config = config or VerifierRulesConfig()

    def verify(
        self,
        requirements: QueryRequirements,
        draft: DraftAnswer,
        chunks: list[RetrievedChunk],
    ) -> VerificationResult:
        violations: list[RuleViolation] = []
        computed_value: float | None = None

        if self.config.r1_period_entity_scope:
            violations.extend(check_r1_period_entity_scope(requirements, draft, chunks))

        if self.config.r2_unit_scale:
            violations.extend(check_r2_unit_scale(requirements, draft, chunks))

        if self.config.r3_numerical_grounding:
            violations.extend(
                check_r3_numerical_grounding(
                    draft,
                    chunks,
                    relative_tolerance=self.config.relative_tolerance,
                    absolute_tolerance=max(0.05, self.config.absolute_tolerance),
                )
            )

        if self.config.r4_symbolic_arithmetic:
            r4_violations, computed_value = check_r4_symbolic_arithmetic(
                draft,
                relative_tolerance=self.config.relative_tolerance,
                absolute_tolerance=self.config.absolute_tolerance,
            )
            violations.extend(r4_violations)

        if self.config.r5_section_note_completeness:
            violations.extend(check_r5_section_note_completeness(requirements, draft, chunks))

        errors = [v for v in violations if v.severity == "error"]
        return VerificationResult(
            passed=len(errors) == 0,
            violations=violations,
            computed_value=computed_value,
            feedback_prompt=format_feedback_prompt(violations),
        )
