"""Verifier module: safe symbolic calculator and R1-R5 rule-based verifier."""

from .calculator import UnsafeExpressionError, parse_financial_number, safe_eval_expression
from .engine import RuleBasedVerifier, format_feedback_prompt
from .rules import (
    UNIT_SCALES,
    check_r1_period_entity_scope,
    check_r2_unit_scale,
    check_r3_numerical_grounding,
    check_r4_symbolic_arithmetic,
    check_r5_section_note_completeness,
    extract_query_requirements,
    normalize_unit,
)

__all__ = [
    "RuleBasedVerifier",
    "UNIT_SCALES",
    "UnsafeExpressionError",
    "check_r1_period_entity_scope",
    "check_r2_unit_scale",
    "check_r3_numerical_grounding",
    "check_r4_symbolic_arithmetic",
    "check_r5_section_note_completeness",
    "extract_query_requirements",
    "format_feedback_prompt",
    "normalize_unit",
    "parse_financial_number",
    "safe_eval_expression",
]
