"""Unit tests for the safe AST symbolic calculator and financial number parser."""

from __future__ import annotations

import pytest

from vg_rag.verifier.calculator import (
    UnsafeExpressionError,
    parse_financial_number,
    safe_eval_expression,
)


def test_safe_eval_basic_arithmetic() -> None:
    assert safe_eval_expression("(1250 - 1000) / 1000 * 100") == pytest.approx(25.0)
    assert safe_eval_expression("1,200 + 300.5") == pytest.approx(1500.5)
    assert safe_eval_expression("2 ** 3 + 4 × 2 ÷ 2") == pytest.approx(12.0)
    assert safe_eval_expression("ratio = (500 - 400) / 400") == pytest.approx(0.25)


def test_safe_eval_allowed_functions() -> None:
    assert safe_eval_expression("abs(-42.5)") == pytest.approx(42.5)
    assert safe_eval_expression("round(10 / 3, 2)") == pytest.approx(3.33)
    assert safe_eval_expression("min(10, 4, 8)") == pytest.approx(4.0)
    assert safe_eval_expression("max(10, 4, 8)") == pytest.approx(10.0)
    assert safe_eval_expression("pow(2, 4)") == pytest.approx(16.0)
    assert safe_eval_expression("sum([10, 20, 30])") == pytest.approx(60.0)


def test_safe_eval_rejects_unsafe_nodes() -> None:
    with pytest.raises(UnsafeExpressionError):
        safe_eval_expression("__import__('os').system('echo hi')")
    with pytest.raises(UnsafeExpressionError):
        safe_eval_expression("open('secret.txt').read()")
    with pytest.raises(UnsafeExpressionError):
        safe_eval_expression("2 ** 1000")
    with pytest.raises(UnsafeExpressionError):
        safe_eval_expression("[x for x in range(5)]")
    with pytest.raises(ZeroDivisionError):
        safe_eval_expression("100 / 0")


def test_parse_financial_number() -> None:
    assert parse_financial_number("1,234.56") == pytest.approx(1234.56)
    assert parse_financial_number("(1,234.5)") == pytest.approx(-1234.5)
    assert parse_financial_number("$45.2") == pytest.approx(45.2)
    assert parse_financial_number("18.7%") == pytest.approx(18.7)
    assert parse_financial_number("") is None
    assert parse_financial_number("N/A") is None


def test_loader_try_parse_numeric_regressions() -> None:
    from vg_rag.ingestion.loaders import _try_parse_numeric

    assert _try_parse_numeric("$1577.00") == pytest.approx(1577.0)
    assert _try_parse_numeric("$8.70 billion") == pytest.approx(8.7)
    assert _try_parse_numeric("($1,234.50 million)") == pytest.approx(-1234.5)
    assert (
        _try_parse_numeric(
            "Operating Margin for 3M in FY2022 has decreased by 1.7% primarily due to one-off charges"
        )
        is None
    )
    assert _try_parse_numeric("The consumer segment shrunk by 0.9% organically.") is None

