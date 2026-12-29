"""Safe AST-based symbolic arithmetic evaluator and financial number parser."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable
from typing import Any

_MAX_EXPONENT = 100

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sum": sum,
}

_CLEAN_NUM_RE = re.compile(r"[-+]?\(?\s*[$€₫]?\s*\d[\d,\s]*(?:\.\d+)?\s*%?\s*\)?")


class UnsafeExpressionError(ValueError):
    """Raised when an expression contains disallowed AST nodes or operations."""


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        raise UnsafeExpressionError(f"Unsupported constant: {node.value!r}")

    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise UnsafeExpressionError(f"Unsupported unary operator: {type(node.op).__name__}")
        return float(op(_eval_node(node.operand)))

    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise UnsafeExpressionError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise UnsafeExpressionError(f"Exponent {right} exceeds safety limit {_MAX_EXPONENT}")
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("Division by zero in financial formula")
        return float(op(left, right))

    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval_node(el) for el in node.elts]  # type: ignore[return-value]

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise UnsafeExpressionError("Function call is not allowed in symbolic evaluator")
        if node.keywords:
            raise UnsafeExpressionError("Keyword arguments are not allowed in symbolic evaluator")
        args = [_eval_node(arg) for arg in node.args]
        if node.func.id == "pow" and len(args) >= 2 and abs(float(args[1])) > _MAX_EXPONENT:
            raise UnsafeExpressionError(f"Exponent exceeds safety limit {_MAX_EXPONENT}")
        if node.func.id == "round" and len(args) >= 2:
            if not float(args[1]).is_integer():
                raise UnsafeExpressionError("round() ndigits must be an integer")
            args[1] = int(args[1])
        return float(_ALLOWED_FUNCS[node.func.id](*args))

    raise UnsafeExpressionError(f"Disallowed AST node: {type(node).__name__}")


def _normalize_expression(expression: str) -> str:
    expr = expression.strip()
    if "=" in expr:
        expr = expr.split("=")[-1].strip()
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-")
    # Strip thousands separators inside numeric literals like 1,234.56
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)
    # Remove trailing currency symbols or percent signs inside pure arithmetic expressions
    expr = expr.replace("$", "").replace("€", "").replace("₫", "")
    return expr.strip()


def safe_eval_expression(expression: str) -> float:
    """Safely evaluate a numeric arithmetic expression using Python AST."""
    normalized = _normalize_expression(expression)
    if not normalized:
        raise UnsafeExpressionError("Empty arithmetic expression")
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid expression syntax: {expression}") from exc
    return float(_eval_node(tree))


def parse_financial_number(raw: str) -> float | None:
    """Parse accounting/financial numbers including `(1,234.5)`, currency symbols, and `%`."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None

    match = _CLEAN_NUM_RE.search(text)
    token = match.group(0) if match else text
    token = token.strip()
    negative = token.startswith("(") and token.endswith(")")
    token = token.strip("()").replace("$", "").replace("€", "").replace("₫", "")
    token = token.replace("%", "").replace(",", "").replace(" ", "")
    if not token:
        return None
    try:
        value = float(token)
    except ValueError:
        return None
    if negative:
        value = -abs(value)
    return value
