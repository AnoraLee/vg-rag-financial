"""Canonical production naming helpers for evaluation runs and report artifacts.

Run identifier format::

    {dataset}__{split}__{method}__{model}[__{tag}]

Double underscore ``__`` separates fields unambiguously because method names such as
``single_pass_slots`` and splits such as ``numeric_50`` contain single underscores, while
model tags such as ``qwen3-14b`` use hyphens and dots.
"""

from __future__ import annotations

import re
from pathlib import Path

FIELD_SEP = "__"

_UNSAFE_WITH_UNDERSCORE = re.compile(r"[^a-z0-9._-]+")
_UNSAFE_NO_UNDERSCORE = re.compile(r"[^a-z0-9.-]+")
_MULTI_UNDERSCORE = re.compile(r"_+")
_MULTI_HYPHEN = re.compile(r"-+")


def sanitize_slug(value: str, *, allow_underscore: bool = True) -> str:
    """Normalize a string into a filesystem-safe lowercase identifier segment."""
    slug = value.strip().lower()
    if allow_underscore:
        slug = re.sub(r"[:/\s]+", "-", slug)
        slug = _UNSAFE_WITH_UNDERSCORE.sub("-", slug)
        slug = _MULTI_UNDERSCORE.sub("_", slug)
        slug = _MULTI_HYPHEN.sub("-", slug)
        slug = slug.strip("._-")
    else:
        slug = re.sub(r"[:/_\s]+", "-", slug)
        slug = _UNSAFE_NO_UNDERSCORE.sub("-", slug)
        slug = _MULTI_HYPHEN.sub("-", slug)
        slug = slug.strip(".-")
    if not slug:
        raise ValueError(f"Cannot build a valid slug from {value!r}")
    return slug


def infer_split_from_eval_path(eval_path: str | Path, dataset: str) -> str:
    """Infer a normalized split label from an evaluation JSONL filename.

    Examples:
        ``data/eval/financebench_numeric.jsonl`` (dataset ``financebench``) -> ``numeric``
        ``data/eval/lofin_numeric_50.jsonl`` (dataset ``lofin``) -> ``numeric_50``
    """
    stem = Path(eval_path).stem
    ds_prefix = f"{dataset.strip().lower()}_"
    if stem.lower().startswith(ds_prefix) and len(stem) > len(ds_prefix):
        stem = stem[len(ds_prefix) :]
    return sanitize_slug(stem, allow_underscore=True)


def build_run_name(
    dataset: str,
    split: str,
    method: str,
    model: str,
    tag: str | None = None,
) -> str:
    """Build a canonical run identifier: ``{dataset}__{split}__{method}__{model}[__{tag}]``."""
    parts = [
        sanitize_slug(dataset, allow_underscore=True),
        sanitize_slug(split, allow_underscore=True),
        sanitize_slug(method, allow_underscore=True),
        sanitize_slug(model, allow_underscore=False),
    ]
    if tag and tag.strip():
        parts.append(sanitize_slug(tag, allow_underscore=False))
    return FIELD_SEP.join(parts)


def build_comparison_report_name(
    dataset: str,
    split: str,
    model: str | None = None,
    tag: str | None = None,
) -> str:
    """Build a canonical comparison Markdown filename."""
    parts = [
        "comparison",
        sanitize_slug(dataset, allow_underscore=True),
        sanitize_slug(split, allow_underscore=True),
    ]
    if model and model.strip():
        parts.append(sanitize_slug(model, allow_underscore=False))
    if tag and tag.strip():
        parts.append(sanitize_slug(tag, allow_underscore=False))
    return FIELD_SEP.join(parts) + ".md"


def parse_run_name(run_name: str) -> dict[str, str | None] | None:
    """Parse a 4-part or 5-part canonical run name; return ``None`` if non-canonical."""
    parts = run_name.split(FIELD_SEP)
    if len(parts) not in (4, 5) or any(not p for p in parts):
        return None
    return {
        "dataset": parts[0],
        "split": parts[1],
        "method": parts[2],
        "model": parts[3],
        "tag": parts[4] if len(parts) == 5 else None,
    }


def format_display_labels(run_stems: list[str], strip_prefix: str = "") -> list[str]:
    """Produce concise column/row labels for comparison tables.

    If ``strip_prefix`` is provided, preserves exact ``removeprefix`` behavior.
    Otherwise, when all stems are canonical and share ``(dataset, split, model)``,
    returns just ``method`` (or ``method__tag``) so tables stay readable.
    """
    if strip_prefix:
        return [stem.removeprefix(strip_prefix) for stem in run_stems]
    parsed = [parse_run_name(stem) for stem in run_stems]
    if parsed and all(item is not None for item in parsed):
        contexts = {(item["dataset"], item["split"], item["model"]) for item in parsed if item}
        if len(contexts) == 1:
            labels = []
            for item in parsed:
                assert item is not None
                label = item["method"] or ""
                if item["tag"]:
                    label = f"{label}{FIELD_SEP}{item['tag']}"
                labels.append(label)
            return labels
    return list(run_stems)
