"""Fixed question sets for repeated progress reports.

Every report must cover at least 50 questions, and later reports must reuse exactly the same
questions. This module puts the eligible questions of a benchmark into one fixed order. The set
of size N is the first N questions of that order, so a larger set always contains the smaller
one: 50 questions now, 100 or all of them later, without changing the first 50.

The order depends only on the question ids, the group each question belongs to and a seed
string (SHA-256). It does not depend on file order, on the Python version or on `random`.

Only question ids and document names are meant to be committed. The question texts and gold
answers stay in the git-ignored data folders.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

LOFIN_SEED = "lofin-fixed-2026-12-31"
# The commit of the Hugging Face dataset HYdsl/Open-domain_Financial_QA the question files came from.
LOFIN_REVISION = "93df3a9f93ded87b46cb5155f9026e8e76d8a2b6"
LOFIN_FILES = {"table": "numeric_table_test.jsonl", "text": "numeric_text_test.jsonl"}
# FinanceBench questions are part of LOFin. The team tunes prompts on FinanceBench, so they are
# left out of the LOFin set to keep it free of questions already used for tuning.
LOFIN_EXCLUDED_ORIGINS = ("financebench",)

_NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")
_DOC_NAME_RE = re.compile(r"^(?P<ticker>[^_]+)_(?P<year>\d{4})")


def hash_key(seed: str, qid: str) -> str:
    """Fixed pseudo-random key of one question: SHA-256 of `seed|qid`."""
    return hashlib.sha256(f"{seed}|{qid}".encode("utf-8")).hexdigest()


def fixed_order(groups: Mapping[str, Sequence[str]], seed: str) -> list[str]:
    """Return every question id once, in a fixed order whose every prefix mirrors the groups.

    Inside a group the questions are sorted by `hash_key`. The r-th of the m questions of a group
    (r counted from 0) gets the position (2r + 1) / (2m), a number between 0 and 1. All groups are
    then merged by position. The first N ids therefore hold about N * m / M questions of each
    group (M = all questions), and the first N ids are always the start of the first N + 1 ids.
    """
    keyed: list[tuple[Fraction, str, str]] = []
    for name in sorted(groups):
        ids = sorted((hash_key(seed, qid), qid) for qid in set(groups[name]))
        for rank, (digest, qid) in enumerate(ids):
            keyed.append((Fraction(2 * rank + 1, 2 * len(ids)), digest, qid))
    keyed.sort()
    ordered = [qid for _, _, qid in keyed]
    if len(set(ordered)) != len(ordered):
        raise ValueError("a question id appears in more than one group")
    return ordered


def parse_gold_number(value: Any) -> float | None:
    """Read a gold answer such as `-14.0%`, `$ 240.41`, `.385` or 0.043 as a number; None for prose."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = re.sub(r"[\s$,%]", "", str(value))
    return float(text) if _NUMBER_RE.fullmatch(text) else None


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts, skipping empty lines."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write dicts as JSONL with LF line ends."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, to record exactly which input a set was built from."""
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


# --------------------------------------------------------------------------------------------
# LOFin
# --------------------------------------------------------------------------------------------


def lofin_origin(qid: str) -> str:
    """Which earlier dataset a LOFin question comes from, read from the shape of its id."""
    if qid.startswith("financebench_"):
        return "financebench"
    if qid.startswith("openqa_"):
        return "secqa"
    return "finqa"


def load_lofin_numeric(raw_dir: str | Path) -> list[dict[str, Any]]:
    """Read the numeric LOFin questions; tag each with `answer_type` (table or text) and `origin`."""
    rows: list[dict[str, Any]] = []
    for answer_type, filename in LOFIN_FILES.items():
        for row in read_jsonl(Path(raw_dir) / filename):
            qid = str(row["qid"])
            rows.append({**row, "qid": qid, "answer_type": answer_type, "origin": lofin_origin(qid)})
    if len({row["qid"] for row in rows}) != len(rows):
        raise ValueError("a LOFin question id appears twice in the numeric files")
    return rows


def lofin_groups(
    rows: Sequence[Mapping[str, Any]],
    excluded_origins: Sequence[str] = LOFIN_EXCLUDED_ORIGINS,
) -> dict[str, list[str]]:
    """Group the eligible questions by origin and answer type, for example `finqa_table`.

    A question is eligible when its origin is not excluded and its gold answer reads as a number.
    """
    groups: dict[str, list[str]] = {}
    for row in rows:
        if row["origin"] in excluded_origins or parse_gold_number(row["answer"]) is None:
            continue
        groups.setdefault(f"{row['origin']}_{row['answer_type']}", []).append(row["qid"])
    return groups


def split_doc_name(doc_name: str) -> tuple[str | None, int | None]:
    """Split a LOFin document name such as `PFE_2023Q2_10Q` into ticker and year."""
    match = _DOC_NAME_RE.match(doc_name)
    if not match:
        return None, None
    return match.group("ticker"), int(match.group("year"))


def lofin_page_id(doc_name: str, page_num: int) -> str:
    """The id of one page of a LOFin document, in the form the benchmark's own evaluator compares."""
    return f"{doc_name}_{page_num}"


def lofin_eval_sample(row: Mapping[str, Any], set_name: str) -> dict[str, Any]:
    """Turn one LOFin question into the fields of `vg_rag.schemas.EvalSample`.

    `company` and `year` stay empty on purpose: the old runner passes `company` to the pipeline as
    a hint, and the document a question needs must not be given away. The gold evidence (document
    name and page) is kept in `metadata`, and as page ids in `gold_evidence_ids`: only the
    retrieval score and the oracle baseline read those.
    """
    evidences = [
        {"doc_name": str(ev["doc_name"]), "page_num": ev.get("page_num")} for ev in row.get("evidences") or []
    ]
    answer = row["answer"]
    return {
        "sample_id": row["qid"],
        "dataset": "lofin",
        "question": row["question"],
        "gold_answer": str(answer),
        "gold_numeric": parse_gold_number(answer),
        "gold_unit": "%" if str(answer).strip().endswith("%") else None,
        "company": None,
        "year": None,
        "gold_evidence_ids": [
            lofin_page_id(ev["doc_name"], ev["page_num"]) for ev in evidences if isinstance(ev["page_num"], int)
        ],
        "metadata": {
            "fixed_set": set_name,
            "origin": row["origin"],
            "answer_type": row["answer_type"],
            "evidences": evidences,
            "gold_answer_alt": row.get("answer2"),
        },
    }


def select_lofin(
    raw_dir: str | Path,
    size: int,
    seed: str = LOFIN_SEED,
    revision: str | None = LOFIN_REVISION,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pick the fixed LOFin set of `size` numeric questions.

    Returns the manifest (ids, document names and the rule; safe to commit) and the questions in
    `EvalSample` form (texts and answers; keep them out of git).
    """
    rows = load_lofin_numeric(raw_dir)
    groups = lofin_groups(rows)
    order = fixed_order(groups, seed)
    if not 0 < size <= len(order):
        raise ValueError(f"size must be between 1 and {len(order)}")
    chosen = order[:size]
    by_id = {row["qid"]: row for row in rows}
    name = f"lofin_numeric_{size}"
    group_of = {qid: group for group, ids in groups.items() for qid in ids}
    documents = sorted({str(ev["doc_name"]) for qid in chosen for ev in by_id[qid].get("evidences") or []})
    manifest = {
        "name": name,
        "dataset": "lofin",
        "size": size,
        "source": {
            "huggingface_dataset": "HYdsl/Open-domain_Financial_QA",
            "revision": revision,
            "files": {
                filename: {"sha256": file_sha256(Path(raw_dir) / filename)} for filename in LOFIN_FILES.values()
            },
        },
        "rule": {
            "seed": seed,
            "eligible": "numeric questions (table and text files) whose gold answer reads as a number",
            "excluded_origins": list(LOFIN_EXCLUDED_ORIGINS),
            "order": "vg_rag.eval.fixed_set.fixed_order; the set is the first `size` ids of that order",
            "eligible_per_group": {group: len(ids) for group, ids in sorted(groups.items())},
            "numeric_questions_read": len(rows),
        },
        "chosen_per_group": dict(sorted(Counter(group_of[qid] for qid in chosen).items())),
        "question_ids": chosen,
        "documents": documents,
    }
    samples = [lofin_eval_sample(by_id[qid], name) for qid in chosen]
    return manifest, samples


# --------------------------------------------------------------------------------------------
# Any dataset already in the team's eval format
# --------------------------------------------------------------------------------------------


def is_numeric_sample(sample: Mapping[str, Any]) -> bool:
    """Same test as the `--numeric-only` flag of the run scripts: the gold answer is a number."""
    from vg_rag.ingestion.loaders import _try_parse_numeric

    return sample.get("gold_numeric") is not None or _try_parse_numeric(sample.get("gold_answer")) is not None


def merge_eval_files(
    paths: Sequence[str | Path],
    name: str,
    numeric_only: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Join eval files (or extract numeric questions from a single eval file) into one fixed set, sorted by question id.

    With `numeric_only` the set holds exactly the questions the run scripts keep under
    `--numeric-only`. No sampling happens here: the set is every such question.
    """
    merged: dict[str, dict[str, Any]] = {}
    read_per_file: dict[str, int] = {}
    for path in paths:
        rows = read_jsonl(path)
        read_per_file[Path(path).name] = len(rows)
        for row in rows:
            sample_id = str(row["sample_id"])
            if sample_id in merged:
                raise ValueError(f"question {sample_id} appears in more than one input file")
            merged[sample_id] = row
    kept = [row for _, row in sorted(merged.items()) if not numeric_only or is_numeric_sample(row)]
    datasets = sorted({str(row.get("dataset") or "") for row in kept})
    manifest = {
        "name": name,
        "dataset": datasets[0] if len(datasets) == 1 else datasets,
        "size": len(kept),
        "source": {"eval_files": read_per_file},
        "rule": {
            "eligible": "every question of the input files" + (" whose gold answer is a number" if numeric_only else ""),
            "order": "sorted by question id; no sampling",
        },
        "question_ids": [str(row["sample_id"]) for row in kept],
    }
    return manifest, kept


def compare_with_manifest(manifest: Mapping[str, Any], sample_ids: Sequence[str]) -> dict[str, list[str]]:
    """Compare the question ids of a file (eval file or saved run) with a fixed set."""
    wanted = [str(qid) for qid in manifest["question_ids"]]
    seen = Counter(str(sample_id) for sample_id in sample_ids)
    return {
        "missing": [qid for qid in wanted if qid not in seen],
        "extra": sorted(set(seen) - set(wanted)),
        "repeated": sorted(qid for qid, count in seen.items() if count > 1),
    }
