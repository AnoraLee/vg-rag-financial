"""Prepare fixed public financial QA subsets and their retrieval corpora."""

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

from vg_rag.eval.fixed_set import write_jsonl
from vg_rag.schemas import ChunkMetadata, DocumentChunk, EvalSample

SOURCES = {
    "finqa": (
        "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/test.json",
        "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
    ),
    "tatqa": (
        "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_test_gold.json",
        "c4d08418359c1d76468dec420ee748a37f48c06b63cb8ec2766f19d5d314b597",
    ),
}


def load_source(dataset, offline):
    url, digest = SOURCES[dataset]
    path = Path(f"data/raw/{dataset}_test.json")
    if path.exists() or offline:
        raw = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=90) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{dataset} source differs from the benchmark version.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)

    return json.loads(raw)


def is_punctuation_only(text: str) -> bool:
    """Return True if text contains no alphanumeric characters (empty, whitespace, or punctuation only)."""
    return not any(ch.isalnum() for ch in text)


def build_finqa(rows):
    rows = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).digest())
    lofin = json.loads(Path("data/eval/fixed_sets/lofin_numeric_50.json").read_text())
    excluded_reports = set(lofin["documents"])
    pages = set()
    samples, chunks = [], []
    for row in rows:
        page = row["id"].rsplit("-", 1)[0]
        qa = row["qa"]
        answer = str(qa["answer"]).strip()
        number = re.fullmatch(r"([$]?)(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(%?)", answer)
        if page in pages or not number or not qa["gold_inds"]:
            continue
        # Skip inconsistent annotations. Compare the program result at the printed precision.
        displayed = number[2].replace(",", "")
        value = float(displayed)
        if not isinstance(qa["exe_ans"], (int, float)):
            continue
        executed = qa["exe_ans"] * (100 if number[3] else 1)
        decimals = len(displayed.partition(".")[2])
        if abs(executed - value) > 0.5 * 10**-decimals + 0.00051:
            continue

        ticker, year, filename = page.split("/")
        if f"{ticker}_{year}_10K" in excluded_reports:
            continue
        meta = ChunkMetadata(
            dataset="finqa",
            company=ticker,
            year=int(year),
            doc_id=page,
            page=int(Path(filename).stem.removeprefix("page_")),
        )
        prefix = f"{ticker} {year} annual report"
        evidence = {}
        row_chunks = []
        table = row["table"]
        for i, cells in enumerate(table):
            cid = f"{page}:table_{i}"
            evidence[f"table_{i}"] = cid
            lines = [table[0], cells] if i else [cells]
            text = "\n".join(" | ".join(line) for line in lines)
            row_chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    text=f"{prefix}\n{text}",
                    metadata=meta.model_copy(update={"is_table": True}),
                )
            )
        for i, sentence in enumerate(row["pre_text"] + row["post_text"]):
            if is_punctuation_only(sentence):
                continue
            cid = f"{page}:text_{i}"
            evidence[f"text_{i}"] = cid
            row_chunks.append(
                DocumentChunk(chunk_id=cid, text=f"{prefix}\n{sentence}", metadata=meta)
            )
        missing_evidence = [key for key in qa["gold_inds"] if key not in evidence]
        if missing_evidence:
            raise ValueError(
                f"FinQA sample {row['id']} has dangling gold evidence: "
                f"{', '.join(missing_evidence)}"
            )
        chunks.extend(row_chunks)
        samples.append(
            EvalSample(
                sample_id=row["id"],
                dataset="finqa",
                company=ticker,
                year=int(year),
                question=f"{prefix}. {qa['question']} Express percentage answers on a zero-to-one-hundred scale.",
                gold_answer=answer,
                gold_numeric=value,
                gold_unit="percent" if number[3] else None,
                gold_evidence_ids=[evidence[key] for key in qa["gold_inds"]],
            )
        )
        pages.add(page)
        if len(samples) == 100:
            break
    return samples, chunks


def build_tatqa(rows):
    candidates = [
        (q, context)
        for context in rows
        for q in context["questions"]
        if q["answer_type"] == "arithmetic"
        and isinstance(q["answer"], (float, int))
        and q.get("mappings")
    ]
    candidates.sort(key=lambda item: hashlib.sha256(item[0]["uid"].encode()).digest())
    contexts = set()
    samples, chunks = [], []
    for q, context in candidates:
        uid = context["table"]["uid"]
        if uid in contexts:
            continue
        # The original task supplies the context. Keep its identifier available to the retriever.
        label = f"Report excerpt {uid}"
        meta = ChunkMetadata(dataset="tatqa", doc_id=uid)
        paragraphs = {f"paragraph_{p['order']}": p["text"] for p in context["paragraphs"]}
        refs = {key for mapping in q["mappings"] for key in mapping}
        refs.update(f"paragraph_{n}" for n in q["rel_paragraphs"])
        if not refs or refs - {"table"} - paragraphs.keys():
            continue
        table = "\n".join(" | ".join(row) for row in context["table"]["table"])
        for key, content in {"table": table, **paragraphs}.items():
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{uid}:{key}",
                    text=f"{label}\n{content}",
                    metadata=meta.model_copy(update={"is_table": key == "table"}),
                )
            )
        scale = q["scale"]
        instruction = f" Give the result in {scale}." if scale else ""
        samples.append(
            EvalSample(
                sample_id=q["uid"],
                dataset="tatqa",
                question=f"{label}. {q['question']}{instruction}",
                gold_answer=str(q["answer"]),
                gold_numeric=q["answer"],
                gold_unit=scale or None,
                gold_evidence_ids=[f"{uid}:{key}" for key in sorted(refs)],
            )
        )
        contexts.add(uid)
        if len(samples) == 100:
            break
    return samples, chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("--offline", action="store_true", help="Require the cached source file.")
    args = parser.parse_args()
    dataset = args.dataset
    raw = load_source(dataset, args.offline)
    samples, chunks = build_finqa(raw) if dataset == "finqa" else build_tatqa(raw)
    name = f"{dataset}_test_100"
    if len({s.sample_id for s in samples}) != 100:
        raise ValueError(f"Expected 100 unique questions for {dataset}.")
    write_jsonl(f"data/eval/{name}.jsonl", (s.model_dump() for s in samples))
    write_jsonl(f"data/processed/{dataset}_chunks.jsonl", (c.model_dump() for c in chunks))
    url, digest = SOURCES[dataset]
    manifest = {
        "name": name,
        "dataset": dataset,
        "size": len(samples),
        "source": url,
        "sha256": digest,
        "question_ids": [s.sample_id for s in samples],
    }
    target = Path(f"data/eval/fixed_sets/{name}.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{name}: {len(samples)} questions, {len(chunks)} chunks")


if __name__ == "__main__":
    main()
