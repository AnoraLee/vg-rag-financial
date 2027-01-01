"""Build or check a fixed question set, so every report runs on the same questions.

    # LOFin: the first 50 questions of the fixed order (needs the question files in data/raw/lofin/hf)
    python scripts/12_make_fixed_set.py lofin --size 50

    # FinanceBench: every numeric question of dev and test in one file
    python scripts/12_make_fixed_set.py merge --name financebench_numeric \
        --inputs data/eval/financebench_dev.jsonl data/eval/financebench_test.jsonl

    # Before reporting: does a saved run cover exactly the fixed set?
    python scripts/12_make_fixed_set.py check --manifest data/eval/fixed_sets/lofin_numeric_50.json \
        --file outputs/runs/lofin50_vg_rag.jsonl

Each build writes two files:
  data/eval/fixed_sets/<name>.json   ids, document names and the rule. This file is committed.
  data/eval/<name>.jsonl             the questions in the team's eval format. Git-ignored.
Run a method on the set with `--eval-file data/eval/<name>.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vg_rag.eval.fixed_set import (  # noqa: E402
    LOFIN_REVISION,
    LOFIN_SEED,
    compare_with_manifest,
    merge_eval_files,
    read_jsonl,
    select_lofin,
    write_jsonl,
)


def _write_outputs(manifest: dict, samples: list[dict], out_dir: Path, manifest_dir: Path) -> None:
    from vg_rag.schemas import EvalSample

    for sample in samples:
        EvalSample.model_validate(sample)  # fail here, not in the middle of a long run
    manifest_path = manifest_dir / f"{manifest['name']}.json"
    eval_path = out_dir / f"{manifest['name']}.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    write_jsonl(eval_path, samples)
    print(f"{manifest['name']}: {manifest['size']} questions")
    if "chosen_per_group" in manifest:
        print("  per group:", manifest["chosen_per_group"])
    if "documents" in manifest:
        print(f"  documents needed: {len(manifest['documents'])}")
    print(f"  ids  -> {manifest_path}")
    print(f"  eval -> {eval_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_lofin = sub.add_parser("lofin", help="Pick the fixed LOFin set of numeric questions.")
    p_lofin.add_argument("--raw-dir", default=str(ROOT / "data" / "raw" / "lofin" / "hf"))
    p_lofin.add_argument("--size", type=int, default=50)
    p_lofin.add_argument("--seed", default=LOFIN_SEED)
    p_lofin.add_argument("--revision", default=LOFIN_REVISION, help="Commit of the Hugging Face dataset the files came from.")

    p_merge = sub.add_parser("merge", help="Join eval files into one fixed set (no sampling).")
    p_merge.add_argument("--inputs", nargs="+", required=True)
    p_merge.add_argument("--name", required=True)
    p_merge.add_argument("--all-questions", action="store_true", help="Keep non-numeric questions too.")

    p_check = sub.add_parser("check", help="Compare the question ids of a file with a fixed set.")
    p_check.add_argument("--manifest", required=True)
    p_check.add_argument("--file", required=True, help="An eval file or a saved run (JSONL with sample_id).")

    for p in (p_lofin, p_merge):
        p.add_argument("--out-dir", default=str(ROOT / "data" / "eval"))
        p.add_argument("--manifest-dir", default=str(ROOT / "data" / "eval" / "fixed_sets"))

    args = parser.parse_args()
    if args.command == "lofin":
        manifest, samples = select_lofin(args.raw_dir, args.size, seed=args.seed, revision=args.revision)
        _write_outputs(manifest, samples, Path(args.out_dir), Path(args.manifest_dir))
        return 0
    if args.command == "merge":
        manifest, samples = merge_eval_files(args.inputs, args.name, numeric_only=not args.all_questions)
        _write_outputs(manifest, samples, Path(args.out_dir), Path(args.manifest_dir))
        return 0

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    diff = compare_with_manifest(manifest, [row.get("sample_id", "") for row in read_jsonl(args.file)])
    problems = {kind: ids for kind, ids in diff.items() if ids}
    if not problems:
        print(f"OK: {args.file} holds exactly the {manifest['size']} questions of {manifest['name']}.")
        return 0
    for kind, ids in problems.items():
        print(f"{kind}: {len(ids)} -> {ids[:10]}{' ...' if len(ids) > 10 else ''}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
