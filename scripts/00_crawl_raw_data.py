"""Bronze Layer: selectively crawl raw datasets from HuggingFace Hub with SHA-256 manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vg_rag.config import EnvSettings, load_config
from vg_rag.ingestion import (
    crawl_financebench,
    crawl_ocr_annual_financials,
    crawl_vietfintab,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crawl raw datasets from HuggingFace Hub into data/raw/<dataset>/."
    )
    parser.add_argument(
        "--dataset",
        choices=["financebench", "vietfintab", "ocr_annual_financials", "all"],
        default="financebench",
        help="Dataset(s) to crawl.",
    )
    parser.add_argument(
        "--tickers",
        nargs="*",
        default=None,
        help="Optional ticker filter (e.g. FPT VCB SSI) for vietfintab / ocr_annual_financials.",
    )
    parser.add_argument(
        "--years",
        nargs="*",
        type=int,
        default=None,
        help="Optional year filter (e.g. 2022 2023) for ocr_annual_financials.",
    )
    parser.add_argument(
        "--max-tables",
        type=int,
        default=200,
        help="Max annotated JSON tables to crawl for vietfintab (default: 200).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=50,
        help="Max extracted .txt reports to crawl for ocr_annual_financials (default: 50).",
    )
    parser.add_argument(
        "--include-images",
        action="store_true",
        help="Also download JPG/PNG images for vietfintab (adds several GB).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if already present locally.",
    )
    parser.add_argument("--base-config", default="configs/base.yaml")
    return parser.parse_args()


def _print_manifest(manifest_path: Path) -> None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    mb = data["total_bytes"] / (1024 * 1024)
    print(
        f"     Manifest: {manifest_path} | rev={data['revision'][:10]} | "
        f"files={data['file_count']} | size={mb:.2f} MB"
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(base_config_path=args.base_config)
    env = EnvSettings()
    token = env.HF_TOKEN or None

    if not token:
        print(
            "[WARN] HF_TOKEN is not set in `.env`. Crawling works unauthenticated "
            "with lower rate limits; add HF_TOKEN=hf_... to `.env` for faster downloads."
        )

    targets = (
        ["financebench", "vietfintab", "ocr_annual_financials"]
        if args.dataset == "all"
        else [args.dataset]
    )
    raw_dir = cfg.paths.raw_data

    for name in targets:
        print(f"[00] Crawling Bronze layer for '{name}' -> {raw_dir / name}")
        if name == "financebench":
            manifest = crawl_financebench(raw_dir=raw_dir, token=token, force=args.force)
        elif name == "vietfintab":
            manifest = crawl_vietfintab(
                raw_dir=raw_dir,
                token=token,
                tickers=args.tickers,
                max_tables=args.max_tables,
                include_images=args.include_images,
                force=args.force,
            )
        else:
            manifest = crawl_ocr_annual_financials(
                raw_dir=raw_dir,
                token=token,
                tickers=args.tickers,
                years=args.years,
                max_files=args.max_files,
                force=args.force,
            )
        _print_manifest(manifest)


if __name__ == "__main__":
    main()
