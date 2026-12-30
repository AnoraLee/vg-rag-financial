"""Bronze-layer selective, authenticated HuggingFace Hub crawler with SHA-256 manifests."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tqdm import tqdm

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

FINANCEBENCH_REPO = "PatronusAI/financebench"
VIETFINTAB_REPO = "VietFinTabGroup/VietFinTab"
OCR_ANNUAL_REPO = "vduydong/ocr_annual_financials"


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _write_manifest(
    dest_dir: Path,
    dataset: str,
    repo_id: str,
    revision: str,
    filters: dict[str, Any],
    downloaded_files: list[Path],
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    manifest_root = dest_dir.absolute()
    entries: list[dict[str, Any]] = []
    total_bytes = 0
    for fpath in sorted(downloaded_files):
        if not fpath.is_file():
            continue
        size = fpath.stat().st_size
        total_bytes += size
        rel = fpath.absolute().relative_to(manifest_root).as_posix()
        entries.append(
            {
                "relative_path": rel,
                "size_bytes": size,
                "sha256": _sha256_file(fpath),
            }
        )

    manifest = {
        "dataset": dataset,
        "repo_id": repo_id,
        "revision": revision,
        "crawled_at_utc": datetime.now(timezone.utc).isoformat(),
        "filters": filters,
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "files": entries,
    }
    manifest_path = dest_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def _download_repo_files(
    repo_id: str,
    files: list[str],
    dest_dir: Path,
    token: str | None = None,
    force: bool = False,
) -> tuple[str, list[Path]]:
    from huggingface_hub import HfApi, hf_hub_download

    clean_token = token or None
    api = HfApi(token=clean_token)
    info = api.dataset_info(repo_id)
    revision = str(getattr(info, "sha", "") or "main")

    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    for rel_path in tqdm(files, desc=f"Downloading {repo_id}"):
        local_target = dest_dir / rel_path
        if not force and local_target.is_file() and local_target.stat().st_size > 0:
            downloaded.append(local_target)
            continue

        result_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=rel_path,
            revision=revision,
            local_dir=str(dest_dir),
            token=clean_token,
            force_download=force,
        )
        downloaded.append(Path(result_path))

    return revision, downloaded


def _extract_ticker_from_parts(parts: tuple[str, ...], known_tickers: set[str]) -> str | None:
    for part in parts:
        upper = part.upper()
        if upper in known_tickers:
            return upper
    return None


def crawl_financebench(
    raw_dir: str | Path = "data/raw",
    token: str | None = None,
    force: bool = False,
) -> Path:
    """Download `PatronusAI/financebench` raw JSONL + README and write manifest."""
    from huggingface_hub import HfApi

    api = HfApi(token=token or None)
    all_files = api.list_repo_files(FINANCEBENCH_REPO, repo_type="dataset")
    selected = sorted(
        f for f in all_files if f.endswith("financebench_merged.jsonl") or f.lower() == "readme.md"
    )
    if not selected:
        selected = sorted(f for f in all_files if f.endswith((".jsonl", ".json", ".parquet")))

    dest_dir = Path(raw_dir) / "financebench"
    revision, downloaded = _download_repo_files(
        repo_id=FINANCEBENCH_REPO,
        files=selected,
        dest_dir=dest_dir,
        token=token,
        force=force,
    )
    return _write_manifest(
        dest_dir=dest_dir,
        dataset="financebench",
        repo_id=FINANCEBENCH_REPO,
        revision=revision,
        filters={},
        downloaded_files=downloaded,
    )


def crawl_vietfintab(
    raw_dir: str | Path = "data/raw",
    token: str | None = None,
    tickers: list[str] | None = None,
    max_tables: int | None = 200,
    include_images: bool = False,
    force: bool = False,
) -> Path:
    """Selectively crawl `VietFinTabGroup/VietFinTab` annotations (skipping large JPGs by default)."""
    from huggingface_hub import HfApi

    api = HfApi(token=token or None)
    all_files = sorted(api.list_repo_files(VIETFINTAB_REPO, repo_type="dataset"))
    ticker_filter = {t.upper() for t in tickers} if tickers else None

    metadata_files = [
        f for f in all_files if f.lower().endswith("metadata.jsonl") or f.lower() == "readme.md"
    ]

    # Index XML and image files by stem so we can fetch matched pairs cleanly.
    xml_by_stem: dict[str, str] = {}
    img_by_stem: dict[str, str] = {}
    json_candidates: list[str] = []

    for f in all_files:
        p = Path(f)
        suffix = p.suffix.lower()
        stem_key = p.stem.lower()
        if suffix == ".xml":
            xml_by_stem[stem_key] = f
        elif suffix in (".jpg", ".jpeg", ".png"):
            img_by_stem[stem_key] = f
        elif suffix == ".json":
            if ticker_filter and not _extract_ticker_from_parts(p.parts, ticker_filter):
                continue
            json_candidates.append(f)

    json_candidates.sort()
    if max_tables is not None:
        json_candidates = json_candidates[:max_tables]

    selected_set = set(metadata_files)
    for jf in json_candidates:
        selected_set.add(jf)
        stem_key = Path(jf).stem.lower()
        if stem_key in xml_by_stem:
            selected_set.add(xml_by_stem[stem_key])
        if include_images and stem_key in img_by_stem:
            selected_set.add(img_by_stem[stem_key])

    selected = sorted(selected_set)
    dest_dir = Path(raw_dir) / "vietfintab"
    revision, downloaded = _download_repo_files(
        repo_id=VIETFINTAB_REPO,
        files=selected,
        dest_dir=dest_dir,
        token=token,
        force=force,
    )
    return _write_manifest(
        dest_dir=dest_dir,
        dataset="vietfintab",
        repo_id=VIETFINTAB_REPO,
        revision=revision,
        filters={
            "tickers": sorted(ticker_filter) if ticker_filter else None,
            "max_tables": max_tables,
            "include_images": include_images,
        },
        downloaded_files=downloaded,
    )


def crawl_ocr_annual_financials(
    raw_dir: str | Path = "data/raw",
    token: str | None = None,
    tickers: list[str] | None = None,
    years: list[int] | None = None,
    max_files: int | None = 50,
    force: bool = False,
) -> Path:
    """Selectively crawl `[Ticker]/[Year]/[Report]/[Report]_extracted.txt` from `vduydong/ocr_annual_financials`."""
    from huggingface_hub import HfApi

    api = HfApi(token=token or None)
    all_files = sorted(api.list_repo_files(OCR_ANNUAL_REPO, repo_type="dataset"))
    ticker_filter = {t.upper() for t in tickers} if tickers else None
    year_filter = set(years) if years else None

    readme_files = [f for f in all_files if f.lower() == "readme.md"]
    txt_candidates: list[str] = []

    for f in all_files:
        if not f.lower().endswith(".txt"):
            continue
        parts = Path(f).parts
        # Expected structure: [Ticker]/[Year]/[Report_Name]/[Report_Name]_extracted.txt
        file_ticker = parts[0].upper() if len(parts) >= 2 else ""
        file_year: int | None = None
        if len(parts) >= 3 and parts[1].isdigit() and len(parts[1]) == 4:
            file_year = int(parts[1])

        if ticker_filter and file_ticker not in ticker_filter:
            continue
        if year_filter and (file_year is None or file_year not in year_filter):
            continue
        txt_candidates.append(f)

    txt_candidates.sort()
    if max_files is not None:
        txt_candidates = txt_candidates[:max_files]

    selected = sorted(set(readme_files) | set(txt_candidates))
    dest_dir = Path(raw_dir) / "ocr_annual_financials"
    revision, downloaded = _download_repo_files(
        repo_id=OCR_ANNUAL_REPO,
        files=selected,
        dest_dir=dest_dir,
        token=token,
        force=force,
    )
    return _write_manifest(
        dest_dir=dest_dir,
        dataset="ocr_annual_financials",
        repo_id=OCR_ANNUAL_REPO,
        revision=revision,
        filters={
            "tickers": sorted(ticker_filter) if ticker_filter else None,
            "years": sorted(year_filter) if year_filter else None,
            "max_files": max_files,
        },
        downloaded_files=downloaded,
    )
