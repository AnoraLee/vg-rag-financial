"""Offline unit tests for the Medallion Data Engineering pipeline (cleaner, staging, profiler)."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from vg_rag.ingestion import (
    chunk_financial_text,
    clean_financial_text,
    deduplicate_documents,
    format_profile_markdown,
    html_tables_to_markdown,
    profile_dataset,
    reconstruct_vietfintab_table,
    split_eval_samples,
    stage_financebench_from_raw,
    stage_ocr_annual_financials_from_raw,
    stage_vietfintab_from_raw,
    validate_document,
)
from vg_rag.ingestion.crawler import _write_manifest
from vg_rag.schemas import EvalSample, StagedDocument


def test_manifest_accepts_downloaded_and_cached_paths(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = Path("data/raw/financebench")
    root.mkdir(parents=True)
    cached = root / "README.md"
    downloaded = (root / "financebench_merged.jsonl").absolute()
    for path in (cached, downloaded):
        path.write_text("sample", encoding="utf-8")

    manifest = _write_manifest(root, "financebench", "repo", "revision", {}, [cached, downloaded])
    entries = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    assert {entry["relative_path"] for entry in entries} == {cached.name, downloaded.name}


def test_clean_financial_text_repairs_pdf_and_ocr_noise() -> None:
    decomposed_vi = unicodedata.normalize("NFD", "Báo cáo tài chính hợp nhất")
    raw = (
        "\ufeffTable of Contents\n"
        "3M Company\n"
        "Consolidated Balance Shee t\n"
        "Consolidated Cash Flow s\n"
        "Net income\n$\n5,363\n"
        "Adjustments\n(\n370)\n"
        "Expense\n\n410\n\n334\n\n13\n\n380\n\n"
        "March 09 \\( ^{th} \\) 2023\n"
        f"{decomposed_vi}\n"
        "\n\nPage 58\n\n- 60 -\n\n"
        "The accompanying Notes to Consolidated Financial Statements are an integral part of this statement.\n"
    )
    cleaned = clean_financial_text(raw)
    assert "Balance Sheet" in cleaned
    assert "Cash Flows" in cleaned
    assert "$5,363" in cleaned
    assert "(370)" in cleaned
    # Standalone 1-3 digit table numbers MUST be preserved intact!
    for num in ("410", "334", "13", "380"):
        assert f"\n{num}\n" in cleaned
    assert "Page 58" not in cleaned
    assert "- 60 -" not in cleaned
    assert "^{th}" not in cleaned
    assert "Table of Contents" not in cleaned
    assert "integral part of this statement" not in cleaned
    assert unicodedata.normalize("NFC", "Báo cáo tài chính hợp nhất") in cleaned


def test_html_tables_to_markdown_with_colspan_and_prose() -> None:
    raw = (
        "Báo cáo kết quả kinh doanh hợp nhất\n"
        "<table>"
        "<tr><th>Chỉ tiêu</th><th colspan='2'>Năm 2023</th></tr>"
        "<tr><td>Doanh thu thuần</td><td>1.250.000</td><td>triệu đồng</td></tr>"
        "</table>\n"
        "Ghi chú: Đã kiểm toán."
    )
    out = html_tables_to_markdown(raw)
    assert "| Chỉ tiêu | Năm 2023 |  |" in out
    assert "| --- | --- | --- |" in out
    assert "| Doanh thu thuần | 1.250.000 | triệu đồng |" in out
    assert "Báo cáo kết quả kinh doanh hợp nhất" in out
    assert "Ghi chú: Đã kiểm toán." in out


def test_reconstruct_vietfintab_table_with_xml_and_fallback(tmp_path: Path) -> None:
    json_path = tmp_path / "fpt_2023_t1.json"
    xml_path = tmp_path / "fpt_2023_t1.xml"

    tokens = [
        {"text": "Chỉ tiêu", "bbox": [10, 10, 90, 30]},
        {"text": "2023", "bbox": [120, 10, 180, 30]},
        {"text": "Doanh", "bbox": [10, 45, 50, 65]},
        {"text": "thu", "bbox": [55, 45, 90, 65]},
        {"text": "52.618", "bbox": [120, 45, 180, 65]},
    ]
    json_path.write_text(json.dumps({"words": tokens}, ensure_ascii=False), encoding="utf-8")

    xml_path.write_text(
        """<annotation>
          <object><name>table row</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>200</xmax><ymax>35</ymax></bndbox></object>
          <object><name>table row</name><bndbox><xmin>0</xmin><ymin>40</ymin><xmax>200</xmax><ymax>75</ymax></bndbox></object>
          <object><name>table column</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>105</xmax><ymax>75</ymax></bndbox></object>
          <object><name>table column</name><bndbox><xmin>110</xmin><ymin>0</ymin><xmax>200</xmax><ymax>75</ymax></bndbox></object>
        </annotation>""",
        encoding="utf-8",
    )

    md_xml = reconstruct_vietfintab_table(json_path, xml_path=xml_path)
    assert "| Chỉ tiêu | 2023 |" in md_xml
    assert "| Doanh thu | 52.618 |" in md_xml

    md_fallback = reconstruct_vietfintab_table(json_path, xml_path=None)
    assert "| Chỉ tiêu | 2023 |" in md_fallback
    assert "52.618" in md_fallback


def test_validate_and_deduplicate_documents() -> None:
    short_doc = StagedDocument(doc_id="d_short", dataset="financebench", text="too short")
    assert any("too_short" in r for r in validate_document(short_doc))

    garbage_doc = StagedDocument(doc_id="d_bad", dataset="ocr", text="\ufffd" * 40)
    assert any("high_garbage_ratio" in r for r in validate_document(garbage_doc))

    d1 = StagedDocument(
        doc_id="d1",
        dataset="financebench",
        company="3M",
        year=2022,
        text="Consolidated revenue in FY2022 was 34,229 million USD across all segments.",
    )
    d2 = StagedDocument(
        doc_id="d2",
        dataset="financebench",
        company="3M",
        year=2022,
        text="Consolidated   revenue in FY2022 was 34,229 million USD across all segments.",
    )
    unique, dup_count = deduplicate_documents([d1, d2])
    assert len(unique) == 1
    assert dup_count == 1
    assert unique[0].doc_id == "d1"


def test_stage_all_three_datasets_and_profile_and_split(tmp_path: Path) -> None:
    # 1. FinanceBench Bronze fixture (1 valid, 1 duplicate, 1 too short)
    fb_dir = tmp_path / "financebench"
    fb_dir.mkdir(parents=True)
    fb_rows = [
        {
            "financebench_id": "fb1",
            "company": "3M",
            "doc_name": "3M_2018_10K",
            "question": "What is FY2018 CapEx?",
            "answer": "$1577.00",
            "question_type": "metrics-generated",
            "evidence": [{"evidence_text": "3M FY2018 Consolidated Cash Flow s: Purchases of PP&E $\n1,577 million USD."}],
        },
        {
            "financebench_id": "fb2",
            "company": "3M",
            "doc_name": "3M_2018_10K",
            "question": "Duplicate?",
            "answer": "$1577.00",
            "question_type": "metrics-generated",
            "evidence": [{"evidence_text": "3M FY2018 Consolidated Cash Flow s: Purchases of PP&E $\n1,577 million USD."}],
        },
        {
            "financebench_id": "fb3",
            "company": "3M",
            "doc_name": "3M_2018_10K",
            "question": "Empty?",
            "answer": "N/A",
            "evidence": [{"evidence_text": "short"}],
        },
    ]
    (fb_dir / "financebench_merged.jsonl").write_text(
        "\n".join(json.dumps(r) for r in fb_rows),
        encoding="utf-8",
    )

    fb_docs, fb_samples, fb_quar, fb_dups = stage_financebench_from_raw(tmp_path)
    assert len(fb_docs) == 1
    assert fb_dups == 1
    assert len(fb_quar) == 1
    assert "$1,577" in fb_docs[0].text
    assert fb_docs[0].section == "cash_flow"
    assert fb_samples[0].gold_numeric == pytest.approx(1577.0)

    # 2. VietFinTab Bronze fixture
    vft_dir = tmp_path / "vietfintab" / "FPT"
    vft_dir.mkdir(parents=True)
    (vft_dir / "fpt_2023_q4.json").write_text(
        json.dumps(
            [
                {"text": "Chỉ tiêu tài chính", "bbox": [10, 10, 120, 30]},
                {"text": "Năm 2023", "bbox": [130, 10, 200, 30]},
                {"text": "Doanh thu thuần", "bbox": [10, 40, 120, 60]},
                {"text": "52.618 tỷ đồng", "bbox": [130, 40, 220, 60]},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    vft_docs, _, vft_quar, vft_dups = stage_vietfintab_from_raw(tmp_path)
    assert len(vft_docs) == 1
    assert vft_quar == []
    assert vft_dups == 0
    assert vft_docs[0].company == "FPT"
    assert vft_docs[0].number_locale == "vi_VN"
    assert vft_docs[0].is_table is True

    # 3. OCR Annual Financials Bronze fixture
    ocr_dir = tmp_path / "ocr_annual_financials" / "VCB" / "2023" / "VCB_BCTC_2023"
    ocr_dir.mkdir(parents=True)
    (ocr_dir / "VCB_BCTC_2023_extracted.txt").write_text(
        "Báo cáo tài chính hợp nhất năm 2023 (triệu đồng)\n"
        "<table><tr><th>Khoản mục</th><th>Số tiền</th></tr>"
        "<tr><td>Tổng tài sản</td><td>1.839.613.000</td></tr></table>",
        encoding="utf-8",
    )
    ocr_docs, _, ocr_quar, _ = stage_ocr_annual_financials_from_raw(tmp_path)
    assert len(ocr_docs) == 1
    assert ocr_quar == []
    assert ocr_docs[0].company == "VCB"
    assert ocr_docs[0].year == 2023
    assert "| Tổng tài sản | 1.839.613.000 |" in ocr_docs[0].text

    # 4. Profiler & deterministic stratified split
    chunks = chunk_financial_text(fb_docs[0].text, fb_docs[0].doc_id)
    profile = profile_dataset("financebench", 3, fb_docs, chunks, fb_samples, fb_quar, fb_dups)
    md = format_profile_markdown(profile)
    assert "Data Quality & Profiling Report" in md
    assert profile["duplicates_removed"] == 1

    many_samples = [
        EvalSample(
            sample_id=f"s{i}",
            dataset="financebench",
            question=f"Q{i}",
            gold_answer=str(i),
            gold_numeric=float(i),
            metadata={"question_type": "numeric" if i % 2 == 0 else "text"},
        )
        for i in range(10)
    ]
    dev1, test1 = split_eval_samples(many_samples, dev_ratio=0.3, seed=42)
    dev2, test2 = split_eval_samples(many_samples, dev_ratio=0.3, seed=42)
    assert [s.sample_id for s in dev1] == [s.sample_id for s in dev2]
    assert [s.sample_id for s in test1] == [s.sample_id for s in test2]
    assert len(dev1) + len(test1) == 10
    # Deduplicated FinanceBench sample should point to the canonical kept doc_id
    assert fb_samples[1].metadata["doc_id"] == fb_docs[0].doc_id


def test_vietfintab_real_ocr_key_and_multiline_header_order(tmp_path: Path) -> None:
    json_path = tmp_path / "EVF_CN_2023_21.json"
    xml_path = tmp_path / "EVF_CN_2023_21.xml"

    data = {
        "ocr": [
            {"text": "Quyền sử", "bbox": [392, 11, 514, 41]},
            {"text": "dụng đất vô", "bbox": [366, 42, 514, 75]},
            {"text": "thời hạn", "bbox": [409, 76, 514, 106]},
            {"text": "triệu đồng", "bbox": [384, 103, 516, 141]},
            {"text": "Tổng cộng", "bbox": [600, 69, 740, 111]},
            {"text": "triệu đồng", "bbox": [600, 103, 740, 143]},
            {"text": "1.250", "bbox": [390, 150, 510, 185]},
            {"text": "1.250", "bbox": [610, 150, 730, 185]},
        ]
    }
    json_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    xml_path.write_text(
        """<annotation>
          <object><name>table row</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>800</xmax><ymax>145</ymax></bndbox></object>
          <object><name>table row</name><bndbox><xmin>0</xmin><ymin>146</ymin><xmax>800</xmax><ymax>200</ymax></bndbox></object>
          <object><name>table column</name><bndbox><xmin>350</xmin><ymin>0</ymin><xmax>550</xmax><ymax>200</ymax></bndbox></object>
          <object><name>table column</name><bndbox><xmin>560</xmin><ymin>0</ymin><xmax>780</xmax><ymax>200</ymax></bndbox></object>
        </annotation>""",
        encoding="utf-8",
    )

    md = reconstruct_vietfintab_table(json_path, xml_path=xml_path)
    assert "| Quyền sử dụng đất vô thời hạn triệu đồng | Tổng cộng triệu đồng |" in md
    assert "| 1.250 | 1.250 |" in md


def test_ocr_annual_financials_congtyme_scope_year_and_page_marker(tmp_path: Path) -> None:
    report_dir = tmp_path / "ocr_annual_financials" / "FPT" / "2022" / "FPT_Baocaotaichinh_2022_Kiemtoan_Congtyme"
    report_dir.mkdir(parents=True)
    (report_dir / "FPT_Baocaotaichinh_2022_Kiemtoan_Congtyme_extracted.txt").write_text(
        "===== PAGE 1 =====\n"
        "Hà Nội, ngày 09 tháng 03 năm 2023\n"
        "Báo cáo tài chính công ty mẹ năm 2022 và Báo cáo tài chính hợp nhất năm 2022\n"
        "Tổng doanh thu đạt 44.010 tỷ đồng.\n",
        encoding="utf-8",
    )
    docs, _, quarantined, _ = stage_ocr_annual_financials_from_raw(tmp_path)
    assert len(docs) == 1
    assert quarantined == []
    assert docs[0].year == 2022
    assert docs[0].period == "FY2022"
    assert docs[0].scope == "separate"

    chunks = chunk_financial_text(docs[0].text, docs[0].doc_id)
    assert chunks[0].metadata.page == 1


def test_vietnamese_form_code_and_ty_unit_regressions() -> None:
    from vg_rag.ingestion import extract_metadata_from_text

    notes_text = (
        "===== PAGE 17 =====\n"
        "Mẫu số B 09 - DN\n"
        "THUYẾT MINH BÁO CÁO TÀI CHÍNH RIÊNG\n"
        "Tỷ lệ sở hữu 100%, áp dụng tỷ giá hối đoái khi quy đổi lưu chuyển tiền tệ."
    )
    meta = extract_metadata_from_text(notes_text)
    assert meta.section == "notes"
    assert meta.unit == "percent"
    assert meta.page == 17

    ty_gia_only = "Chênh lệch tỷ giá hối đoái và tỷ trọng chi phí trong kỳ."
    assert extract_metadata_from_text(ty_gia_only).unit is None

    ocr_typo = "Chênh lệch lỗ tỷ giả hối đoái đã và chưa thực hiện."
    assert extract_metadata_from_text(ocr_typo).unit is None
    assert extract_metadata_from_text("Doanh thu đạt 44.010 tỷ đồng.").unit == "billions"
    assert extract_metadata_from_text("Lợi nhuận sau thuế 52 tỷ.").unit == "billions"


def test_ocr_drops_admin_boilerplate_pages_and_keeps_financial_statements(tmp_path: Path) -> None:
    report_dir = tmp_path / "ocr_annual_financials" / "FPT" / "2022" / "FPT_Baocaotaichinh_2022_Kiemtoan_Hopnhat"
    report_dir.mkdir(parents=True)
    (report_dir / "FPT_Baocaotaichinh_2022_Kiemtoan_Hopnhat_extracted.txt").write_text(
        "===== PAGE 1 =====\n"
        "CÔNG BỐ THÔNG TIN ĐỊNH KÝ\n"
        "Kính gửi Ủy ban Chứng khoán Nhà nước.\n\n"
        "===== PAGE 2 =====\n"
        "Chúng tôi xin cam kết các thông tin công bố trên đây là đúng sự thật.\n\n"
        "===== PAGE 7 =====\n"
        "BÁO CÁO KIỂM TOÁN ĐỘC LẬP\n"
        "Trách nhiệm của Kiểm toán viên là kiểm toán bảng cân đối kế toán riêng và lưu chuyển tiền tệ.\n\n"
        "===== PAGE 9 =====\n"
        "Mẫu số B 01 - DN\n"
        "BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT\n"
        "Tổng cộng tài sản: 51.650.000 triệu đồng.\n",
        encoding="utf-8",
    )
    docs, _, quarantined, _ = stage_ocr_annual_financials_from_raw(tmp_path)
    assert len(docs) == 1
    assert quarantined == []
    assert "CÔNG BỐ THÔNG TIN" not in docs[0].text
    assert "cam kết các thông tin công bố" not in docs[0].text
    assert "Trách nhiệm của Kiểm toán viên" not in docs[0].text
    assert "BẢNG CÂN ĐỐI KẾ TOÁN HỢP NHẤT" in docs[0].text
    assert docs[0].scope == "consolidated"


def test_financebench_10q_period_detection(tmp_path: Path) -> None:
    fb_dir = tmp_path / "financebench"
    fb_dir.mkdir(parents=True)
    row = {
        "financebench_id": "fb_q2",
        "company": "3M",
        "doc_name": "3M_2023Q2_10Q",
        "question": "What is Q2 2023 total assets?",
        "answer": "$48,880 million",
        "evidence": [{"evidence_text": "3M Consolidated Balance Sheet June 30, 2023 Total assets $48,880 million."}],
    }
    (fb_dir / "financebench_merged.jsonl").write_text(json.dumps(row), encoding="utf-8")
    docs, _, _, _ = stage_financebench_from_raw(tmp_path)
    assert len(docs) == 1
    assert docs[0].period == "Q2 2023"
    assert docs[0].year == 2023




def test_stage_ocr_uses_only_current_manifest(tmp_path: Path) -> None:
    root = tmp_path / "ocr_annual_financials"
    folder = root / "VCB" / "2023"
    folder.mkdir(parents=True)
    current = folder / "report.txt"
    current.write_text("Báo cáo tài chính hợp nhất năm 2023. " * 10, encoding="utf-8")
    (folder / "older.txt").write_text("Old report. " * 30, encoding="utf-8")
    _write_manifest(root, "ocr_annual_financials", "test", "abc", {}, [current])
    docs, _, rejected, duplicates = stage_ocr_annual_financials_from_raw(tmp_path)
    assert len(docs) == 1 and not rejected and duplicates == 0
    current.unlink()
    with pytest.raises(FileNotFoundError, match="report.txt"):
        stage_ocr_annual_financials_from_raw(tmp_path)


@pytest.mark.parametrize(("answer", "expected"), [(".5", 0.5), ("(.25)", -0.25), ("(12", None), ("12)", None)])
def test_numeric_gold_decimal_and_parentheses(answer, expected):
    from vg_rag.ingestion.loaders import _try_parse_numeric

    assert _try_parse_numeric(answer) == expected


def test_download_pins_listing_and_files_to_same_revision(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import huggingface_hub

    from vg_rag.ingestion.crawler import FINANCEBENCH_REPO, crawl_financebench

    root = tmp_path / "financebench"
    root.mkdir()
    local = root / "financebench_merged.jsonl"
    local.write_text("old")
    api = Mock()
    api.dataset_info.return_value.sha = "pinned"
    api.list_repo_files.return_value = [local.name]
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda **kwargs: api)

    def download(**kwargs):
        assert kwargs["revision"] == "pinned"
        local.write_text("current")
        return str(local)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    manifest = json.loads(crawl_financebench(raw_dir=tmp_path).read_bytes())
    api.list_repo_files.assert_called_once_with(FINANCEBENCH_REPO, repo_type="dataset", revision="pinned")
    assert manifest["revision"] == "pinned" and local.read_text() == "current"


def test_vietfintab_filters_before_limit_and_includes_matching_xml(tmp_path, monkeypatch):
    from vg_rag.ingestion import crawler

    files = ["contents/EVF_CN_2023_21.json", "contents/FPT_CN_2023_01.json",
             "annotations/FPT_CN_2023_01.xml", "README.md"]
    monkeypatch.setattr(crawler, "_repo_files", lambda *args: ("rev", files))
    downloaded = []

    def download(files, dest_dir, **kwargs):
        for name in files:
            path = dest_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("sample")
            downloaded.append(path)
        return downloaded

    monkeypatch.setattr(crawler, "_download_repo_files", download)
    manifest = crawler.crawl_vietfintab(tmp_path, tickers=["fpt"], max_tables=1)
    paths = {f["relative_path"] for f in json.loads(manifest.read_bytes())["files"]}
    assert paths == set(files[1:])
