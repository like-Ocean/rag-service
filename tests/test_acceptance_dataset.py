import json
import re
import unicodedata
from pathlib import Path

from core.config import settings
from service.pdf_parser import parse_pdf


def _normalize_pdf_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\s+(?=\w)", "", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def test_validation_set_contains_fifteen_complete_gold_questions(monkeypatch):
    project_root = Path(__file__).resolve().parents[1]
    qa_path = project_root / "data" / "validation set" / "qa_acceptance.jsonl"
    rows = [json.loads(line) for line in qa_path.read_text(encoding="utf-8").splitlines() if line]
    page_cache: dict[str, dict[int, str]] = {}
    monkeypatch.setattr(settings, "PDF_PARSER", "pymupdf")

    assert len(rows) == 15
    assert len({row["id"] for row in rows}) == 15
    for row in rows:
        assert row["question"]
        assert row["gold_doc"]
        assert row["gold_pages"]
        assert row["expected_answer"]
        assert row["required_facts"]
        assert row["evidence_quote"]
        doc_path = qa_path.parent / row["gold_doc"]
        assert doc_path.is_file()
        if row["gold_doc"] not in page_cache:
            page_cache[row["gold_doc"]] = dict(parse_pdf(doc_path.read_bytes()))

        gold_text = " ".join(
            page_cache[row["gold_doc"]][page] for page in row["gold_pages"]
        )
        normalized_page = _normalize_pdf_text(gold_text)
        assert _normalize_pdf_text(row["evidence_quote"]) in normalized_page, row["id"]
        assert all(
            _normalize_pdf_text(fact) in normalized_page for fact in row["required_facts"]
        ), row["id"]
