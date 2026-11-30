from types import SimpleNamespace

import fitz

from core.config import settings
from service import pdf_parser


def _text_pdf(text: str) -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    return document.tobytes()


def test_auto_pdf_parser_skips_ocr_when_native_text_is_available(monkeypatch):
    monkeypatch.setattr(settings, "PDF_PARSER", "auto")

    def unexpected_ocr_load():
        raise AssertionError("Pix2Text should stay lazy for text-only pages")

    monkeypatch.setattr(pdf_parser, "_get_p2t", unexpected_ocr_load)

    pages = pdf_parser.parse_pdf(_text_pdf("Native PDF text"))

    assert pages[0][0] == 1
    assert pages[0][1].strip() == "Native PDF text"


def test_auto_ocr_heuristic_selects_pages_with_large_embedded_images():
    page = SimpleNamespace(
        rect=SimpleNamespace(width=100, height=100),
        get_image_info=lambda: [{"bbox": (0, 0, 40, 40)}],
        get_images=lambda full: [(1,)],
    )

    assert pdf_parser._page_needs_ocr(page, "Native text " * 30)


def test_auto_pdf_parser_uses_ocr_table_rows_without_dropping_native_text(monkeypatch):
    monkeypatch.setattr(settings, "PDF_PARSER", "auto")
    monkeypatch.setattr(pdf_parser, "_page_needs_ocr", lambda page, text: True)
    monkeypatch.setattr(pdf_parser, "_get_p2t", lambda: object())
    monkeypatch.setattr(
        pdf_parser,
        "_parse_pix2text_page",
        lambda page, p2t: "Таблица\nПоказатель | Значение\nМощность | 50 МВт",
    )

    pages = pdf_parser.parse_pdf(_text_pdf("Native paragraph"))

    assert pages[0][0] == 1
    assert "Native paragraph" in pages[0][1]
    assert "Показатель | Значение" in pages[0][1]
    assert "Мощность | 50 МВт" in pages[0][1]


def test_auto_pdf_parser_falls_back_to_native_text_when_pix2text_is_unavailable(monkeypatch):
    monkeypatch.setattr(settings, "PDF_PARSER", "auto")
    monkeypatch.setattr(pdf_parser, "_page_needs_ocr", lambda page, text: True)

    def unavailable_ocr():
        raise ImportError("Pix2Text is unavailable")

    monkeypatch.setattr(pdf_parser, "_get_p2t", unavailable_ocr)

    pages = pdf_parser.parse_pdf(_text_pdf("Native fallback text"))

    assert pages[0][0] == 1
    assert pages[0][1].strip() == "Native fallback text"
