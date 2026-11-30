import logging

import fitz

from core.config import settings

logger = logging.getLogger(__name__)

_p2t = None


def _parse_pymupdf(pdf_bytes: bytes) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for i, page in enumerate(doc, start=1):
            pages.append((i, page.get_text() or ""))
    return pages


def _get_p2t():
    global _p2t
    if _p2t is None:
        from pix2text import Pix2Text

        _p2t = Pix2Text()
    return _p2t


def _element_to_md(el: dict) -> str:
    kind = str(el.get("type", "text")).lower()
    if "formula" in kind:
        latex = el.get("latex") or el.get("text") or ""
        return f"$${latex}$$" if latex.strip() else ""
    for key in ("markdown", "text", "latex"):
        val = el.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _parse_pix2text_page(page, p2t) -> str:
    import numpy as np

    pix = page.get_pixmap(dpi=200, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:  # RGBA -> RGB
        img = img[:, :, :3]
    elif pix.n == 1:  # grayscale -> RGB
        img = np.repeat(img, 3, axis=2)
    elements = p2t.recognize_page(img) or []
    return "\n\n".join(filter(None, (_element_to_md(el) for el in elements)))


def _parse_pix2text(pdf_bytes: bytes) -> list[tuple[int, str]]:
    p2t = _get_p2t()
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return [
            (page_number, _parse_pix2text_page(page, p2t))
            for page_number, page in enumerate(doc, start=1)
        ]


def _image_coverage(page) -> float:
    page_area = page.rect.width * page.rect.height
    if not page_area:
        return 0.0
    try:
        image_info = page.get_image_info()
    except (AttributeError, RuntimeError, ValueError):
        image_info = []
    image_area = sum(
        max(0.0, info["bbox"][2] - info["bbox"][0])
        * max(0.0, info["bbox"][3] - info["bbox"][1])
        for info in image_info
        if info.get("bbox")
    )
    return min(1.0, image_area / page_area)


def _page_needs_ocr(page, native_text: str) -> bool:
    try:
        has_images = bool(page.get_image_info()) or bool(page.get_images(full=True))
    except (AttributeError, RuntimeError, ValueError):
        has_images = bool(page.get_images(full=True))
    if not has_images:
        return False
    return len(native_text.strip()) < 120 or _image_coverage(page) >= 0.10


def _prefer_ocr_text(native_text: str, ocr_text: str) -> str:
    native_text = native_text.strip()
    ocr_text = ocr_text.strip()
    if not ocr_text:
        return native_text
    if not native_text:
        return ocr_text

    # Keep native text as the source of truth, but retain OCR-detected table rows
    # when the PDF's raster table was not represented in the text layer.
    ocr_table_rows = [line.strip() for line in ocr_text.splitlines() if "|" in line]
    if ocr_table_rows and "|" not in native_text:
        return f"{native_text}\n\n" + "\n".join(ocr_table_rows)

    if len(native_text) < 120 and len(ocr_text) > len(native_text):
        return ocr_text

    # OCR can recover a scan or substantial text embedded in a figure. Prefer it
    # only when it yields materially more text than the native layer.
    if len(ocr_text) >= max(160, int(len(native_text) * 1.2)):
        return ocr_text
    return native_text


def _parse_auto(pdf_bytes: bytes) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    p2t = None
    ocr_load_attempted = False
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page_number, page in enumerate(doc, start=1):
            native_text = page.get_text() or ""
            text = native_text
            if _page_needs_ocr(page, native_text):
                if not ocr_load_attempted:
                    ocr_load_attempted = True
                    try:
                        p2t = _get_p2t()
                    except ImportError:
                        logger.warning("Pix2Text is unavailable; keeping native PDF text")
                    except Exception as exc:  # noqa: BLE001 - native extraction must survive OCR failures
                        logger.warning("Pix2Text initialization failed (%s)", type(exc).__name__)

                if p2t is not None:
                    try:
                        ocr_text = _parse_pix2text_page(page, p2t)
                        text = _prefer_ocr_text(native_text, ocr_text)
                        if text != native_text.strip():
                            logger.info("PDF OCR text selected for page=%d", page_number)
                    except Exception as exc:  # noqa: BLE001 - OCR is optional; keep native page text
                        logger.warning(
                            "Pix2Text failed for PDF page=%d (%s); keeping native text",
                            page_number,
                            type(exc).__name__,
                        )
            pages.append((page_number, text))
    return pages


def parse_pdf(pdf_bytes: bytes) -> list[tuple[int, str]]:
    if settings.PDF_PARSER == "pix2text":
        try:
            return _parse_pix2text(pdf_bytes)
        except ImportError:
            logger.warning("pix2text не установлен, откат на pymupdf (pip install pix2text)")
            return _parse_pymupdf(pdf_bytes)
    if settings.PDF_PARSER == "auto":
        return _parse_auto(pdf_bytes)
    return _parse_pymupdf(pdf_bytes)
