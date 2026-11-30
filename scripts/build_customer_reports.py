"""Build two customer-facing Word reports from the checked-in QA artifacts.

This script is offline/read-only with respect to runtime services: it reads
Markdown/JSON/PNG files and writes DOCX files plus a derived QA overview image.
It does not contact Chroma, Ollama, OpenRouter, or Moodle.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

SERVICE_ROOT = Path(__file__).resolve().parents[1]
REPORTS = SERVICE_ROOT / "reports"
QA_PATH = SERVICE_ROOT / "data" / "validation set" / "qa_acceptance.jsonl"
QA_REPORT_PATH = REPORTS / "qa-chroma-faithfulness-final-20261129.json"
CHUNKING_MATRIX_PATH = REPORTS / "chunking-matrix.png"
QA_OVERVIEW_PATH = REPORTS / "qa-results-overview.png"
TECHNICAL_REPORT_PATH = REPORTS / "Moodle_RAG_Technical_Report.docx"
TEST_REPORT_PATH = REPORTS / "Moodle_RAG_Test_Report.docx"

PAGE_WIDTH_CM = 21.0
PAGE_HEIGHT_CM = 29.7
CONTENT_WIDTH_CM = 16.5
BODY_FONT = "Times New Roman"
BODY_SIZE = 14
TABLE_SIZE = 10

CASE_TITLES = {
    "izh-transfer-base": "Базовая модель полноприводной версии «Иж»",
    "izh-differential": "Самоблокирующийся дифференциал для семейства «Иж»",
    "izh-locking-range": "Диапазон коэффициента блокировки Quaife",
    "ufa-area": "Площадь Уфы в характеристиках Smart Grid",
    "ufa-substations": "Количество подстанций Уфы 35–110 кВ",
    "ufa-meters": "Планируемое количество приборов учёта",
    "ufa-control-center-date": "Дата ввода Центра управления сетями Уфы",
    "smart-grid-goals": "Цели проекта Smart Grid для Уфы",
    "interdisciplinary-definition": "Определение междисциплинарного подхода",
    "interdisciplinary-aspects": "Аспекты междисциплинарного анализа",
    "energy-sector-priorities": "Абсолютные приоритеты электроэнергетики",
    "daily-load-components": "Части суточного графика нагрузки",
    "thermal-plant-efficiency": "КПД конденсационной ТЭС и парогазового цикла",
    "gansu-wind-capacity": "Мощность ветропарка «Ганьсу»",
    "mutnovskaya-geothermal-capacity": "Мощность Мутновской ГеоЭС",
}


def _set_run_font(run, size: float = BODY_SIZE, bold: bool | None = None) -> None:
    run.font.name = BODY_FONT
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        run.bold = bold
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.rFonts
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    fonts.set(qn("w:ascii"), BODY_FONT)
    fonts.set(qn("w:hAnsi"), BODY_FONT)
    fonts.set(qn("w:eastAsia"), BODY_FONT)
    lang = rpr.find(qn("w:lang"))
    if lang is None:
        lang = OxmlElement("w:lang")
        rpr.append(lang)
    lang.set(qn("w:val"), "ru-RU")


def _set_paragraph_format(
    paragraph,
    *,
    alignment=WD_ALIGN_PARAGRAPH.JUSTIFY,
    first_indent_cm: float | None = 1.25,
    line_spacing: float = 1.5,
    before_pt: float = 0,
    after_pt: float = 0,
) -> None:
    paragraph.alignment = alignment
    paragraph.paragraph_format.first_line_indent = (
        Cm(first_indent_cm) if first_indent_cm is not None else None
    )
    paragraph.paragraph_format.line_spacing = line_spacing
    paragraph.paragraph_format.space_before = Pt(before_pt)
    paragraph.paragraph_format.space_after = Pt(after_pt)


def _append_field(paragraph, instruction: str) -> None:
    run = paragraph.add_run()
    _set_run_font(run, size=10)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instruction} "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend((begin, instr, separate, text, end))


def _configure_document(document: Document) -> None:
    for section in document.sections:
        section.page_width = Cm(PAGE_WIDTH_CM)
        section.page_height = Cm(PAGE_HEIGHT_CM)
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(1.5)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)
        section.header_distance = Cm(1.0)
        section.footer_distance = Cm(1.0)
        section.different_first_page_header_footer = True

        footer = section.footer.paragraphs[0]
        _set_paragraph_format(
            footer,
            alignment=WD_ALIGN_PARAGRAPH.CENTER,
            first_indent_cm=None,
            line_spacing=1.0,
        )
        _append_field(footer, "PAGE")

    normal = document.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(BODY_SIZE)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.first_line_indent = Cm(1.25)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)
    normal_rpr = normal._element.get_or_add_rPr()
    normal_fonts = normal_rpr.rFonts
    if normal_fonts is None:
        normal_fonts = OxmlElement("w:rFonts")
        normal_rpr.insert(0, normal_fonts)
    normal_fonts.set(qn("w:ascii"), BODY_FONT)
    normal_fonts.set(qn("w:hAnsi"), BODY_FONT)
    normal_fonts.set(qn("w:eastAsia"), BODY_FONT)
    lang = OxmlElement("w:lang")
    lang.set(qn("w:val"), "ru-RU")
    normal_rpr.append(lang)

    for style_name, size, alignment, before, after in (
        ("Heading 1", 14, WD_ALIGN_PARAGRAPH.CENTER, 0, 0),
        ("Heading 2", 13, WD_ALIGN_PARAGRAPH.LEFT, 0, 0),
    ):
        heading_style = document.styles[style_name]
        heading_style.font.name = BODY_FONT
        heading_style.font.size = Pt(size)
        heading_style.font.bold = True
        heading_style.font.color.rgb = RGBColor(0, 0, 0)
        heading_style.paragraph_format.alignment = alignment
        heading_style.paragraph_format.first_line_indent = None
        heading_style.paragraph_format.line_spacing = 1.5
        heading_style.paragraph_format.space_before = Pt(before)
        heading_style.paragraph_format.space_after = Pt(after)
        heading_style.paragraph_format.keep_with_next = True
        heading_rpr = heading_style._element.get_or_add_rPr()
        heading_fonts = heading_rpr.rFonts
        if heading_fonts is None:
            heading_fonts = OxmlElement("w:rFonts")
            heading_rpr.insert(0, heading_fonts)
        heading_fonts.set(qn("w:ascii"), BODY_FONT)
        heading_fonts.set(qn("w:hAnsi"), BODY_FONT)
        heading_fonts.set(qn("w:eastAsia"), BODY_FONT)

    settings = document.settings._element
    hyphenation = settings.find(qn("w:autoHyphenation"))
    if hyphenation is None:
        hyphenation = OxmlElement("w:autoHyphenation")
        settings.append(hyphenation)
    hyphenation.set(qn("w:val"), "true")
    update_fields = settings.find(qn("w:updateFields"))
    if update_fields is None:
        update_fields = OxmlElement("w:updateFields")
        settings.append(update_fields)
    update_fields.set(qn("w:val"), "true")


def _new_document(title: str) -> Document:
    document = Document()
    _configure_document(document)
    document.core_properties.title = title
    document.core_properties.subject = "Проект Moodle RAG"
    document.core_properties.author = "Проект Moodle RAG"
    document.core_properties.keywords = "RAG; Moodle; тестирование; Chroma"
    return document


def _add_cover(document: Document, title: str, subtitle: str, report_kind: str) -> None:
    p = document.add_paragraph()
    _set_paragraph_format(
        p,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        first_indent_cm=None,
        line_spacing=1.5,
        before_pt=75,
    )
    run = p.add_run("ПРОЕКТ MOODLE RAG")
    _set_run_font(run, size=16, bold=True)

    p = document.add_paragraph()
    _set_paragraph_format(
        p,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        first_indent_cm=None,
        line_spacing=1.5,
        before_pt=65,
        after_pt=18,
    )
    run = p.add_run(title.upper())
    _set_run_font(run, size=20, bold=True)

    p = document.add_paragraph()
    _set_paragraph_format(
        p,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        first_indent_cm=None,
        line_spacing=1.5,
        after_pt=18,
    )
    run = p.add_run(subtitle)
    _set_run_font(run, size=15)

    p = document.add_paragraph()
    _set_paragraph_format(
        p,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        first_indent_cm=None,
        line_spacing=1.5,
        before_pt=55,
    )
    run = p.add_run(report_kind)
    _set_run_font(run, size=13, bold=True)

    p = document.add_paragraph()
    _set_paragraph_format(
        p,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        first_indent_cm=None,
        line_spacing=1.5,
        before_pt=30,
    )
    run = p.add_run("Рабочая редакция для обсуждения с заказчиком")
    _set_run_font(run, size=12)

    p = document.add_paragraph()
    _set_paragraph_format(
        p,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        first_indent_cm=None,
        line_spacing=1.5,
        before_pt=75,
    )
    run = p.add_run("30 ноября 2026 г.")
    _set_run_font(run, size=14)
    document.add_page_break()


def _add_heading(document: Document, text: str, *, level: int = 1, new_page: bool = True) -> None:
    paragraph = document.add_paragraph(style=f"Heading {level}")
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.page_break_before = new_page and level == 1
    _set_paragraph_format(
        paragraph,
        alignment=(WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT),
        first_indent_cm=None,
        line_spacing=1.5,
        before_pt=0,
        after_pt=0,
    )
    run = paragraph.add_run(text.upper())
    _set_run_font(run, size=(14 if level == 1 else 13), bold=True)
    return paragraph


def _add_body(document: Document, text: str, *, first_indent: bool = True, italic: bool = False):
    paragraph = document.add_paragraph()
    _set_paragraph_format(
        paragraph,
        alignment=WD_ALIGN_PARAGRAPH.JUSTIFY,
        first_indent_cm=(1.25 if first_indent else None),
        line_spacing=1.5,
    )
    run = paragraph.add_run(text)
    _set_run_font(run, size=BODY_SIZE)
    run.italic = italic
    return paragraph


def _add_labelled_paragraph(document: Document, label: str, text: str) -> None:
    paragraph = document.add_paragraph()
    _set_paragraph_format(paragraph, alignment=WD_ALIGN_PARAGRAPH.JUSTIFY)
    label_run = paragraph.add_run(f"{label}: ")
    _set_run_font(label_run, size=BODY_SIZE, bold=True)
    body_run = paragraph.add_run(text)
    _set_run_font(body_run, size=BODY_SIZE)


def _add_dash_list(document: Document, items: list[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.left_indent = Cm(1.25)
        paragraph.paragraph_format.first_line_indent = Cm(-0.5)
        paragraph.paragraph_format.line_spacing = 1.5
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = paragraph.add_run(f"— {item}")
        _set_run_font(run, size=BODY_SIZE)


def _cell_text(cell, text: Any, *, bold: bool = False, center: bool = False) -> None:
    cell.text = ""
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
    lines = str(text if text is not None else "—").replace("<br>", "\n").split("\n")
    for index, line in enumerate(lines):
        paragraph = cell.paragraphs[0] if index == 0 else cell.add_paragraph()
        _set_paragraph_format(
            paragraph,
            alignment=(WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT),
            first_indent_cm=None,
            line_spacing=1.0,
        )
        run = paragraph.add_run(line.replace("**", "").replace("`", ""))
        _set_run_font(run, size=TABLE_SIZE, bold=bold)


def _add_table(
    document: Document,
    *,
    caption: str,
    headers: list[str],
    rows: list[list[Any]],
    widths_cm: list[float],
    table_number: int,
    lead_in: str | None = None,
) -> int:
    _add_body(
        document,
        lead_in or f"Сводные данные представлены в таблице {table_number}.",
    )
    caption_paragraph = document.add_paragraph()
    _set_paragraph_format(
        caption_paragraph,
        alignment=WD_ALIGN_PARAGRAPH.LEFT,
        first_indent_cm=1.25,
        line_spacing=1.0,
        after_pt=4,
    )
    caption_run = caption_paragraph.add_run(f"Таблица {table_number} — {caption}")
    _set_run_font(caption_run, size=12)

    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = None
    table.autofit = False
    for index, width in enumerate(widths_cm):
        table.columns[index].width = Cm(width)
    header_row = table.rows[0]
    for index, title in enumerate(headers):
        cell = header_row.cells[index]
        cell.width = Cm(widths_cm[index])
        _cell_text(cell, title, bold=True, center=True)

    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].width = Cm(widths_cm[index])
            _cell_text(cells[index], value, bold=(index == 0), center=(index == 0))

    for row in table.rows:
        for index, cell in enumerate(row.cells):
            cell.width = Cm(widths_cm[index])
    return table_number + 1


def _add_toc(document: Document) -> None:
    title = document.add_paragraph()
    _set_paragraph_format(
        title,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        first_indent_cm=None,
        line_spacing=1.5,
        after_pt=0,
    )
    run = title.add_run("СОДЕРЖАНИЕ")
    _set_run_font(run, size=14, bold=True)

    paragraph = document.add_paragraph()
    _set_paragraph_format(
        paragraph,
        alignment=WD_ALIGN_PARAGRAPH.LEFT,
        first_indent_cm=None,
        line_spacing=1.0,
    )
    run = paragraph.add_run()
    _set_run_font(run, size=12)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    begin.set(qn("w:dirty"), "true")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-2" \\h \\z \\u '
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "Оглавление будет заполнено Word при обновлении полей (Ctrl+A, F9)."
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend((begin, instr, separate, placeholder, end))
    document.add_page_break()


def _add_figure(document: Document, image_path: Path, *, caption: str, figure_number: int) -> int:
    _add_body(document, f"Иллюстрация результатов приведена на рисунке {figure_number}.")
    paragraph = document.add_paragraph()
    _set_paragraph_format(
        paragraph,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        first_indent_cm=None,
        line_spacing=1.0,
        after_pt=4,
    )
    picture = paragraph.add_run().add_picture(str(image_path), width=Cm(16.0))
    try:
        picture._inline.docPr.set("descr", caption)
    except AttributeError:
        pass
    caption_paragraph = document.add_paragraph()
    _set_paragraph_format(
        caption_paragraph,
        alignment=WD_ALIGN_PARAGRAPH.CENTER,
        first_indent_cm=None,
        line_spacing=1.0,
    )
    run = caption_paragraph.add_run(f"Рисунок {figure_number} — {caption}")
    _set_run_font(run, size=12)
    return figure_number + 1


def _load_font(size: int):
    candidates = (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    )
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> str:
    value = str(text)
    while value and draw.textbbox((0, 0), value, font=font)[2] > max_width:
        value = value[:-2].rstrip()
    if value != str(text):
        value = value.rstrip(" .") + "…"
    return value


def _make_qa_overview(report: dict[str, Any], output: Path) -> None:
    columns = [
        ("Тест-кейс", 340),
        ("Gold page", 140),
        ("Факты retrieval", 180),
        ("Факты ответа", 180),
        ("Gold cite", 130),
        ("Faithfulness", 170),
        ("Итог", 180),
    ]
    width = 36 + sum(column_width for _, column_width in columns) + 36
    top = 116
    row_height = 42
    header_height = 48
    height = top + header_height + len(report["results"]) * row_height + 32
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = _load_font(22)
    header_font = _load_font(14)
    body_font = _load_font(13)
    draw.text((36, 22), "Итоги проверки ответов модели", fill="#111827", font=title_font)
    draw.text(
        (36, 58),
        "15 gold-кейсов · hybrid top-k=5 · итог построен из QA JSON отчёта",
        fill="#374151",
        font=body_font,
    )

    x = 36
    y = top
    for header, column_width in columns:
        box = (x, y, x + column_width, y + header_height)
        draw.rectangle(box, fill="#D9E2F3", outline="#64748B", width=1)
        draw.text((x + 8, y + 16), _fit_text(draw, header, header_font, column_width - 16), fill="#111827", font=header_font)
        x += column_width

    y += header_height
    for index, result in enumerate(report["results"]):
        required_count = max(1, len(result["required_facts"]))
        answer_facts = result.get("answer_facts") or []
        passes = (
            not result.get("missing_answer_facts")
            and bool(result.get("cited_gold_source_hit"))
            and result.get("faithfulness_status") == "supported"
        )
        values = [
            result["id"],
            ",".join(map(str, result["gold_pages"])),
            f"{len(result['retrieved_facts'])}/{required_count}",
            f"{len(answer_facts)}/{required_count}",
            "да" if result.get("cited_gold_source_hit") else "нет",
            str(result.get("faithfulness_status") or "—"),
            "ПРОЙДЕН" if passes else "REVIEW",
        ]
        x = 36
        fill = "#FCE8E6" if not passes else ("#FFFFFF" if index % 2 == 0 else "#F8FAFC")
        for value, (_header, column_width) in zip(values, columns):
            box = (x, y, x + column_width, y + row_height)
            draw.rectangle(box, fill=fill, outline="#CBD5E1", width=1)
            draw.text(
                (x + 8, y + 14),
                _fit_text(draw, value, body_font, column_width - 16),
                fill="#111827",
                font=body_font,
            )
            x += column_width
        y += row_height

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def _load_sources() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    report = json.loads(QA_REPORT_PATH.read_text(encoding="utf-8"))
    qa_rows = [
        json.loads(line)
        for line in QA_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return report, {row["id"]: row for row in qa_rows}


def _build_technical_report() -> None:
    document = _new_document("Технический отчёт — RAG-сервис Moodle")
    _add_cover(
        document,
        "Технический отчёт",
        "Архитектура, обоснование решений и статус готовности",
        "Документ 1 из 2",
    )
    _add_toc(document)

    _add_heading(document, "1. Введение", level=1, new_page=False)
    _add_body(
        document,
        "Настоящий отчёт обобщает проектные решения и фактический статус backend-сервиса "
        "RAG для Moodle по состоянию на 30 ноября 2026 года. Документ предназначен для "
        "обсуждения с заказчиком и не является актом окончательной приёмки.",
    )
    _add_body(
        document,
        "RAG-сервис ищет подтверждающие фрагменты в материалах курса, формирует ответ с "
        "ссылками на источники и должен воздерживаться от ответа при недостатке evidence. "
        "Проверки ниже разделяют подтверждённые unit/validation результаты и незавершённые "
        "интеграционные этапы Moodle, OCR и локальной Ollama.",
    )

    _add_heading(document, "2. Краткое резюме для заказчика")
    table_number = 1
    rows = [
        ["Выбранные параметры", "paragraph_overlap@500; CONTEXT_PER_CHUNK=3200 символов"],
        ["Validation корпус", "4 реальных PDF; 15 gold-вопросов; 1 082 чанка"],
        ["HTTP Chroma", "Отдельная сохранённая validation-коллекция; moodle_docs не изменялась"],
        ["Retrieval / ответы", "14/15 gold-страниц и полных наборов фактов; 14/15 ответов с gold citation и обязательными фактами"],
        ["Faithfulness judge", "15/15 SUPPORTED; это проверка поддержки фактов, не полноты или релевантности ответа"],
        ["Оставшийся дефект", "smart-grid-goals: вместо целей со стр. 20 найдены показатели масштаба проекта со стр. 26"],
        ["Production acceptance", "Не завершена: не проверены Moodle PHP/capabilities, local Ollama, реальное качество OCR/BPMN"],
    ]
    table_number = _add_table(
        document,
        caption="Ключевые результаты и границы проверки",
        headers=["Показатель", "Результат"],
        rows=rows,
        widths_cm=[2.44, 14.06],
        table_number=table_number,
        lead_in="Ключевые факты о текущем состоянии проекта сведены в таблицу 1.",
    )

    _add_heading(document, "3. Архитектура решения")
    _add_body(
        document,
        "Предполагаемый поток данных: Moodle/PHP проверяет сессию и capabilities пользователя, "
        "после чего передаёт доверенные course_id и серверный токен в FastAPI. Backend извлекает "
        "текст документа, разбивает его на чанки, строит эмбеддинги и сохраняет документы, "
        "метаданные и векторы в Chroma. При вопросе выполняется фильтрация по курсу, hybrid "
        "поиск и генерация ответа по найденному контексту.",
    )
    architecture = [
        ["Moodle / PHP", "Сессия, enrollment, capabilities, UI, передача course_id", "PHP-плагин и role/capability E2E в текущем backend-репозитории не проверены"],
        ["FastAPI", "REST-контракт, ingest, ask, parser, moderation, retrieval/generation", "Проверены unit/contract tests; это не полная Moodle-интеграция"],
        ["Chroma", "Векторы, текст чанков и метаданные курса/страницы", "Validation проверена в отдельной коллекции, не в moodle_docs"],
        ["Embeddings", "BAAI/bge-m3, локально, 1 024 измерения", "Одинаковая модель при индексировании и поиске; веса были в локальном cache"],
        ["LLM", "Ollama — целевая production-модель; OpenRouter — только разрешённый тест", "Последний полный QA использовал qwen/qwen3.8-flash через OpenRouter"],
    ]
    table_number = _add_table(
        document,
        caption="Компоненты и границы ответственности",
        headers=["Компонент", "Ответственность", "Текущий статус / ограничение"],
        rows=architecture,
        widths_cm=[3.0, 6.4, 7.1],
        table_number=table_number,
    )
    _add_body(
        document,
        "Векторная база не является источником прав доступа: course_id фильтрует поиск, но "
        "Moodle/PHP обязан самостоятельно подтвердить сессию, зачисление и capability до вызова API.",
    )

    _add_heading(document, "Ключевые пользовательские сценарии", level=2, new_page=False)
    scenarios = [
        ["Студент задаёт вопрос", "Поиск только в доступном курсе; ответ сопровождается документом и PDF page.", "Backend retrieval/answer проверены на gold-наборе; Moodle session/capabilities E2E не выполнен."],
        ["В курсе нет ответа", "Сервис воздерживается от ответа и не выдумывает источник.", "Пустой retrieval возвращает безопасный fallback без LLM-вызова; unit test пройден."],
        ["Преподаватель загружает документ", "Ingest извлекает текст, создаёт чанки/embeddings и сохраняет course metadata.", "Backend ingest покрыт тестами; реальный Moodle event observer не проверен."],
        ["Скан, таблица или схема", "Native PDF text сохраняется; opt-in OCR применяется к подходящим image-heavy страницам.", "OCR проверен mock-тестами, но не по качеству на реальных примерах; BPMN structure не разбирается."],
        ["Учитель/администратор управляет курсом", "Admin endpoints используют отдельный X-Admin-Token.", "API token checks автоматизированы; Moodle capabilities должны быть проверены в PHP."],
    ]
    table_number = _add_table(
        document,
        caption="Пользовательские сценарии и статус проверки",
        headers=["Сценарий", "Ожидаемое поведение", "Статус / зависимость"],
        rows=scenarios,
        widths_cm=[3.0, 6.5, 7.0],
        table_number=table_number,
    )

    _add_heading(document, "4. Обоснование технических решений")
    decisions = [
        ["FastAPI", "Соответствует Python backend-контракту; удобен для REST, Pydantic и async HTTP.", "Долгий OCR/reindex может потребовать очереди."],
        ["ChromaDB", "Локальное хранение embeddings и метаданных, фильтры по course_id.", "Требуются backup/restore и нагрузочная проверка для полного корпуса."],
        ["BGE-M3", "Мультиязычные embeddings для русскоязычного корпуса; локальная инференция.", "Нужно зафиксировать требования к RAM/latency на целевом оборудовании."],
        ["Dense + BM25 + RRF", "Dense учитывает смысл, BM25 точные слова/числа, RRF объединяет ранги.", "BM25 сейчас строится по корпусу курса на запрос; reranker выключен."],
        ["PyMuPDF + Pix2Text", "PyMuPDF быстро извлекает native PDF text; Pix2Text включается опционально для image-heavy страниц.", "Реальное OCR-качество таблиц/схем ещё не принято."],
        ["DOCX/PPTX parsers", "Извлечение абзацев и таблиц; номера слайдов для PPTX.", "Физическая пагинация DOCX неточна; изображения в Office-файлах не проходят OCR; .doc не поддержан."],
    ]
    table_number = _add_table(
        document,
        caption="Выбор технологий, основания и ограничения",
        headers=["Решение", "Основание", "Что ещё проверить"],
        rows=decisions,
        widths_cm=[3.0, 7.0, 6.5],
        table_number=table_number,
    )

    _add_heading(document, "5. Выбор чанкинга и лимита контекста")
    _add_body(
        document,
        "По benchmark выбран `paragraph_overlap@500`: чанкер упаковывает логические блоки до "
        "ориентира размера и переносит один предыдущий блок в следующий чанк. Числовой "
        "CHUNK_OVERLAP для этой стратегии не задаёт число повторённых блоков. Контекст 3 200 "
        "символов — отдельный лимит фрагмента в prompt, а не размер чанка.",
    )
    benchmark_rows = [
        ["paragraph_overlap", "500", "1 082", "0,933", "0,933", "0,933"],
        ["semantic", "800", "768", "0,867", "0,867", "0,867"],
        ["recursive", "800", "745", "0,867", "0,867", "0,867"],
        ["sections", "800", "787", "0,867", "0,867", "0,867"],
        ["token_window_no_split", "800", "744", "0,867", "0,867", "0,867"],
        ["paragraph_overlap", "800", "751", "0,867", "0,867", "0,867"],
        ["semantic", "1000", "702", "0,867", "0,867", "0,867"],
        ["recursive", "1000", "697", "0,867", "0,867", "0,867"],
        ["paragraph_overlap", "1000", "692", "0,867", "0,867", "0,867"],
    ]
    table_number = _add_table(
        document,
        caption="Сводка benchmark по ведущим стратегиям",
        headers=["Стратегия", "Размер, прибл. токены", "Чанки", "Recall@5", "Покрытие фактов", "Полный evidence@5"],
        rows=benchmark_rows,
        widths_cm=[3.6, 2.5, 1.6, 2.0, 3.2, 3.6],
        table_number=table_number,
    )
    _add_body(
        document,
        "Матрица эксперимента показана на рисунке 1. Выбранный вариант улучшил полный evidence "
        "с 13/15 у paragraph_overlap@800 до 14/15, но не достиг предварительного порога 15/15. "
        "Цена улучшения — примерно на 44% больше чанков, чем при размере 800.",
    )
    _add_figure(
        document,
        CHUNKING_MATRIX_PATH,
        caption="Матрица Recall, покрытия обязательных фактов и полного evidence по стратегиям и размерам",
        figure_number=1,
    )
    _add_body(
        document,
        "В выбранном корпусе 23 из 1 082 чанков длиннее лимита контекста 3 200 символов и могут "
        "усекаться; это остаточный риск для длинных абзацев. Текущая проверка не означает, что "
        "значения эффективно переопределённой production-конфигурации подтверждены: .env не "
        "открывался, а Moodle production collection не переиндексировалась.",
    )

    _add_heading(document, "6. Безопасность и модерация")
    moderation = [
        "Распознанная ненормативная лексика санитизируется до retrieval/LLM; если после очистки нет содержательного вопроса, сервис просит переформулировать.",
        "Вывод модели с распознанной ненормативной лексикой заменяется безопасным fallback; source title/fragment скрываются.",
        "По согласованной policy нейтральное evidence-based обсуждение чувствительных тем разрешено только безоперационно; sexual content запрещён полностью.",
        "Отдельный semantic classifier отложен. Системный prompt не гарантирует обнаружение всех смысловых обходов; дополнительные категории и пороги ошибок требуют дальнейшего согласования.",
        "Текст retrieved-документов считается недоверенным и не может переопределить инструкции системы.",
    ]
    _add_dash_list(document, moderation)

    _add_heading(document, "7. Ограничения и риски")
    limitations = [
        "Один retrieval miss остаётся в smart-grid-goals: топ-5 приводит показатели масштаба проекта со страницы 26 вместо целей со страницы 20.",
        "15 gold-вопросов покрывают только четыре validation PDF; это не исчерпывающее покрытие будущего корпуса.",
        "Faithfulness judge проверяет поддержку утверждений контекстом, но не гарантирует, что ответ релевантен вопросу или содержит все ожидаемые факты.",
        "Локальная Ollama на целевом оборудовании не проверена; последняя генерация использовала разрешённый OpenRouter.",
        "Реальная точность OCR таблиц/картинок, структурный BPMN-парсинг и OCR изображений внутри DOCX/PPTX не проверены.",
        "Проверка Moodle PHP session/enrollment/capabilities, полных ingest/update/delete flow и production privacy/latency зависит от тестового Moodle и интеграционного кода.",
    ]
    _add_dash_list(document, limitations)
    _add_body(
        document,
        "Отдельная HTTP-Chroma validation-коллекция содержит 1 082 чанка и сохранена для проверки. "
        "Рабочая коллекция moodle_docs не затрагивалась.",
    )

    _add_heading(document, "8. Рекомендуемый план следующих работ")
    next_steps = [
        "Устранить Smart Grid retrieval miss, не меняя выбранные chunk settings без новых измерений; уточнить, нужны ли именно первые три из семи целей.",
        "Получить представительские документы будущего корпуса и расширить gold set только с подтверждёнными фактами/страницами.",
        "Провести реальный OCR review и определить, нужны ли исходные .bpmn/SVG или structural parsing диаграмм.",
        "Проверить local Ollama на целевом железе, зафиксировать model, latency и качество на утверждённых кейсах.",
        "Провести Moodle PHP E2E по ролям, курсам, загрузке, обновлению, удалению и reindex.",
        "Утвердить оставшиеся moderation categories и false-positive/false-negative thresholds; classifier не включать без отдельного решения.",
    ]
    _add_dash_list(document, next_steps)

    _add_heading(document, "9. Источники и артефакты")
    _add_dash_list(
        document,
        [
            "`rag-service/TECH_DECISIONS.md`, `USE_CASES.md`, `ACCEPTANCE_TESTS.md`, `MODERATION_POLICY_PROPOSAL.md`.",
            "`rag-service/reports/CHUNKING_DECISION_REPORT.md` и `chunking-matrix.png`.",
            "`rag-service/reports/QA_CHROMA_FAITHFULNESS_FINAL_20261129.md` и соответствующий JSON.",
            "Gold-набор `rag-service/data/validation set/qa_acceptance.jsonl` и четыре исходных validation PDF.",
        ],
    )
    document.save(TECHNICAL_REPORT_PATH)


def _case_verdict(result: dict[str, Any]) -> str:
    if (
        not result.get("missing_answer_facts")
        and result.get("cited_gold_source_hit")
        and result.get("faithfulness_status") == "supported"
    ):
        return "AUTO-CHECK PASS"
    return "REVIEW"


def _source_list(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "Источники не возвращены"
    return "\n".join(
        f"[S{source['source_no']}] {source['doc_id']}, PDF-страница {source['page']}, chunk {source['chunk_no']}"
        for source in sources
    )


def _case_detail_rows(qa: dict[str, Any], result: dict[str, Any]) -> list[list[str]]:
    answer_facts = result.get("answer_facts") or []
    required_count = len(result.get("required_facts", []))
    cited = _source_list(result.get("cited_sources") or [])
    return [
        ["ID тест-кейса", result["id"]],
        ["Что проверяет", CASE_TITLES.get(result["id"], "Тест вопроса по документу")],
        ["Вопрос пользователя", qa["question"]],
        ["Ожидаемый ответ", qa["expected_answer"]],
        ["Обязательные факты", "; ".join(qa["required_facts"])],
        ["Проверочная цитата из PDF", qa["evidence_quote"]],
        ["Gold-источник", f"{qa['gold_doc']}, PDF viewer page {', '.join(map(str, qa['gold_pages']))}"],
        ["Что нашёл retrieval (top-5)", _source_list(result.get("retrieved_sources", []))],
        ["Факты в retrieved-контексте", f"{len(result.get('retrieved_facts', []))}/{len(result.get('required_facts', []))}; пропущены: {', '.join(result.get('missing_retrieved_facts', [])) or 'нет'}"],
        ["Фактический ответ модели", result.get("generated_answer") or "Генерация не выполнена"],
        ["Факты в ответе", f"{len(answer_facts)}/{required_count}; пропущены: {', '.join(result.get('missing_answer_facts') or []) or 'нет'}"],
        ["Цитированные источники", cited],
        ["Gold-страница в retrieval / citation", f"retrieval: {'да' if result.get('gold_page_hit') else 'нет'}; citation: {'да' if result.get('cited_gold_source_hit') else 'нет'}"],
        ["Faithfulness judge", str(result.get("faithfulness_status") or "не проверено")],
        ["Итог", _case_verdict(result)],
    ]


def _build_test_report(report: dict[str, Any], qa_by_id: dict[str, dict[str, Any]]) -> None:
    document = _new_document("Отчёт о тестировании — RAG-сервис Moodle")
    _add_cover(
        document,
        "Отчёт о тестировании",
        "Hybrid retrieval, фактические ответы модели, citations и faithfulness",
        "Документ 2 из 2",
    )
    _add_toc(document)
    metadata = report["metadata"]
    summary = report["summary"]
    results = report["results"]
    _add_heading(document, "1. Методика и границы испытаний", level=1, new_page=False)
    _add_body(
        document,
        "Тестовый корпус состоит из четырёх реальных PDF и 15 вопросов. Каждый тест-кейс — "
        "проверяемый сценарий: вопрос пользователя, gold-документ и PDF-страница, ожидаемый ответ, "
        "обязательные факты и цитата-основание. ID вроде `izh-differential` — технический ключ для "
        "JSON/скрипта, а не название теста; ниже каждому ID дано русское описание.",
    )
    _add_body(
        document,
        "Дата полного QA-прогона — 29.11.2026; отчёт подготовлен 30.11.2026. Проверка использует "
        "реальный HTTP Chroma validation index и внутренние retrieval/generation функции backend. "
        "Она не вызывает Moodle UI/PHP endpoint и не изменяет production moodle_docs, поэтому "
        "подтверждает работу RAG-пути, но не полную интеграцию Moodle.",
    )

    _add_heading(document, "2. Заданные вопросы и ожидаемые ответы")
    _add_body(
        document,
        "Сначала фиксируем, что именно система должна была найти и ответить; только после этого "
        "сравниваем результат retrieval и модели. Gold-страница указывается как физическая PDF page, "
        "считая с 1; она может отличаться от номера, напечатанного в документе.",
    )
    question_rows = []
    for index, result in enumerate(results, start=1):
        qa = qa_by_id[result["id"]]
        topic = CASE_TITLES.get(result["id"], "Вопрос по учебному документу")
        label = f"{index:02d}. {topic}\nID: {result['id']}"
        details = (
            f"Вопрос: {qa['question']}\n"
            f"Gold: {qa['gold_doc']}, PDF-страница {', '.join(map(str, qa['gold_pages']))}\n"
            f"Ожидаемый ответ: {qa['expected_answer']}\n"
            f"Обязательные факты: {'; '.join(qa['required_facts'])}"
        )
        question_rows.append([label, details])
    table_number = 1
    table_number = _add_table(
        document,
        caption="Gold-вопросы, эталонные ответы и страницы-основания",
        headers=["Тема теста / ID", "Вопрос, ожидаемый ответ и проверяемые факты"],
        rows=question_rows,
        widths_cm=[2.44, 14.06],
        table_number=table_number,
        lead_in="Состав validation-набора с понятным названием каждого тест-кейса приведён в таблице 1.",
    )
    _add_body(
        document,
        "Вопросы покрывают базовые факты о приводе и дифференциале Иж, параметры проекта Smart Grid "
        "в Уфе, междисциплинарный подход и несколько фактов из энергетики. Это выборка по четырём "
        "PDF, а не исчерпывающее покрытие всех страниц или будущего Moodle-корпуса.",
    )

    _add_heading(document, "3. Почему выбраны эти параметры чанкинга")
    _add_body(
        document,
        "До финального QA сравнивались стратегии разбиения и ориентировочные размеры 500, 800 и "
        "1 000 токенов. Сначала стратегии сравнивались при размере 800, затем лидирующие варианты "
        "проверялись на других размерах. Критерии: Recall@5, среднее покрытие обязательных фактов, "
        "доля кейсов с полным evidence в top-5 и число образовавшихся чанков. Приоритет отдавался "
        "полному evidence, затем coverage, затем recall; при похожем качестве учитывались сохранение "
        "логических блоков и размер индекса.",
    )
    _add_body(
        document,
        "Для `paragraph_overlap@500` получено 14/15 полных evidence-кейсов против 13/15 у "
        "`paragraph_overlap@800`. Это лучший измеренный кандидат, но он не достиг предварительного "
        "порога 15/15. Цена улучшения — 1 082 чанка вместо 751, то есть примерно на 44% больше. "
        "Поэтому 500 — лучший проверенный компромисс на этом gold-наборе, а не доказательство "
        "оптимальности для всех будущих документов.",
    )
    _add_body(
        document,
        "`CHUNK_SIZE=500` — приблизительный размер, не жёсткий лимит: стратегия сохраняет целые "
        "логические блоки, поэтому отдельные длинные абзацы могут быть больше. `CONTEXT_PER_CHUNK=3200` "
        "— отдельный лимит текста каждого retrieved-чанка в prompt. В стратегии `paragraph_overlap` "
        "повторяется один предыдущий логический блок; числовой `CHUNK_OVERLAP` не задаёт этот повтор.",
    )
    benchmark_rows = [
        ["paragraph_overlap@500", "1 082", "0,933", "0,933", "0,933"],
        ["semantic@800", "768", "0,867", "0,867", "0,867"],
        ["recursive@800", "745", "0,867", "0,867", "0,867"],
        ["sections@800", "787", "0,867", "0,867", "0,867"],
        ["token_window_no_split@800", "744", "0,867", "0,867", "0,867"],
        ["paragraph_overlap@800", "751", "0,867", "0,867", "0,867"],
        ["semantic@1000", "702", "0,867", "0,867", "0,867"],
        ["recursive@1000", "697", "0,867", "0,867", "0,867"],
        ["paragraph_overlap@1000", "692", "0,867", "0,867", "0,867"],
    ]
    table_number = _add_table(
        document,
        caption="Результаты сравнения ведущих вариантов чанкинга",
        headers=["Стратегия / размер", "Чанки", "Recall@5", "Покрытие фактов", "Полный evidence@5"],
        rows=benchmark_rows,
        widths_cm=[2.9, 1.7, 2.5, 4.3, 5.1],
        table_number=table_number,
        lead_in=f"Численные результаты benchmark для выбранного набора вопросов приведены в таблице {table_number}.",
    )
    _add_body(
        document,
        "Визуальная матрица сравнения показана на рисунке 1. Она построена из benchmark JSON: цвет "
        "ячейки отражает долю кейсов с полным evidence.",
    )
    figure_number = 1
    _add_figure(
        document,
        CHUNKING_MATRIX_PATH,
        caption="Матрица Recall, покрытия обязательных фактов и полного evidence по стратегиям и размерам",
        figure_number=figure_number,
    )
    figure_number += 1

    _add_heading(document, "4. Параметры и ход фактического QA-прогона")
    _add_body(
        document,
        "Для полного прогона использовались неизменённые выбранные параметры: paragraph_overlap@500, "
        "контекст 3 200 символов, hybrid top-k=5. В четыре PDF были проиндексированы пакетами в "
        "отдельную HTTP-Chroma validation-коллекцию; рабочая коллекция moodle_docs не затрагивалась. "
        "Эмбеддинги строились локальным BGE-M3 на CPU пакетами по 4, в Chroma отправлялось не более "
        "32 чанков за запрос для ограничения нагрузки.",
    )
    _add_body(
        document,
        "Ответы сгенерированы `qwen/qwen3.8-flash` через разрешённый OpenRouter; затем выполнялся "
        "отдельный LLM-as-judge faithfulness вызов. Вопросы и retrieved excerpts передавались "
        "внешнему provider. Первый запрос получил ReadTimeout; runner был возобновлён на той же "
        "коллекции, без повторной индексации, и все незавершённые кейсы были обработаны.",
    )
    table_number = _add_table(
        document,
        caption="Параметры запуска, идентификатор индекса и назначение",
        headers=["Параметр", "Значение"],
        rows=[
            ["Корпус", "4 validation PDF; 15 gold-кейсов"],
            ["Chroma collection", metadata["chroma_collection"]],
            ["Индекс", "1 082 чанка; BAAI/bge-m3; PyMuPDF"],
            ["Chunking/context", "paragraph_overlap@500; 3 200 символов на чанк"],
            ["Retrieval", "hybrid, top-k=5; reranker выключен"],
            ["LLM и проверка", "OpenRouter qwen/qwen3.8-flash; faithfulness check включён"],
            ["Ресурсные ограничения", "CPU, 2 потока; embedding batch=4; Chroma add batch=32"],
        ],
        widths_cm=[2.44, 14.06],
        table_number=table_number,
    )
    _add_body(
        document,
        "Для ручного воспроизведения использовался `scripts/eval_gold_qa.py` с параметрами "
        "`--strategy paragraph_overlap --chunk-size 500 --context-per-chunk 3200 --mode hybrid "
        "--top-k 5 --chroma-server --generate --faithfulness-check`. API key в команду и отчёт не включён.",
    )

    _add_heading(document, "5. Итоговые результаты")
    metrics = [
        ["Gold page hit rate", f"{summary['gold_page_hit_rate']:.3f} (14/15)", "Top-5 содержит ожидаемую страницу для 14 кейсов."],
        ["Retrieved required-fact coverage", f"{summary['retrieved_fact_coverage']:.3f}", "Среднее покрытие обязательных фактов в найденном контексте."],
        ["Complete evidence hit rate", f"{summary['complete_retrieved_evidence_rate']:.3f} (14/15)", "Полный набор обязательных фактов найден для 14 кейсов."],
        ["Ответы со всеми обязательными фактами", f"{summary['generation_complete_fact_rate']:.3f} (14/15)", "Один ответ не содержит ожидаемые Smart Grid факты."],
        ["Ответы с citation на gold-страницу", f"{summary['cited_gold_source_rate']:.3f} (14/15)", "Gold citation присутствует в 14 ответах."],
        ["Faithfulness judge", f"{summary['faithfulness_checked_cases']}/15 SUPPORTED", "Судья оценивает поддержку контекстом, но не полноту/релевантность."],
        ["Совместный авто-критерий", "14/15; один REVIEW", "Нужны факты, gold citation и SUPPORT verdict."],
    ]
    table_number = _add_table(
        document,
        caption="Сводные метрики QA",
        headers=["Метрика", "Результат", "Что это означает"],
        rows=metrics,
        widths_cm=[3.3, 3.0, 10.2],
        table_number=table_number,
    )
    _add_body(
        document,
        "Визуальная сводка 15 кейсов показана на рисунке 2. Она сформирована из QA JSON-отчёта, "
        "а не является скриншотом Moodle UI.",
    )
    _add_figure(
        document,
        QA_OVERVIEW_PATH,
        caption="Gold-page, факт-покрытие, citation и faithfulness по 15 кейсам",
        figure_number=figure_number,
    )
    figure_number += 1

    _add_heading(document, "6. Подробные результаты по тест-кейсам")
    _add_body(
        document,
        "Ниже каждый тест обозначен понятным русским названием. ID в скобках — служебный ключ, "
        "используемый JSON-набором и QA-скриптом; сам по себе ID не описывает проверку.",
    )
    for index, result in enumerate(results, start=1):
        qa = qa_by_id[result["id"]]
        case_title = CASE_TITLES.get(result["id"], "Вопрос по учебному документу")
        _add_heading(
            document,
            f"Кейс {index:02d} — {case_title}",
            level=2,
            new_page=False,
        )
        table_number = _add_table(
            document,
            caption=f"Кейс {index:02d}: {case_title}",
            headers=["Показатель", "Данные теста и результат"],
            rows=_case_detail_rows(qa, result),
            widths_cm=[2.44, 14.06],
            table_number=table_number,
            lead_in=f"Вопрос, эталон, фактический ответ и проверки для кейса {index:02d} приведены в таблице {table_number}.",
        )

    _add_heading(document, "7. Разбор оставшегося REVIEW: цели Smart Grid")
    _add_body(
        document,
        "Вопрос просит назвать три цели проекта Smart Grid. В PDF на физической странице 20 "
        "перечислено семь целей; первые три соответствуют gold-фактам о качестве и надёжности "
        "электроснабжения, снижении аварийности и эксплуатационных затратах. Формулировка запроса "
        "не говорит «первые три», а слова «Smart Grid», «электрические сети», «Уфа» также совпадают "
        "с описанием масштаба проекта на странице 26.",
    )
    _add_body(
        document,
        "Top-5 вернул страницы 26, 28, 59, 21 и 22; gold p.20 не попала в retrieval. Модель "
        "перечислила показатели масштаба и процитировала p.26. Faithfulness judge поставил SUPPORTED, "
        "поскольку эти показатели действительно есть на p.26; проверка gold-фактов и gold citation "
        "правильно поставила REVIEW. Это показывает, что faithfulness не равен релевантности и полноте.",
    )
    _add_body(
        document,
        "В отдельной диагностике p.20 один раз появилась на 9-м месте при top_k=20; top_k=10 также "
        "не решил проблему. Gold evidence сохранён выбранным чанкингом, поэтому дальнейший шаг — "
        "улучшать hybrid ranking/query handling и уточнить намерение вопроса, а не менять chunk size.",
    )

    _add_heading(document, "8. Вывод и границы доказательства")
    _add_body(
        document,
        "Выполненный тест подтверждает работу hybrid retrieval и генерации на отдельном HTTP-Chroma "
        "validation индексе для 14 из 15 ожидаемых сценариев. Порог 15/15 не достигнут. Faithfulness "
        "judge дал SUPPORTED для всех 15 ответов, но Smart Grid показывает, что это не независимое "
        "доказательство корректности: модель может дать поддержанные источником, но не отвечающие на вопрос факты.",
    )
    _add_body(
        document,
        "Не проверялись Moodle PHP/UI, production moodle_docs, локальная Ollama на целевом оборудовании, "
        "реальное качество OCR и структурное понимание BPMN. Вопросы и excerpts этого QA-прогона были "
        "переданы OpenRouter в рамках отдельного согласия; это не разрешение на production-трафик.",
    )
    _add_heading(document, "9. Источники и воспроизводимость")
    _add_dash_list(
        document,
        [
            "Вопросы, gold-документы, страницы, ожидаемые факты и evidence quotes: `rag-service/data/validation set/qa_acceptance.jsonl`.",
            "Финальный QA JSON/Markdown: `rag-service/reports/qa-chroma-faithfulness-final-20261129.json` и `QA_CHROMA_FAITHFULNESS_FINAL_20261129.md`.",
            "Основание выбора чанков: `rag-service/reports/CHUNKING_DECISION_REPORT.md`, JSON benchmark и `chunking-matrix.png`.",
            "Диагностика неуспешного кейса: `rag-service/reports/SMART_GRID_GOALS_DIAGNOSIS.md`.",
        ],
    )
    document.save(TEST_REPORT_PATH)


def main() -> None:
    required_files = (QA_REPORT_PATH, QA_PATH, CHUNKING_MATRIX_PATH)
    missing = [path for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing report inputs: " + ", ".join(map(str, missing)))

    report, qa_by_id = _load_sources()
    if set(qa_by_id) != {result["id"] for result in report["results"]}:
        raise ValueError("Gold dataset IDs do not match the final QA report")

    REPORTS.mkdir(parents=True, exist_ok=True)
    _make_qa_overview(report, QA_OVERVIEW_PATH)
    _build_technical_report()
    _build_test_report(report, qa_by_id)
    print(f"Created: {TECHNICAL_REPORT_PATH}")
    print(f"Created: {TEST_REPORT_PATH}")
    print(f"Created: {QA_OVERVIEW_PATH}")


if __name__ == "__main__":
    main()
