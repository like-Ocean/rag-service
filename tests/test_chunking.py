import numpy as np
import pytest
from pydantic import ValidationError

from core.config import settings
from helpers.chunking_eval import _contains_required_fact, _normalized_tokens, evaluate_strategy
from helpers.text_clean import clean_text, split_by_strategy, split_text
from schemas.rag import AskRequest
from service.generation_service import build_prompt


def test_top_k_must_be_at_least_one():
    with pytest.raises(ValidationError):
        AskRequest(query="test query", course_id="course1", top_k=0)


def test_prompt_chunk_limit_is_configurable(monkeypatch):
    monkeypatch.setattr(settings, "CONTEXT_PER_CHUNK", 5)

    prompt = build_prompt("question", [{"doc_id": "doc", "page": 1, "text": "abcdefgh"}])

    assert "abcde" in prompt
    assert "abcdefgh" not in prompt


def test_required_fact_matching_treats_russian_yo_as_e():
    assert _contains_required_fact(_normalized_tokens("Абсолютный приоритет — надёжность."), "надежность")


def test_semantic_chunking_preserves_numbered_list_items():
    text = clean_text(
        "Вопросы для самоконтроля\n"
        "1. Что такое сущность?\n"
        "2. Чем сущность отличается от намерения?\n"
        "3. Приведите примеры сущностей."
    )

    chunks = split_text(text, chunk_size=100, overlap=0, strategy="semantic")
    joined = "\n".join(chunks)

    assert "1. Что такое сущность?" in joined
    assert "2. Чем сущность отличается от намерения?" in joined
    assert "3. Приведите примеры сущностей." in joined
    assert "Вопросы для самоконтроля" in joined


def test_paragraph_strategy_keeps_list_items_as_individual_blocks():
    text = "1. Первый пункт списка.\n2. Второй пункт списка.\n3. Третий пункт списка."

    chunks = split_by_strategy(text, "paragraphs_1", chunk_size=100)

    assert chunks == [
        "1. Первый пункт списка.",
        "2. Второй пункт списка.",
        "3. Третий пункт списка.",
    ]


def test_paragraph_strategies_support_one_through_five_blocks():
    text = "\n\n".join(f"Абзац {number}." for number in range(1, 6))

    for paragraph_count in range(1, 6):
        chunks = split_by_strategy(
            text,
            f"paragraphs_{paragraph_count}",
            chunk_size=100,
        )
        assert len(chunks) == (5 + paragraph_count - 1) // paragraph_count
        assert "Абзац 1." in chunks[0]
        assert "Абзац 5." in chunks[-1]


def test_sections_or_paragraphs_keeps_short_sections_together():
    text = "1.1 Первый раздел\n\nПервый абзац.\n\nВторой абзац.\n\n1.2 Второй раздел\n\nТретий абзац."

    chunks = split_by_strategy(text, "sections_or_paragraphs_3", chunk_size=100)

    assert len(chunks) == 2
    assert "Первый абзац." in chunks[0]
    assert "Второй абзац." in chunks[0]
    assert "Третий абзац." in chunks[1]


def test_recursive_strategy_splits_oversized_text_at_finer_boundaries():
    text = "Первое длинное предложение. Второе длинное предложение. Третье длинное предложение."

    chunks = split_text(text, chunk_size=5, overlap=0, strategy="recursive")

    assert len(chunks) > 1
    assert all(len(chunk) <= 20 for chunk in chunks)
    joined = " ".join(chunks)
    assert "Первое" in joined
    assert "Второе" in joined
    assert "Третье" in joined


def test_token_window_strategy_does_not_split_an_oversized_paragraph():
    paragraph = "Это один цельный абзац, который превышает очень маленький лимит чанка."

    chunks = split_by_strategy(paragraph, "token_window_no_split", chunk_size=2)

    assert chunks == [paragraph]


def test_paragraph_overlap_repeats_the_previous_logical_block():
    text = "Первый абзац здесь.\n\nВторой абзац здесь.\n\nТретий абзац здесь."

    chunks = split_by_strategy(text, "paragraph_overlap", chunk_size=5)

    assert len(chunks) == 3
    assert "Первый абзац здесь." in chunks[0]
    assert "Первый абзац здесь." in chunks[1]
    assert "Второй абзац здесь." in chunks[1]
    assert "Второй абзац здесь." in chunks[2]
    assert "Третий абзац здесь." in chunks[2]


def test_paragraph_overlap_is_available_as_runtime_chunking_strategy():
    text = "Первый абзац.\n\nВторой абзац.\n\nТретий абзац."

    chunks = split_text(text, chunk_size=5, overlap=100, strategy="paragraph_overlap")

    assert len(chunks) == 3
    assert "Первый абзац." in chunks[1]
    assert "Второй абзац." in chunks[2]


def test_evaluator_calculates_page_recall_at_k():
    chunks = [
        {"doc_id": "lecture.pdf", "page": 1, "text": "irrelevant"},
        {"doc_id": "lecture.pdf", "page": 2, "text": "relevant"},
        {"doc_id": "lecture.pdf", "page": 3, "text": "also relevant"},
    ]
    embeddings = np.array([[0.0, 0.0], [1.0, 0.0], [0.8, 0.2]])
    rows = [{"question": "question", "gold_doc": "lecture.pdf", "gold_pages": [2, 3]}]
    question_embeddings = np.array([[1.0, 0.0]])

    result = evaluate_strategy(chunks, embeddings, rows, question_embeddings, top_k=1)

    assert result["recall_at_k"] == 0.5


def test_evaluator_reports_gold_page_and_required_fact_coverage():
    chunks = [
        {"doc_id": "guide.pdf", "page": 1, "text": "Unrelated page."},
        {"doc_id": "guide.pdf", "page": 2, "text": "Планируется 80 тыс. приборов учета."},
        {"doc_id": "guide.pdf", "page": 3, "text": "Another page."},
    ]
    embeddings = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    rows = [
        {
            "question": "Сколько приборов учета планируется?",
            "gold_doc": "guide.pdf",
            "gold_pages": [2],
            "required_facts": ["80", "подстанц"],
        }
    ]

    result = evaluate_strategy(chunks, embeddings, rows, np.array([[1.0, 0.0]]), top_k=1)

    assert result["recall_at_k"] == 1.0
    assert result["hit_rate_at_k"] == 1.0
    assert result["required_fact_coverage_at_k"] == 0.5
    assert result["complete_evidence_hit_rate_at_k"] == 0.0
    assert result["questions"][0]["missing_required_facts"] == ["подстанц"]
    assert result["questions"][0]["retrieved_sources"] == [
        {"doc_id": "guide.pdf", "page": 2}
    ]
