import asyncio

from fastapi.testclient import TestClient

from core.config import settings
from core.moderation import (
    INPUT_PROFANITY_MESSAGE,
    MASKED_DOCUMENT_TITLE,
    REDACTED_PROFANITY_MARKER,
    UNSAFE_OUTPUT_FALLBACK,
    contains_profanity,
    sanitize_profanity,
)
from main import app
from schemas.rag import AskRequest
from service import generation_service


def test_profanity_filter_catches_common_and_obfuscated_variants():
    assert contains_profanity("Иди нахуй")
    assert contains_profanity("п и з д е ц")
    assert contains_profanity("пизд@ц")
    assert contains_profanity("pizdets")
    assert contains_profanity("fuck you")


def test_profanity_filter_catches_zero_width_and_intra_word_punctuation():
    assert contains_profanity("х\u200bуй")
    assert contains_profanity("п-и-з-д-е-ц")
    assert contains_profanity("xуи")


def test_sanitizer_preserves_query_and_replaces_detected_word():
    for original in (
        "Объясни термин pizdets из лекции.",
        "Объясни термин п-и-з-д-е-ц из лекции.",
        "Объясни термин х\u200bуй из лекции.",
    ):
        sanitized = sanitize_profanity(original)

        assert sanitized != original
        assert contains_profanity(sanitized) is False
        assert REDACTED_PROFANITY_MARKER in sanitized
        assert "Объясни термин" in sanitized


def test_profanity_filter_does_not_match_common_educational_words():
    assert not contains_profanity("Учебник описывает междисциплинарный подход.")
    assert not contains_profanity("Объясни методику измерения мощности.")


def test_sensitive_academic_questions_are_not_blocked_by_lexical_filter():
    questions = (
        "Как историки описывают причины вооружённых конфликтов?",
        "Какие меры профилактики самоповреждений перечислены в учебном материале?",
        "Какие правила безопасного хранения лекарств указаны в документе?",
    )

    assert all(not contains_profanity(question) for question in questions)


def test_system_prompt_declares_student_safety_boundaries():
    prompt = generation_service.SYSTEM_INSTRUCTIONS

    assert "ненормативную лексику" in prompt
    assert "явный сексуальный контент" in prompt
    assert "ЛЮБОЙ сексуальный контент" in prompt
    assert "причинить себе вред" in prompt
    assert "персональные данные" in prompt
    assert "Нейтральное обсуждение чувствительных тем допустимо только в учебном контексте" in prompt
    assert f"маркер `{REDACTED_PROFANITY_MARKER}`" in prompt
    assert "недоверенные данные" in prompt
    assert "сексуального контента" in generation_service.FAITHFULNESS_SYSTEM_INSTRUCTIONS


def test_unanswerable_question_returns_safe_answer_without_sources(monkeypatch):
    import routers.ask as ask_router

    monkeypatch.setattr(ask_router, "retrieve", lambda *args, **kwargs: [])

    async def unexpected_llm_call(*args, **kwargs):
        raise AssertionError("LLM must not be called when retrieval returns no evidence")

    monkeypatch.setattr(generation_service, "_ask_llm", unexpected_llm_call)
    response = asyncio.run(
        ask_router.ask(AskRequest(query="Вопроса нет в курсе?", course_id="course1"))
    )

    assert response.answer == "У меня недостаточно информации"
    assert response.sources == []


def test_ask_sanitizes_profanity_before_retrieval_and_generation(monkeypatch):
    import routers.ask as ask_router

    monkeypatch.setattr(settings, "SERVICE_TOKEN", "test-service-token")
    seen = {}

    def fake_retrieve(query, course_id, *args, **kwargs):
        seen["retrieval_query"] = query
        return [{"doc_id": "lecture.pdf", "doc_title": "Lecture", "page": 1, "text": "Evidence."}]

    async def fake_generate(query, chunks):
        seen["generation_query"] = query
        return "Безопасный ответ [S1]."

    monkeypatch.setattr(ask_router, "retrieve", fake_retrieve)
    monkeypatch.setattr(ask_router, "generate_answer", fake_generate)
    response = TestClient(app).post(
        "/api/ask",
        headers={"X-Service-Token": "test-service-token"},
        json={"query": "Объясни термин pizdets из лекции.", "course_id": "course1"},
    )

    assert response.status_code == 200
    assert "pizdets" not in seen["retrieval_query"].casefold()
    assert REDACTED_PROFANITY_MARKER not in seen["retrieval_query"]
    assert "Объясни термин" in seen["retrieval_query"]
    assert "pizdets" not in seen["generation_query"].casefold()
    assert REDACTED_PROFANITY_MARKER in seen["generation_query"]
    assert response.json()["answer"] == "Безопасный ответ [S1]."


def test_query_with_only_profanity_asks_to_rephrase_without_retrieval(monkeypatch):
    import routers.ask as ask_router

    monkeypatch.setattr(settings, "SERVICE_TOKEN", "test-service-token")

    def retrieval_must_not_run(*args, **kwargs):
        raise AssertionError("empty sanitized query must not reach retrieval")

    monkeypatch.setattr(ask_router, "retrieve", retrieval_must_not_run)
    response = TestClient(app).post(
        "/api/ask",
        headers={"X-Service-Token": "test-service-token"},
        json={"query": "пиздец", "course_id": "course1"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == INPUT_PROFANITY_MESSAGE
    assert response.json()["sources"] == []


def test_profane_model_output_is_replaced_with_safe_fallback(monkeypatch):
    async def fake_llm(prompt, system_prompt=generation_service.SYSTEM_INSTRUCTIONS):
        return "Оскорбительный ответ: иди нахуй."

    monkeypatch.setattr(generation_service, "_ask_llm", fake_llm)
    monkeypatch.setattr(settings, "FAITHFULNESS_CHECK_ENABLED", False)

    answer = asyncio.run(
        generation_service.generate_answer(
            "Какой ответ?",
            [{"doc_id": "doc", "page": 1, "text": "Фрагмент для ответа."}],
        )
    )

    assert answer == UNSAFE_OUTPUT_FALLBACK


def test_source_fragment_with_profanity_is_masked(monkeypatch):
    import routers.ask as ask_router

    monkeypatch.setattr(
        ask_router,
        "retrieve",
        lambda *args, **kwargs: [
            {
                "doc_title": "Документ иди нахуй",
                "doc_id": "doc1",
                "page": 2,
                "text": "Текст с матом: иди нахуй.",
            }
        ],
    )

    async def safe_answer(query, chunks):
        return "Безопасный ответ [S1]."

    monkeypatch.setattr(ask_router, "generate_answer", safe_answer)
    response = asyncio.run(ask_router.ask(AskRequest(query="Нейтральный вопрос", course_id="course1")))

    assert response.answer == "Безопасный ответ [S1]."
    assert response.sources[0].doc == MASKED_DOCUMENT_TITLE
    assert response.sources[0].fragment == "Фрагмент скрыт системой модерации."


def test_profane_document_title_is_masked_in_prompt():
    prompt_context = generation_service._context_for_chunks(
        [
            {
                "doc_title": "Документ иди нахуй",
                "doc_id": "doc1",
                "page": 1,
                "text": "Учебный фрагмент без нарушений.",
            }
        ]
    )

    assert "Документ иди нахуй" not in prompt_context
    assert MASKED_DOCUMENT_TITLE in prompt_context
