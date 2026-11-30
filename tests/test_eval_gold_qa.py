import asyncio
import importlib.util
from pathlib import Path

from core.config import settings
from service import generation_service

spec = importlib.util.spec_from_file_location(
    "eval_gold_qa",
    Path(__file__).resolve().parents[1] / "scripts" / "eval_gold_qa.py",
)
assert spec is not None and spec.loader is not None
eval_gold_qa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_gold_qa)


class FakeEmbeddings(list):
    def tolist(self):
        return list(self)


class FakeModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return FakeEmbeddings([[1.0, 0.0] for _ in texts])


class FakeCollection:
    def __init__(self):
        self.add_calls = []

    def add(self, **kwargs):
        self.add_calls.append(kwargs)


def test_index_pdf_in_batches_bounds_embedding_and_chroma_batches(tmp_path, monkeypatch):
    pdf_path = tmp_path / "validation.pdf"
    pdf_path.write_bytes(b"test pdf bytes")
    parse_calls = []
    monkeypatch.setattr(
        eval_gold_qa,
        "parse_document",
        lambda raw, filename, mime_type: parse_calls.append(filename) or [(1, "page text")],
    )
    monkeypatch.setattr(
        eval_gold_qa,
        "split_by_strategy",
        lambda text, **kwargs: [f"chunk-{index}" for index in range(5)],
    )
    model = FakeModel()
    collection = FakeCollection()

    indexed = eval_gold_qa.index_pdf_in_batches(
        pdf_path,
        collection,
        model,
        strategy="paragraph_overlap",
        chunk_size=500,
        overlap=100,
        embedding_batch_size=2,
        chroma_add_batch_size=2,
    )

    assert indexed == 5
    assert parse_calls == ["validation.pdf"]
    assert [len(call["ids"]) for call in collection.add_calls] == [2, 2, 1]
    assert [len(texts) for texts, _ in model.calls] == [2, 2, 1]
    assert all(kwargs["batch_size"] == 2 for _, kwargs in model.calls)
    assert [
        chunk_id
        for call in collection.add_calls
        for chunk_id in call["ids"]
    ] == [f"validation.pdf:::{index}" for index in range(5)]
    assert all(
        metadata["course_id"] == "gold-validation"
        for call in collection.add_calls
        for metadata in call["metadatas"]
    )


def test_generation_reports_faithfulness_verdict(monkeypatch):
    monkeypatch.setattr(settings, "FAITHFULNESS_CHECK_ENABLED", True)

    async def supported_llm(prompt, system_prompt=generation_service.SYSTEM_INSTRUCTIONS):
        if system_prompt == generation_service.FAITHFULNESS_SYSTEM_INSTRUCTIONS:
            return "SUPPORTED"
        return "Ответ по источнику [S1]."

    monkeypatch.setattr(generation_service, "_ask_llm", supported_llm)
    supported = asyncio.run(
        generation_service.generate_answer_with_status(
            "Вопрос?", [{"doc_id": "doc", "page": 1, "text": "Факт."}]
        )
    )
    assert supported == ("Ответ по источнику [S1].", "supported")

    async def unsupported_llm(prompt, system_prompt=generation_service.SYSTEM_INSTRUCTIONS):
        if system_prompt == generation_service.FAITHFULNESS_SYSTEM_INSTRUCTIONS:
            return "UNSUPPORTED"
        return "Неподтверждённый ответ [S1]."

    monkeypatch.setattr(generation_service, "_ask_llm", unsupported_llm)
    unsupported = asyncio.run(
        generation_service.generate_answer_with_status(
            "Вопрос?", [{"doc_id": "doc", "page": 1, "text": "Факт."}]
        )
    )
    assert unsupported == ("У меня недостаточно информации", "unsupported")
