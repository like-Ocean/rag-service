"""Run the checked gold QA set through real retrieval and optional LLM paths.

EphemeralClient is the default. With --chroma-server, the script creates a new
validation-only collection and retains it; it never opens or deletes the
configured production collection.
"""

import argparse
import asyncio
import json
import re
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import chromadb
import httpx

from core.config import settings
from core.moderation import MASKED_DOCUMENT_TITLE, mask_profanity
from core.runtime_config import runtime_config_store
from helpers.chunking_eval import _contains_required_fact, _normalized_tokens
from helpers.metadata import serialize_keywords
from helpers.text_clean import clean_text, drop_service_parts, split_by_strategy
from service import generation_service, retrieval_service
from service.document_parser import parse_document
from service.embeddings import BGEM3EmbeddingFunction, get_embedding_model


def load_questions(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not 10 <= len(rows) <= 15:
        raise ValueError(f"expected 10–15 QA rows, got {len(rows)}")
    return rows


def load_documents(path: Path) -> list[dict[str, Any]]:
    files = list_pdf_paths(path)
    documents = []
    for file in files:
        pages = parse_document(file.read_bytes(), file.name, "application/pdf")
        cleaned = [(number, clean_text(text)) for number, text in pages if text.strip()]
        documents.append({"id": file.name, "pages": drop_service_parts(cleaned)})
    if not documents:
        raise ValueError(f"No PDF documents found in {path}")
    return documents


def list_pdf_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.casefold() == ".pdf" else []
    return sorted(
        candidate for candidate in path.rglob("*") if candidate.suffix.casefold() == ".pdf"
    )


def _add_chunk_batch(
    collection: Any,
    model: Any,
    batch: list[dict[str, Any]],
    embedding_batch_size: int,
) -> None:
    texts = [chunk["text"] for chunk in batch]
    embeddings = model.encode(
        texts,
        batch_size=embedding_batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    collection.add(
        ids=[chunk["id"] for chunk in batch],
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=[chunk["metadata"] for chunk in batch],
    )


def index_pdf_in_batches(
    path: Path,
    collection: Any,
    model: Any,
    *,
    strategy: str,
    chunk_size: int,
    overlap: int,
    embedding_batch_size: int,
    chroma_add_batch_size: int,
) -> int:
    """Parse and index one PDF at a time, bounding model and Chroma request batches."""
    raw = path.read_bytes()
    pages = parse_document(raw, path.name, "application/pdf")
    del raw
    cleaned_pages = [(number, clean_text(text)) for number, text in pages if text.strip()]
    del pages
    cleaned = drop_service_parts(cleaned_pages)
    del cleaned_pages

    pending: list[dict[str, Any]] = []
    chunk_no = 0

    def flush() -> None:
        if pending:
            _add_chunk_batch(collection, model, pending, embedding_batch_size)
            pending.clear()

    for page_no, text in cleaned:
        for chunk_text in split_by_strategy(
            text,
            strategy=strategy,
            chunk_size=chunk_size,
            overlap=overlap,
        ):
            pending.append(
                {
                    "id": f"{path.name}:::{chunk_no}",
                    "text": chunk_text,
                    "metadata": {
                        "doc_id": path.name,
                        "doc_title": path.stem,
                        "course_id": "gold-validation",
                        "author": "",
                        "keywords": serialize_keywords([]),
                        "page": page_no,
                        "chunk_no": chunk_no,
                        "source_filename": path.name,
                    },
                }
            )
            chunk_no += 1
            if len(pending) >= chroma_add_batch_size:
                flush()
    flush()
    return chunk_no


def _load_cpu_embedding_model():
    import torch

    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return get_embedding_model(device="cpu")


def build_chunks(
    documents: list[dict[str, Any]], strategy: str, chunk_size: int, overlap: int
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for document in documents:
        document_chunk_no = 0
        for page, text in document["pages"]:
            for chunk_text in split_by_strategy(
                text,
                strategy=strategy,
                chunk_size=chunk_size,
                overlap=overlap,
            ):
                chunks.append(
                    {
                        "id": f"{document['id']}:::{document_chunk_no}",
                        "doc_id": document["id"],
                        "doc_title": Path(document["id"]).stem,
                        "course_id": "gold-validation",
                        "author": "",
                        "keywords": serialize_keywords([]),
                        "page": page,
                        "chunk_no": document_chunk_no,
                        "text": chunk_text,
                    }
                )
                document_chunk_no += 1
    return chunks


def _norm_name(value: str) -> str:
    return unicodedata.normalize("NFC", Path(value).name).casefold()


def _source_rows(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "source_no": index,
            "doc_id": chunk["doc_id"],
            "doc": mask_profanity(
                str(chunk.get("doc_title", chunk["doc_id"])),
                fallback=MASKED_DOCUMENT_TITLE,
            ),
            "page": int(chunk["page"]),
            "chunk_no": int(chunk["chunk_no"]),
        }
        for index, chunk in enumerate(chunks, start=1)
    ]


def _llm_preflight(provider: str, allow_cloud: bool) -> None:
    settings.LLM_PROVIDER = provider
    if provider == "openrouter":
        if not allow_cloud:
            raise RuntimeError(
                "OpenRouter sends the question and retrieved document excerpts outside this machine. "
                "Pass --allow-cloud only when that transfer is approved."
            )
        if not settings.OPENROUTER_API_KEY.strip():
            raise RuntimeError("OpenRouter API key is not configured; generation was not started.")
        return

    host = urlparse(str(settings.OLLAMA_BASE_URL)).hostname
    if host not in {"localhost", "127.0.0.1", "::1"}:
        raise RuntimeError("Gold QA generation only permits a local Ollama endpoint.")
    try:
        response = httpx.get(f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=3)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError("Local Ollama is not reachable; generation was not started.") from exc

    names = {model.get("name", "") for model in response.json().get("models", [])}
    if not any(name == settings.OLLAMA_MODEL or name.startswith(f"{settings.OLLAMA_MODEL}:") for name in names):
        raise RuntimeError("The configured local Ollama model is not available; generation was not started.")


def _citation_sources(answer: str, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cited_indexes = sorted({int(value) for value in re.findall(r"\[S(\d+)\]", answer)})
    return [sources[index - 1] for index in cited_indexes if 1 <= index <= len(sources)]


def _same_source_order(previous: list[dict[str, Any]], current: list[dict[str, Any]]) -> bool:
    keys = ("doc_id", "page", "chunk_no")
    return [tuple(source.get(key) for key in keys) for source in previous] == [
        tuple(source.get(key) for key in keys) for source in current
    ]


async def _generate(query: str, chunks: list[dict[str, Any]]) -> tuple[str, str]:
    return await generation_service.generate_answer_with_status(query, chunks)


def _markdown_value(value: Any) -> str:
    if value is None:
        return "—"
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def render_markdown_report(report: dict[str, Any]) -> str:
    metadata = report["metadata"]
    summary = report["summary"]
    lines = [
        "# Gold QA run report",
        "",
        f"- QA cases: {metadata['qa_cases']}",
        f"- Documents/chunks: {metadata['document_count']} / {metadata['chunks']}",
        f"- Chroma: {metadata['chroma_storage']} / `{metadata['chroma_collection']}` (kept={metadata['chroma_collection_kept']})",
        f"- Retrieval: {metadata['retrieval_mode']}, top-k={metadata['top_k']}",
        f"- Chunking: {metadata['strategy']}, size={metadata['chunk_size']}, effective overlap={metadata['effective_overlap']}",
        f"- Context per chunk: {metadata['context_per_chunk']} chars",
        f"- Embeddings: `{metadata['embedding_model']}`; PDF parser: `{metadata['pdf_parser']}`",
        f"- Generation requested: {metadata['generation_requested']}",
    ]
    if metadata["generation_requested"]:
        lines.extend(
            [
                f"- LLM: `{metadata['llm_provider']}` / `{metadata['llm_model']}`",
                f"- Faithfulness judge: {metadata['faithfulness_check_enabled']}",
            ]
        )
        if metadata["llm_provider"] == "openrouter":
            lines.append(
                "- **Privacy note:** questions and retrieved excerpts were sent to OpenRouter for this approved test."
            )

    lines.extend(
        [
            "",
            "## Aggregate metrics",
            "",
            f"- Gold page hit rate: {summary['gold_page_hit_rate']:.3f}",
            f"- Retrieved required-fact coverage: {summary['retrieved_fact_coverage']:.3f}",
            f"- Complete retrieved evidence rate: {summary['complete_retrieved_evidence_rate']:.3f}",
        ]
    )
    if metadata["generation_requested"]:
        lines.extend(
            [
                f"- Generated-answer complete-fact rate: {_markdown_value(summary['generation_complete_fact_rate'])}",
                f"- Generated answers citing the gold source/page: {_markdown_value(summary['cited_gold_source_rate'])}",
                (
                    f"- Faithfulness: {summary['faithfulness_checked_cases']} checked; "
                    f"supported rate={_markdown_value(summary['faithfulness_supported_rate'])}; "
                    f"unsupported={summary['faithfulness_unsupported_cases']}"
                ),
            ]
        )
        generated = [
            result for result in report["results"] if result["generation_status"] == "generated"
        ]
        auto_passes = [
            result for result in generated
            if (
                not result["missing_answer_facts"]
                and result["cited_gold_source_hit"]
                and (
                    not metadata["faithfulness_check_enabled"]
                    or result["faithfulness_status"] == "supported"
                )
            )
        ]
        lines.extend(
            [
                "",
                "## Run assessment",
                "",
                (
                    f"Automated fact+citation"
                    f"{'/faithfulness' if metadata['faithfulness_check_enabled'] else ''} check: "
                    f"{len(auto_passes)}/"
                    f"{metadata['qa_cases']} cases passed. The proposed bar is 15/15; "
                    "manual review is still required before customer acceptance."
                ),
            ]
        )
        for result in generated:
            if result not in auto_passes:
                lines.append(
                    f"- **{result['id']}**: missing answer facts="
                    f"{_markdown_value(', '.join(result['missing_answer_facts']) or 'none')}; "
                    f"cited gold source/page={_markdown_value(result['cited_gold_source_hit'])}."
                )

    lines.extend(
        [
            "",
            "## Per-question results",
            "",
            "| ID | Gold source/page | Expected answer | Retrieved sources | Retrieved facts | Missing retrieved facts | Generated answer | Missing answer facts | Cited gold page | Faithfulness | Status |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for result in report["results"]:
        gold = f"{result['gold_doc']} p.{','.join(map(str, result['gold_pages']))}"
        sources = ", ".join(
            f"{source['doc_id']} p.{source['page']} (S{source['source_no']})"
            for source in result["retrieved_sources"]
        ) or "—"
        retrieved_facts = f"{len(result['retrieved_facts'])}/{len(result['required_facts'])}"
        missing_retrieved = ", ".join(result["missing_retrieved_facts"]) or "none"
        if result["generation_status"] == "not_requested":
            answer_status, missing_answer_facts, cited_hit, faithfulness = "RETRIEVAL ONLY", "—", "—", "—"
        elif result["generation_status"] == "error":
            answer_status = f"ERROR: {result['generation_error']}"
            missing_answer_facts, cited_hit, faithfulness = "—", "—", "—"
        elif result["generation_status"] == "skipped_after_previous_error":
            answer_status, missing_answer_facts, cited_hit, faithfulness = "SKIPPED AFTER ERROR", "—", "—", "—"
        else:
            missing_answer_facts = ", ".join(result["missing_answer_facts"]) or "none"
            cited_hit = "yes" if result["cited_gold_source_hit"] else "no"
            faithfulness = result["faithfulness_status"] or "—"
            answer_status = (
                "AUTO-CHECK PASS"
                if not result["missing_answer_facts"] and result["cited_gold_source_hit"]
                else "REVIEW"
            )
        cells = [
            result["id"],
            gold,
            result["expected_answer"],
            sources,
            retrieved_facts,
            missing_retrieved,
            result["generated_answer"],
            missing_answer_facts,
            cited_hit,
            faithfulness,
            answer_status,
        ]
        lines.append("| " + " | ".join(_markdown_value(cell) for cell in cells) + " |")

    lines.extend(
        [
            "",
            "> `AUTO-CHECK PASS` checks required fact markers and the gold citation only; final acceptance still requires manual review for unsupported additions and wording.",
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    runtime_config_store.public_config()
    settings.PDF_PARSER = args.pdf_parser
    settings.CONTEXT_PER_CHUNK = args.context_per_chunk
    settings.CHUNK_STRATEGY = args.strategy
    settings.CHUNK_SIZE = args.chunk_size
    settings.CHUNK_OVERLAP = args.overlap
    if args.generate:
        if args.llm_model:
            if args.provider == "openrouter":
                settings.OPENROUTER_MODEL = args.llm_model
            else:
                settings.OLLAMA_MODEL = args.llm_model
        _llm_preflight(args.provider, args.allow_cloud)
        settings.FAITHFULNESS_CHECK_ENABLED = args.faithfulness_check

    rows = load_questions(args.qa)
    resume_report = None
    resume_metadata = None
    previous_results: dict[str, dict[str, Any]] = {}
    if args.resume_report:
        if not args.chroma_server:
            raise ValueError("--resume-report requires --chroma-server")
        resume_report = json.loads(args.resume_report.read_text(encoding="utf-8"))
        resume_metadata = resume_report["metadata"]
        if resume_metadata.get("chroma_storage") != "http-server":
            raise ValueError("Resume report does not reference an HTTP Chroma collection")
        if not resume_metadata.get("chroma_collection", "").startswith("moodle_validation_qa_"):
            raise ValueError("Resume is restricted to validation collections; production is never opened")
        expected_metadata = {
            "strategy": args.strategy,
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
            "context_per_chunk": args.context_per_chunk,
            "retrieval_mode": args.mode,
            "top_k": args.top_k,
            "embedding_model": settings.EMBEDDING_MODEL,
            "pdf_parser": args.pdf_parser,
            "generation_requested": args.generate,
            "llm_provider": settings.LLM_PROVIDER if args.generate else None,
            "llm_model": (
                settings.OPENROUTER_MODEL
                if args.generate and args.provider == "openrouter"
                else settings.OLLAMA_MODEL if args.generate else None
            ),
            "faithfulness_check_enabled": settings.FAITHFULNESS_CHECK_ENABLED if args.generate else None,
        }
        mismatches = {
            key: (resume_metadata.get(key), value)
            for key, value in expected_metadata.items()
            if resume_metadata.get(key) != value
        }
        if mismatches:
            raise ValueError(f"Resume report settings do not match this run: {mismatches}")
        previous_results = {result["id"]: result for result in resume_report["results"]}
        if set(previous_results) != {row["id"] for row in rows}:
            raise ValueError("Resume report QA case IDs do not match the current acceptance set")
        if any(previous_results[row["id"]]["question"] != row["question"] for row in rows):
            raise ValueError("Resume report question wording differs from the current acceptance set")

    pdf_paths = list_pdf_paths(args.docs)
    if not pdf_paths:
        raise ValueError(f"No PDF documents found in {args.docs}")
    document_names = [path.name.casefold() for path in pdf_paths]
    if len(document_names) != len(set(document_names)):
        raise ValueError("PDF basenames must be unique in the validation set")

    if args.chroma_server:
        client = chromadb.HttpClient(host=settings.CHROMA_HOST, port=settings.CHROMA_PORT)
        client.heartbeat()
        collection_name = (
            resume_metadata["chroma_collection"]
            if resume_metadata
            else f"moodle_validation_qa_{uuid4().hex}"
        )
    else:
        client = chromadb.EphemeralClient()
        collection_name = f"gold_qa_validation_{uuid4().hex}"

    model = _load_cpu_embedding_model()
    if resume_metadata:
        if len(pdf_paths) != resume_metadata["document_count"]:
            raise ValueError("Resume report document count does not match the validation set")
        collection = client.get_collection(
            name=collection_name,
            embedding_function=BGEM3EmbeddingFunction(),
        )
        chunks_count = collection.count()
        if chunks_count != resume_metadata["chunks"]:
            raise ValueError(
                f"Resume collection has {chunks_count} chunks; report expects {resume_metadata['chunks']}"
            )
        document_count = resume_metadata["document_count"]
        print(
            f"Reusing retained validation collection {collection_name} "
            f"({chunks_count} chunks); no indexing or deletion will occur.",
            flush=True,
        )
    else:
        collection = client.create_collection(
            name=collection_name,
            embedding_function=BGEM3EmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )
        if args.chroma_server:
            print(f"Validation collection created and will be retained: {collection_name}", flush=True)
        chunks_count = 0
        for index, document_path in enumerate(pdf_paths, start=1):
            indexed = index_pdf_in_batches(
                document_path,
                collection,
                model,
                strategy=args.strategy,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
                embedding_batch_size=args.embedding_batch_size,
                chroma_add_batch_size=args.chroma_add_batch_size,
            )
            chunks_count += indexed
            print(
                f"Indexed PDF {index}/{len(pdf_paths)}: {document_path.name} ({indexed} chunks)",
                flush=True,
            )
        document_count = len(pdf_paths)
        if chunks_count == 0:
            raise ValueError("Selected chunk configuration produced no chunks")
    previous_collection_getter = retrieval_service.get_collection
    previous_reranker_setting = settings.RERANKER_ENABLED
    retrieval_service.get_collection = lambda: collection
    settings.RERANKER_ENABLED = False
    try:
        results = []
        generation_reused_cases = 0
        for row_index, row in enumerate(rows, start=1):
            retrieved = retrieval_service.retrieve(
                row["question"],
                course_id="gold-validation",
                top_k=args.top_k,
                mode=args.mode,
            )
            sources = _source_rows(retrieved)
            gold_doc = _norm_name(row["gold_doc"])
            gold_pages = {int(page) for page in row["gold_pages"]}
            page_hit = any(
                _norm_name(source["doc_id"]) == gold_doc and source["page"] in gold_pages
                for source in sources
            )
            retrieved_tokens = _normalized_tokens(" ".join(chunk["text"] for chunk in retrieved))
            matched_facts = [
                fact for fact in row.get("required_facts", [])
                if _contains_required_fact(retrieved_tokens, fact)
            ]
            generation_error = None
            generated = None
            faithfulness_status = None
            generation_status = "not_requested"
            if args.generate:
                previous_result = previous_results.get(row["id"])
                previous_faithfulness = (previous_result or {}).get("faithfulness_status")
                faithfulness_complete = (
                    previous_faithfulness in {"supported", "unsupported"}
                    if args.faithfulness_check
                    else previous_faithfulness in {"not_checked", "blocked_by_moderation"}
                )
                if (
                    previous_result
                    and previous_result.get("generation_status") == "generated"
                    and faithfulness_complete
                    and _same_source_order(previous_result.get("retrieved_sources", []), sources)
                ):
                    generated = previous_result["generated_answer"]
                    faithfulness_status = previous_faithfulness
                    generation_status = "generated"
                    generation_reused_cases += 1
                    print(
                        f"QA {row_index}/{len(rows)} {row['id']}: reusing matching answer and faithfulness verdict",
                        flush=True,
                    )
                else:
                    try:
                        print(
                            f"QA {row_index}/{len(rows)} {row['id']}: generating and checking faithfulness",
                            flush=True,
                        )
                        generated, faithfulness_status = asyncio.run(
                            _generate(row["question"], retrieved)
                        )
                        generation_status = "generated"
                    except Exception as exc:  # noqa: BLE001 - retain per-case error status in the report
                        generation_error = type(exc).__name__
                        generation_status = "error"
                        print(
                            f"QA {row_index}/{len(rows)} {row['id']}: {generation_error}; continuing",
                            flush=True,
                        )
            cited = _citation_sources(generated or "", sources)
            answer_tokens = _normalized_tokens(generated or "")
            answer_facts = (
                [
                    fact for fact in row.get("required_facts", [])
                    if _contains_required_fact(answer_tokens, fact)
                ]
                if generated is not None else None
            )
            results.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "expected_answer": row["expected_answer"],
                    "gold_doc": row["gold_doc"],
                    "gold_pages": sorted(gold_pages),
                    "retrieved_sources": sources,
                    "gold_page_hit": page_hit,
                    "required_facts": row.get("required_facts", []),
                    "retrieved_facts": matched_facts,
                    "missing_retrieved_facts": [
                        fact for fact in row.get("required_facts", []) if fact not in matched_facts
                    ],
                    "generated_answer": generated,
                    "answer_facts": answer_facts if args.generate else None,
                    "missing_answer_facts": [
                        fact for fact in row.get("required_facts", []) if fact not in answer_facts
                    ] if answer_facts is not None else None,
                    "cited_sources": cited if generated is not None else None,
                    "cited_gold_source_hit": any(
                        _norm_name(source["doc_id"]) == gold_doc and source["page"] in gold_pages
                        for source in cited
                    ) if generated is not None else None,
                    "faithfulness_status": faithfulness_status,
                    "generation_status": generation_status,
                    "generation_error": generation_error,
                }
            )
            if not args.generate:
                print(f"QA {row_index}/{len(rows)} {row['id']}: retrieval complete", flush=True)
    finally:
        retrieval_service.get_collection = previous_collection_getter
        settings.RERANKER_ENABLED = previous_reranker_setting

    total = len(results)
    generated_results = [
        result for result in results if result["generation_status"] == "generated"
    ]
    return {
        "metadata": {
            "qa_cases": total,
            "document_count": document_count,
            "chunks": chunks_count,
            "chroma_storage": "http-server" if args.chroma_server else "ephemeral-local",
            "chroma_collection": collection_name,
            "chroma_collection_kept": bool(args.chroma_server),
            "strategy": args.strategy,
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
            "effective_overlap": (
                "one logical block" if args.strategy == "paragraph_overlap"
                else f"{args.overlap} approximate tokens"
            ),
            "top_k": args.top_k,
            "context_per_chunk": settings.CONTEXT_PER_CHUNK,
            "retrieval_mode": args.mode,
            "generation_requested": args.generate,
            "llm_provider": settings.LLM_PROVIDER if args.generate else None,
            "llm_model": (
                settings.OPENROUTER_MODEL
                if args.generate and args.provider == "openrouter"
                else settings.OLLAMA_MODEL if args.generate else None
            ),
            "faithfulness_check_enabled": settings.FAITHFULNESS_CHECK_ENABLED if args.generate else None,
            "embedding_batch_size": args.embedding_batch_size if args.chroma_server else None,
            "chroma_add_batch_size": args.chroma_add_batch_size if args.chroma_server else None,
            "resumed_from": str(args.resume_report) if args.resume_report else None,
            "reused_generation_cases": generation_reused_cases,
            "embedding_model": settings.EMBEDDING_MODEL,
            "pdf_parser": settings.PDF_PARSER,
            "search_mode": args.mode,
            "reranker_enabled": False,
        },
        "summary": {
            "gold_page_hit_rate": sum(result["gold_page_hit"] for result in results) / total,
            "retrieved_fact_coverage": sum(
                len(result["retrieved_facts"]) / max(1, len(result["required_facts"]))
                for result in results
            ) / total,
            "complete_retrieved_evidence_rate": sum(
                not result["missing_retrieved_facts"] for result in results
            ) / total,
            "generation_complete_fact_rate": (
                sum(not result["missing_answer_facts"] for result in generated_results)
                / len(generated_results)
                if generated_results else None
            ),
            "cited_gold_source_rate": (
                sum(bool(result["cited_gold_source_hit"]) for result in generated_results)
                / len(generated_results)
                if generated_results else None
            ),
            "faithfulness_checked_cases": sum(
                result["faithfulness_status"] in {"supported", "unsupported"}
                for result in results
            ),
            "faithfulness_supported_rate": (
                sum(result["faithfulness_status"] == "supported" for result in results)
                / sum(
                    result["faithfulness_status"] in {"supported", "unsupported"}
                    for result in results
                )
                if any(
                    result["faithfulness_status"] in {"supported", "unsupported"}
                    for result in results
                ) else None
            ),
            "faithfulness_unsupported_cases": sum(
                result["faithfulness_status"] == "unsupported" for result in results
            ),
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the gold QA set through RAG retrieval and local LLM")
    parser.add_argument("--qa", required=True, type=Path)
    parser.add_argument("--docs", required=True, type=Path)
    parser.add_argument("--strategy", default=settings.CHUNK_STRATEGY)
    parser.add_argument("--chunk-size", type=int, default=settings.CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=settings.CHUNK_OVERLAP)
    parser.add_argument("--top-k", type=int, default=settings.TOP_K)
    parser.add_argument("--context-per-chunk", type=int, default=3200)
    parser.add_argument("--mode", choices=("dense", "bm25", "hybrid"), default="hybrid")
    parser.add_argument(
        "--pdf-parser",
        choices=("pymupdf", "pix2text", "auto"),
        default="pymupdf",
        help="PDF parser used for this run (default: pymupdf; avoids implicit OCR downloads)",
    )
    parser.add_argument(
        "--chroma-server",
        action="store_true",
        help="Index into a new collection on the configured Chroma HTTP server instead of EphemeralClient",
    )
    parser.add_argument(
        "--keep-chroma-collection",
        action="store_true",
        help="Deprecated compatibility flag; HTTP validation collections are always retained",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=4,
        help="Maximum local embedding batch size for HTTP Chroma indexing (default: 4)",
    )
    parser.add_argument(
        "--chroma-add-batch-size",
        type=int,
        default=32,
        help="Maximum chunks sent per Chroma add request (default: 32)",
    )
    parser.add_argument(
        "--resume-report",
        type=Path,
        help="Reuse a matching retained validation collection and completed generations from a prior report",
    )
    parser.add_argument(
        "--provider",
        choices=("ollama", "openrouter"),
        default=settings.LLM_PROVIDER,
        help="LLM provider used only with --generate",
    )
    parser.add_argument(
        "--llm-model",
        help="Optional model override for this test run; do not pass API keys here",
    )
    parser.add_argument(
        "--allow-cloud",
        action="store_true",
        help="Explicitly allow sending questions/retrieved excerpts to OpenRouter",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate answers using the selected provider; OpenRouter requires --allow-cloud",
    )
    parser.add_argument(
        "--faithfulness-check",
        action="store_true",
        help="Run the extra LLM faithfulness call (more requests/tokens per question)",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--markdown-output", type=Path, help="Optional Markdown per-question report")
    args = parser.parse_args()
    if (
        args.chunk_size < 1
        or args.overlap < 0
        or args.top_k < 1
        or args.context_per_chunk < 1
        or args.embedding_batch_size < 1
        or args.chroma_add_batch_size < 1
    ):
        parser.error("chunk-size/top-k/context/batch sizes must be positive and overlap non-negative")

    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_markdown_report(report), encoding="utf-8")
    print(json.dumps(report["metadata"], ensure_ascii=False))
    print(json.dumps(report["summary"], ensure_ascii=False))
    print(f"Report saved to {args.output}")
    if args.markdown_output:
        print(f"Markdown report saved to {args.markdown_output}")


if __name__ == "__main__":
    main()
