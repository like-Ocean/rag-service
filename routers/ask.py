import logging
import re
from time import perf_counter

from fastapi import APIRouter, Depends

from core.config import settings
from core.limits import MAX_ANSWER_SOURCES
from core.moderation import (
    INPUT_PROFANITY_MESSAGE,
    MASKED_DOCUMENT_TITLE,
    REDACTED_PROFANITY_MARKER,
    mask_profanity,
    sanitize_profanity,
)
from core.security import verify_service_token
from schemas.rag import AskRequest, AskResponse, Source
from service.citation_service import select_cited_chunks
from service.generation_service import generate_answer
from service.retrieval_service import retrieve

router = APIRouter(prefix="/ask", tags=["ask"])
logger = logging.getLogger(__name__)


@router.post("", response_model=AskResponse, dependencies=[Depends(verify_service_token)])
async def ask(data: AskRequest):
    generation_query = sanitize_profanity(data.query)
    retrieval_query = re.sub(
        r"\s+",
        " ",
        generation_query.replace(REDACTED_PROFANITY_MARKER, " "),
    ).strip()
    if generation_query != data.query and not re.search(
        r"[a-zа-яё0-9]{4,}", retrieval_query, flags=re.IGNORECASE
    ):
        return AskResponse(answer=INPUT_PROFANITY_MESSAGE, sources=[])

    started = perf_counter()
    top_k = min(data.top_k if data.top_k is not None else settings.TOP_K, MAX_ANSWER_SOURCES)
    try:
        chunks = retrieve(
            retrieval_query, data.course_id, top_k, data.mode,
            author=data.author,
            publish_date_from=data.publish_date_from,
            publish_date_to=data.publish_date_to,
            keywords=data.keywords,
        )[:top_k]
        answer = await generate_answer(generation_query, chunks)
        answer, cited_chunks = select_cited_chunks(answer, chunks)
    except Exception:
        logger.exception("RAG request failed")
        raise

    logger.info(
        "RAG request completed mode=%s retrieved=%d provider=%s duration_ms=%d",
        data.mode or settings.SEARCH_MODE,
        len(chunks),
        settings.LLM_PROVIDER,
        round((perf_counter() - started) * 1000),
    )
    sources = [
        Source(
            doc=mask_profanity(
                str(c.get("doc_title") or c.get("doc_id", "")),
                fallback=MASKED_DOCUMENT_TITLE,
            ),
            page=int(c.get("page", 0)),
            fragment=mask_profanity(c["text"][:500]),
        )
        for c in cited_chunks
    ]
    return AskResponse(answer=answer, sources=sources)
