import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np


def _gold_pages(row: dict[str, Any]) -> set[int]:
    values = row.get("gold_pages", [row.get("gold_page")])
    return {int(value) for value in values if value is not None}


def _matches_gold_doc(chunk_doc_id: str, gold_doc: str | None) -> bool:
    if not gold_doc:
        return True
    chunk_name = unicodedata.normalize("NFC", Path(chunk_doc_id).name).casefold()
    gold_name = unicodedata.normalize("NFC", Path(gold_doc).name).casefold()
    return chunk_name == gold_name


def _normalized_tokens(text: str) -> list[str]:
    normalized = (
        unicodedata.normalize("NFKC", text)
        .casefold()
        .replace("ё", "е")
        .replace("\u00ad", "")
    )
    normalized = re.sub(r"(?<=\w)-\s+(?=\w)", "", normalized)
    normalized = re.sub(r"[^\w\s]", " ", normalized, flags=re.UNICODE)
    return re.sub(r"\s+", " ", normalized).strip().split()


def _contains_required_fact(retrieved_tokens: list[str], fact: str) -> bool:
    fact_tokens = _normalized_tokens(fact)
    if not fact_tokens or len(fact_tokens) > len(retrieved_tokens):
        return False
    for start in range(len(retrieved_tokens) - len(fact_tokens) + 1):
        window = retrieved_tokens[start : start + len(fact_tokens)]
        if all(
            actual == expected
            or (expected.isalpha() and actual.startswith(expected))
            for actual, expected in zip(window, fact_tokens)
        ):
            return True
    return False


def evaluate_strategy(
    chunks: list[dict[str, Any]],
    chunk_embeddings: np.ndarray,
    question_rows: list[dict[str, Any]],
    question_embeddings: np.ndarray,
    top_k: int
) -> dict[str, Any]:
    if not chunks:
        return {"recall_at_k": 0.0, "questions": []}

    scores = question_embeddings @ chunk_embeddings.T
    recalls: list[float] = []
    page_hits: list[float] = []
    evidence_coverages: list[float] = []
    complete_evidence_hits: list[float] = []
    details: list[dict[str, Any]] = []
    for row, row_scores in zip(question_rows, scores):
        gold_pages = _gold_pages(row)
        gold_doc = row.get("gold_doc")
        relevant_pages = {
            (chunk["doc_id"], chunk["page"])
            for chunk in chunks
            if _matches_gold_doc(chunk["doc_id"], gold_doc) and chunk["page"] in gold_pages
        }
        if not relevant_pages:
            raise ValueError(
                f"No indexed chunk matches gold_doc={gold_doc!r}, gold_pages={sorted(gold_pages)}"
            )

        ranking = np.argsort(row_scores)[::-1][:top_k]
        found_pages = {
            (chunks[int(index)]["doc_id"], chunks[int(index)]["page"])
            for index in ranking
            if _matches_gold_doc(chunks[int(index)]["doc_id"], gold_doc)
            and chunks[int(index)]["page"] in gold_pages
        }
        recall = len(found_pages) / len(relevant_pages)
        recalls.append(recall)
        page_hit = float(bool(found_pages))
        page_hits.append(page_hit)
        top_chunks = [chunks[int(index)] for index in ranking]
        retrieved_sources: list[dict[str, Any]] = []
        seen_sources: set[tuple[str, int]] = set()
        for chunk in top_chunks:
            source_key = (chunk["doc_id"], int(chunk["page"]))
            if source_key not in seen_sources:
                seen_sources.add(source_key)
                retrieved_sources.append({"doc_id": source_key[0], "page": source_key[1]})
        retrieved_tokens = _normalized_tokens(" ".join(chunk["text"] for chunk in top_chunks))
        required_facts = row.get("required_facts", [])
        matched_facts = [
            fact for fact in required_facts if _contains_required_fact(retrieved_tokens, fact)
        ]
        fact_coverage = len(matched_facts) / len(required_facts) if required_facts else None
        if fact_coverage is not None:
            evidence_coverages.append(fact_coverage)
            complete_evidence_hits.append(float(fact_coverage == 1.0))

        details.append(
            {
                "question": row["question"],
                "recall_at_k": recall,
                "gold_page_hit": bool(page_hit),
                "retrieved_sources": retrieved_sources,
                "required_fact_coverage_at_k": fact_coverage,
                "missing_required_facts": [
                    fact for fact in required_facts if fact not in matched_facts
                ],
            }
        )

    result = {
        "recall_at_k": sum(recalls) / len(recalls),
        "hit_rate_at_k": sum(page_hits) / len(page_hits),
        "questions": details,
    }
    if evidence_coverages:
        result["required_fact_coverage_at_k"] = sum(evidence_coverages) / len(evidence_coverages)
        result["complete_evidence_hit_rate_at_k"] = sum(complete_evidence_hits) / len(
            complete_evidence_hits
        )
    return result
