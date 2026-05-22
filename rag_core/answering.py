from __future__ import annotations

import re

from rag_core.models import Answer, Query, RetrievalHit, RetrievalResult
from rag_core.retrieval import normalize_tokens


INSUFFICIENT_CONTEXT_MESSAGE = (
    "The retrieved context does not contain enough information to answer this question."
)
MIN_SUPPORT_SCORE = 0.18
MIN_OVERLAPPING_CONTENT_TOKENS = 2
MIN_QUERY_COVERAGE = 0.35

TEMPORAL_QUERY_TOKENS = {
    "after",
    "ago",
    "arrive",
    "before",
    "day",
    "expire",
    "hour",
    "long",
    "minute",
    "month",
    "older",
    "time",
    "timing",
    "valid",
    "when",
    "yesterday",
}

TEMPORAL_SUPPORT_TOKENS = {
    "after",
    "approved",
    "before",
    "business",
    "day",
    "expire",
    "hour",
    "minute",
    "month",
    "older",
    "pending",
    "processed",
    "reviewed",
    "utc",
    "valid",
}


_SENTENCE_OR_LINE_RE = re.compile(r"[^\n.!?]+(?:[.!?]+|$)")


def generate_answer(query: Query, retrieval: RetrievalResult) -> Answer:
    if query.query_id != retrieval.query_id:
        raise ValueError("query.query_id must match retrieval.query_id")

    query_tokens = normalize_tokens(query.question)
    best_sentence = ""
    best_hit: RetrievalHit | None = None
    best_score = 0.0

    for hit in retrieval.top_k:
        for candidate in _candidate_sentences(hit.chunk_text):
            score = _support_f1(query_tokens, normalize_tokens(candidate))
            if score > best_score:
                best_score = score
                best_sentence = candidate
                best_hit = hit

    if best_hit is None or not _has_sufficient_support(
        query_tokens, normalize_tokens(best_sentence), best_score
    ):
        return Answer(
            query_id=query.query_id,
            answer_label="insufficient_context",
            answer=INSUFFICIENT_CONTEXT_MESSAGE,
            citations=[],
            used_chunk_ids=[],
        )

    citation = f"[{best_hit.doc_title} §{best_hit.chunk_id}]"
    return Answer(
        query_id=query.query_id,
        answer_label="grounded_answer",
        answer=f"{best_sentence} {citation}",
        citations=[citation],
        used_chunk_ids=[best_hit.chunk_id],
    )


def _candidate_sentences(text: str) -> list[str]:
    return [
        match.group(0).strip()
        for match in _SENTENCE_OR_LINE_RE.finditer(text)
        if match.group(0).strip()
    ]


def _has_sufficient_support(
    query_tokens: list[str], candidate_tokens: list[str], support_score: float
) -> bool:
    if support_score < MIN_SUPPORT_SCORE:
        return False

    query_content_tokens = set(query_tokens)
    if not query_content_tokens:
        return False

    candidate_content_tokens = set(candidate_tokens)
    overlapping_content_tokens = query_content_tokens & candidate_content_tokens
    query_coverage = len(overlapping_content_tokens) / len(query_content_tokens)

    return (
        len(overlapping_content_tokens) >= MIN_OVERLAPPING_CONTENT_TOKENS
        and query_coverage >= MIN_QUERY_COVERAGE
        and _matches_query_intent(query_content_tokens, candidate_content_tokens)
    )


def _matches_query_intent(
    query_content_tokens: set[str], candidate_content_tokens: set[str]
) -> bool:
    if query_content_tokens & TEMPORAL_QUERY_TOKENS:
        return _has_temporal_evidence(candidate_content_tokens)
    return True


def _has_temporal_evidence(candidate_content_tokens: set[str]) -> bool:
    return any(
        token.isdigit() or token in TEMPORAL_SUPPORT_TOKENS
        for token in candidate_content_tokens
    )


def _support_f1(query_tokens: list[str], candidate_tokens: list[str]) -> float:
    if not query_tokens or not candidate_tokens:
        return 0.0

    query_counts = _token_counts(query_tokens)
    candidate_counts = _token_counts(candidate_tokens)
    overlap = sum(
        min(query_counts[token], candidate_counts.get(token, 0)) for token in query_counts
    )
    if overlap == 0:
        return 0.0

    precision = overlap / len(candidate_tokens)
    recall = overlap / len(query_tokens)
    return 2 * precision * recall / (precision + recall)


def _token_counts(tokens: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts
