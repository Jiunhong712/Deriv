from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from rag_core.constants import STOPWORDS, TOKEN_RE, TOP_K
from rag_core.models import Chunk, Query, RetrievalHit, RetrievalResult


def normalize_tokens(text: str, *, remove_stopwords: bool = True) -> list[str]:
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text.casefold()):
        raw_token = match.group(0)
        if remove_stopwords and raw_token in STOPWORDS:
            continue
        token = _stem_token(raw_token)
        if remove_stopwords and token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def _stem_token(token: str) -> str:
    if token.endswith("'s") and len(token) > 2:
        token = token[:-2]
    elif token.endswith("'") and len(token) > 1:
        token = token[:-1]

    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 5 and token.endswith("sses"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es") and not token.endswith(("ses", "xes")):
        return token[:-2]
    if len(token) > 5 and token.endswith("ied"):
        return f"{token[:-3]}y"
    if len(token) > 5 and token.endswith("ed") and not token.endswith("essed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("als"):
        return token[:-1]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us")):
        return token[:-1]
    return token


@dataclass(frozen=True)
class _IndexedChunk:
    chunk: Chunk
    term_counts: Counter[str]
    length: int


class LexicalRetriever:
    def __init__(self, chunks: list[Chunk]):
        self._indexed_chunks = [self._index_chunk(chunk) for chunk in chunks]
        self._doc_count = len(self._indexed_chunks)
        self._avg_doc_length = (
            sum(indexed.length for indexed in self._indexed_chunks) / self._doc_count
            if self._doc_count
            else 0.0
        )
        self._document_frequencies = self._build_document_frequencies()

    def retrieve(self, query: Query, top_k: int = TOP_K) -> RetrievalResult:
        query_terms = normalize_tokens(query.question)
        scored_chunks = [
            (self._score(indexed, query_terms), indexed.chunk) for indexed in self._indexed_chunks
        ]
        ranked_chunks = sorted(
            scored_chunks,
            key=lambda item: (
                -item[0],
                item[1].doc_title.casefold(),
                item[1].start_char,
                item[1].chunk_id,
            ),
        )

        hits = [
            RetrievalHit(
                rank=rank,
                chunk_id=chunk.chunk_id,
                doc_title=chunk.doc_title,
                score=float(score),
                chunk_text=chunk.text,
            )
            for rank, (score, chunk) in enumerate(ranked_chunks[:top_k], start=1)
        ]
        return RetrievalResult(query_id=query.query_id, question=query.question, top_k=hits)

    def _index_chunk(self, chunk: Chunk) -> _IndexedChunk:
        indexed_text = " ".join([chunk.doc_title, chunk.section, chunk.text])
        terms = normalize_tokens(indexed_text)
        return _IndexedChunk(chunk=chunk, term_counts=Counter(terms), length=len(terms))

    def _build_document_frequencies(self) -> Counter[str]:
        frequencies: Counter[str] = Counter()
        for indexed in self._indexed_chunks:
            frequencies.update(indexed.term_counts.keys())
        return frequencies

    def _score(self, indexed: _IndexedChunk, query_terms: list[str]) -> float:
        if not query_terms or self._doc_count == 0 or indexed.length == 0:
            return 0.0

        k1 = 1.5
        b = 0.75
        score = 0.0
        for term in Counter(query_terms):
            term_frequency = indexed.term_counts.get(term, 0)
            if term_frequency == 0:
                continue
            doc_frequency = self._document_frequencies[term]
            idf = math.log(1.0 + (self._doc_count - doc_frequency + 0.5) / (doc_frequency + 0.5))
            denominator = term_frequency + k1 * (
                1.0 - b + b * indexed.length / self._avg_doc_length
            )
            score += idf * (term_frequency * (k1 + 1.0)) / denominator
        return score
