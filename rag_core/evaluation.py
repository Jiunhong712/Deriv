from __future__ import annotations

from typing import Any

from rag_core.models import EvalRecord, Query, RetrievalResult


def evaluate_retrieval(
    queries: list[Query], retrievals: list[RetrievalResult]
) -> dict[str, object]:
    retrievals_by_query_id = {retrieval.query_id: retrieval for retrieval in retrievals}
    records: list[EvalRecord] = []
    hits = 0
    partial_hits = 0
    misses = 0

    for query in queries:
        retrieval = retrievals_by_query_id.get(query.query_id)
        if retrieval is None:
            raise ValueError(f"No retrieval found for query_id {query.query_id}")

        retrieved_doc_titles_top3 = [hit.doc_title for hit in retrieval.top_k[:3]]
        matched_ranks = [
            index
            for index, doc_title in enumerate(retrieved_doc_titles_top3, start=1)
            if doc_title in query.expected_doc_titles
        ]
        matched_expected_count = len(
            {
                doc_title
                for doc_title in retrieved_doc_titles_top3
                if doc_title in query.expected_doc_titles
            }
        )

        if matched_expected_count == len(query.expected_doc_titles):
            retrieval_status = "hit"
            hits += 1
            explanation = f"Expected title found at rank {matched_ranks[0]}"
        elif matched_expected_count > 0:
            retrieval_status = "partial_hit"
            partial_hits += 1
            explanation = f"Some expected titles found; first match at rank {matched_ranks[0]}"
        else:
            retrieval_status = "miss"
            misses += 1
            explanation = "No expected document title found in top 3"

        records.append(
            EvalRecord(
                query_id=query.query_id,
                expected_doc_titles=query.expected_doc_titles,
                retrieved_doc_titles_top3=retrieved_doc_titles_top3,
                retrieval_status=retrieval_status,
                matched_expected_title=matched_expected_count > 0,
                explanation=explanation,
            )
        )

    total_queries = len(queries)
    summary: dict[str, Any] = {
        "top3_hit_rate": hits / total_queries if total_queries else 0.0,
        "total_queries": total_queries,
        "hits": hits,
        "partial_hits": partial_hits,
        "misses": misses,
    }

    return {
        "records": [record.to_dict() for record in records],
        "summary": summary,
    }
