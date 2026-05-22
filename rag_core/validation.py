from __future__ import annotations

import json
from numbers import Real
from pathlib import Path
from typing import Any

from rag_core.constants import (
    ALLOWED_ANSWER_LABELS,
    ALLOWED_RETRIEVAL_STATUSES,
    ANSWERS_PATH,
    CHUNKS_PATH,
    CITATION_RE,
    EVAL_PATH,
    QUERIES_PATH,
    RETRIEVAL_PATH,
    TOP_K,
)
from rag_core.io import read_json


class ValidationError(RuntimeError):
    """Raised when generated RAG artifacts are missing, malformed, or inconsistent."""


_REQUIRED_SUMMARY_KEYS = {
    "top3_hit_rate",
    "total_queries",
    "hits",
    "partial_hits",
    "misses",
}


def validate_artifacts(root: Path = Path(".")) -> None:
    """Validate all pipeline artifacts under *root*.

    Raises:
        ValidationError: if any required artifact is missing, invalid JSON, malformed,
            or inconsistent with the other artifacts.
    """

    root = Path(root)
    queries = _read_required_json(root / QUERIES_PATH)
    chunks = _read_required_json(root / CHUNKS_PATH)
    retrieval = _read_required_json(root / RETRIEVAL_PATH)
    answers = _read_required_json(root / ANSWERS_PATH)
    evaluation = _read_required_json(root / EVAL_PATH)

    _require_list(queries, "queries.json")
    _require_list(chunks, str(CHUNKS_PATH))
    _require_list(retrieval, str(RETRIEVAL_PATH))
    _require_list(answers, str(ANSWERS_PATH))
    if not isinstance(evaluation, dict):
        raise ValidationError(f"{EVAL_PATH} must be an object")

    records = evaluation.get("records")
    summary = evaluation.get("summary")
    _require_list(records, f"{EVAL_PATH}.records")
    if not isinstance(summary, dict):
        raise ValidationError(f"{EVAL_PATH}.summary must be an object")

    query_ids = _ids_exactly_once(queries, "queries", "query_id")
    retrieval_ids = _ids_exactly_once(retrieval, "retrieval", "query_id")
    answer_ids = _ids_exactly_once(answers, "answers", "query_id")
    record_ids = _ids_exactly_once(records, "eval records", "query_id")

    _require_same_ids(query_ids, retrieval_ids, "retrieval")
    _require_same_ids(query_ids, answer_ids, "answers")
    _require_same_ids(query_ids, record_ids, "eval records")

    retrieved_chunks_by_query = _validate_retrieval(retrieval)
    _validate_answers(answers, retrieved_chunks_by_query)
    _validate_eval(records, summary)


def _read_required_json(path: Path) -> Any:
    if not path.exists():
        raise ValidationError(f"required artifact missing: {path}")
    try:
        return read_json(path)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"invalid JSON in {path}: {exc.msg}") from exc
    except OSError as exc:
        raise ValidationError(f"could not read {path}: {exc}") from exc


def _require_list(value: Any, name: str) -> None:
    if not isinstance(value, list):
        raise ValidationError(f"{name} must be an array")


def _require_object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationError(f"{name} must be an object")
    return value


def _ids_exactly_once(items: list[Any], collection_name: str, key: str) -> set[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for index, raw_item in enumerate(items):
        item = _require_object(raw_item, f"{collection_name}[{index}]")
        if key not in item:
            raise ValidationError(f"{collection_name}[{index}] missing {key}")
        item_id = str(item[key])
        if item_id in seen:
            duplicates.add(item_id)
        seen.add(item_id)
    if duplicates:
        raise ValidationError(
            f"{collection_name} must process query IDs exactly once; duplicate IDs: "
            f"{', '.join(sorted(duplicates))}"
        )
    return seen


def _require_same_ids(expected: set[str], actual: set[str], collection_name: str) -> None:
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing {', '.join(sorted(missing))}")
        if extra:
            parts.append(f"unexpected {', '.join(sorted(extra))}")
        raise ValidationError(
            f"{collection_name} must process all query IDs exactly once: {'; '.join(parts)}"
        )


def _validate_retrieval(retrieval: list[Any]) -> dict[str, dict[str, str]]:
    retrieved_chunks_by_query: dict[str, dict[str, str]] = {}
    for result_index, raw_result in enumerate(retrieval):
        result = _require_object(raw_result, f"retrieval[{result_index}]")
        query_id = str(result["query_id"])
        top_k = result.get("top_k")
        if not isinstance(top_k, list):
            raise ValidationError(f"retrieval[{result_index}].top_k must be an array")
        if len(top_k) < TOP_K:
            raise ValidationError(
                f"retrieval[{result_index}] for {query_id} must include at least {TOP_K} top_k chunks"
            )

        chunk_titles: dict[str, str] = {}
        for hit_index, raw_hit in enumerate(top_k):
            hit = _require_object(raw_hit, f"retrieval[{result_index}].top_k[{hit_index}]")
            score = hit.get("score")
            if isinstance(score, bool) or not isinstance(score, Real):
                raise ValidationError(
                    f"retrieval[{result_index}].top_k[{hit_index}].score must be numeric"
                )
            chunk_titles[str(hit["chunk_id"])] = str(hit["doc_title"])
        retrieved_chunks_by_query[query_id] = chunk_titles
    return retrieved_chunks_by_query


def _validate_answers(answers: list[Any], retrieved_chunks_by_query: dict[str, dict[str, str]]) -> None:
    for answer_index, raw_answer in enumerate(answers):
        answer = _require_object(raw_answer, f"answers[{answer_index}]")
        query_id = str(answer["query_id"])
        answer_label = answer.get("answer_label")
        if answer_label not in ALLOWED_ANSWER_LABELS:
            raise ValidationError(f"answers[{answer_index}].answer_label is not allowed: {answer_label}")

        citations = answer.get("citations")
        if citations is None:
            citations = []
        if not isinstance(citations, list):
            raise ValidationError(f"answers[{answer_index}].citations must be an array")
        if answer_label == "grounded_answer" and not citations:
            raise ValidationError(f"grounded_answer for {query_id} must include at least one citation")

        retrieved_chunks = retrieved_chunks_by_query.get(query_id, {})
        for citation_index, citation in enumerate(citations):
            if not isinstance(citation, str):
                raise ValidationError(f"answers[{answer_index}].citations[{citation_index}] must be a string")
            match = CITATION_RE.match(citation)
            if match is None:
                raise ValidationError(f"citation does not match required format: {citation}")
            chunk_id = match.group("chunk_id")
            doc_title = match.group("doc_title")
            retrieved_doc_title = retrieved_chunks.get(chunk_id)
            if retrieved_doc_title is None:
                raise ValidationError(f"citation {citation} refers to a chunk not retrieved for {query_id}")
            if retrieved_doc_title != doc_title:
                raise ValidationError(
                    f"citation {citation} doc title does not match retrieved chunk title {retrieved_doc_title}"
                )


def _validate_eval(records: list[Any], summary: dict[str, Any]) -> None:
    for record_index, raw_record in enumerate(records):
        record = _require_object(raw_record, f"eval.records[{record_index}]")
        status = record.get("retrieval_status")
        if status not in ALLOWED_RETRIEVAL_STATUSES:
            raise ValidationError(f"eval.records[{record_index}].retrieval_status is not allowed: {status}")

    missing_summary_keys = _REQUIRED_SUMMARY_KEYS - set(summary)
    if missing_summary_keys:
        raise ValidationError(
            f"eval.summary missing required keys: {', '.join(sorted(missing_summary_keys))}"
        )
