from __future__ import annotations

from pathlib import Path

from rag_core.answering import generate_answer
from rag_core.chunking import chunk_documents
from rag_core.constants import (
    ANSWERS_PATH,
    CHUNKS_PATH,
    EVAL_PATH,
    KB_DIR,
    QUERIES_PATH,
    RETRIEVAL_PATH,
    TOP_K,
)
from rag_core.evaluation import evaluate_retrieval
from rag_core.io import load_documents, load_queries, write_json
from rag_core.retrieval import LexicalRetriever
from rag_core.stages import StageGuard
from rag_core.validation import validate_artifacts


def run_pipeline(root: Path = Path(".")) -> str:
    root = Path(root)
    guard = StageGuard("INIT")

    documents = load_documents(root / KB_DIR)
    guard.advance("DOCUMENTS_LOADED")

    chunks = chunk_documents(documents)
    write_json(root / CHUNKS_PATH, [chunk.to_dict() for chunk in chunks])
    guard.advance("DOCUMENTS_CHUNKED")

    retriever = LexicalRetriever(chunks)
    guard.advance("INDEX_BUILT")

    queries = load_queries(root / QUERIES_PATH)
    retrievals = [retriever.retrieve(query, TOP_K) for query in queries]
    write_json(root / RETRIEVAL_PATH, [retrieval.to_dict() for retrieval in retrievals])
    guard.advance("RETRIEVAL_COMPLETE")

    retrievals_by_query_id = {retrieval.query_id: retrieval for retrieval in retrievals}
    answers = [
        generate_answer(query, retrievals_by_query_id[query.query_id])
        for query in queries
    ]
    write_json(root / ANSWERS_PATH, [answer.to_dict() for answer in answers])
    guard.advance("ANSWERS_GENERATED")

    evaluation = evaluate_retrieval(queries, retrievals)
    write_json(root / EVAL_PATH, evaluation)
    guard.advance("EVALUATION_COMPLETE")

    validate_artifacts(root)
    guard.advance("VALIDATION_COMPLETE")

    guard.advance("RESULTS_FINALISED")
    return guard.current
