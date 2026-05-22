from __future__ import annotations

import re
from pathlib import Path


KB_DIR = Path("kb")
ARTIFACTS_DIR = Path("artifacts")
QUERIES_PATH = Path("queries.json")

CHUNKS_PATH = ARTIFACTS_DIR / "chunks.json"
RETRIEVAL_PATH = ARTIFACTS_DIR / "retrieval.json"
ANSWERS_PATH = ARTIFACTS_DIR / "answers.json"
EVAL_PATH = ARTIFACTS_DIR / "eval.json"

TOP_K = 3

ALLOWED_ANSWER_LABELS = {
    "grounded_answer",
    "insufficient_context",
    "conflicting_context",
}

ALLOWED_RETRIEVAL_STATUSES = {
    "hit",
    "partial_hit",
    "miss",
}

STAGES = [
    "INIT",
    "DOCUMENTS_LOADED",
    "DOCUMENTS_CHUNKED",
    "INDEX_BUILT",
    "RETRIEVAL_COMPLETE",
    "ANSWERS_GENERATED",
    "EVALUATION_COMPLETE",
    "VALIDATION_COMPLETE",
    "RESULTS_FINALISED",
]

CITATION_RE = re.compile(r"^\[(?P<doc_title>.+) §(?P<chunk_id>chunk_\d+)\]$")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "before", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or",
    "that", "the", "their", "they", "this", "to", "what", "when", "will", "with", "you", "your",
}
