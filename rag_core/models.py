from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Document:
    doc_title: str
    section: str
    body: str


@dataclass(frozen=True)
class Query:
    query_id: str
    question: str
    expected_doc_titles: list[str]
    ground_truth_answer_points: list[str]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Query":
        return cls(
            query_id=str(data["query_id"]),
            question=str(data["question"]),
            expected_doc_titles=[str(item) for item in data.get("expected_doc_titles", [])],
            ground_truth_answer_points=[
                str(item) for item in data.get("ground_truth_answer_points", [])
            ],
        )


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_title: str
    section: str
    text: str
    start_char: int
    end_char: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievalHit:
    rank: int
    chunk_id: str
    doc_title: str
    score: float
    chunk_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievalResult:
    query_id: str
    question: str
    top_k: list[RetrievalHit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "question": self.question,
            "top_k": [hit.to_dict() for hit in self.top_k],
        }


@dataclass(frozen=True)
class Answer:
    query_id: str
    answer_label: str
    answer: str
    citations: list[str]
    used_chunk_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvalRecord:
    query_id: str
    expected_doc_titles: list[str]
    retrieved_doc_titles_top3: list[str]
    retrieval_status: str
    matched_expected_title: bool
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
