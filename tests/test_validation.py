import copy
import tempfile
import unittest
from pathlib import Path

from rag_core.io import write_json
from rag_core.validation import ValidationError, validate_artifacts


class ValidationTests(unittest.TestCase):
    def test_accepts_complete_valid_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures = valid_artifacts()
            write_all(root, fixtures)

            validate_artifacts(root)

    def test_rejects_grounded_answer_without_citation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures = valid_artifacts()
            fixtures["answers"][0]["citations"] = []
            fixtures["answers"][0]["answer"] = "Withdrawals can be requested from Cashier."
            write_all(root, fixtures)

            with self.assertRaisesRegex(ValidationError, "grounded_answer.*citation"):
                validate_artifacts(root)

    def test_allows_chunk_fields_outside_validation_bullet_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures = valid_artifacts()
            del fixtures["chunks"][0]["end_char"]
            write_all(root, fixtures)

            validate_artifacts(root)

    def test_allows_retrieval_fields_outside_validation_bullet_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures = valid_artifacts()
            del fixtures["retrieval"][0]["top_k"][0]["chunk_text"]
            write_all(root, fixtures)

            validate_artifacts(root)

    def test_allows_answer_fields_outside_validation_bullet_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures = valid_artifacts()
            del fixtures["answers"][0]["used_chunk_ids"]
            write_all(root, fixtures)

            validate_artifacts(root)


def valid_artifacts():
    query = {
        "query_id": "q_bank_withdrawal",
        "question": "How do I withdraw funds?",
        "expected_doc_titles": ["Bank withdrawal support"],
        "ground_truth_answer_points": ["Open Cashier and choose Withdrawal"],
    }
    chunks = [
        {
            "chunk_id": "chunk_1",
            "doc_title": "Bank withdrawal support",
            "section": "Steps",
            "text": "Withdrawals can be requested from Cashier.",
            "start_char": 0,
            "end_char": 41,
        },
        {
            "chunk_id": "chunk_2",
            "doc_title": "Bank withdrawal support",
            "section": "Timing",
            "text": "Processing can require review.",
            "start_char": 42,
            "end_char": 72,
        },
        {
            "chunk_id": "chunk_3",
            "doc_title": "Account verification",
            "section": "Documents",
            "text": "Verification may be requested before withdrawal.",
            "start_char": 0,
            "end_char": 48,
        },
    ]
    retrieval = [
        {
            "query_id": query["query_id"],
            "question": query["question"],
            "top_k": [
                {
                    "rank": 1,
                    "chunk_id": "chunk_1",
                    "doc_title": "Bank withdrawal support",
                    "score": 0.95,
                    "chunk_text": "Withdrawals can be requested from Cashier.",
                },
                {
                    "rank": 2,
                    "chunk_id": "chunk_2",
                    "doc_title": "Bank withdrawal support",
                    "score": 0.75,
                    "chunk_text": "Processing can require review.",
                },
                {
                    "rank": 3,
                    "chunk_id": "chunk_3",
                    "doc_title": "Account verification",
                    "score": 0.5,
                    "chunk_text": "Verification may be requested before withdrawal.",
                },
            ],
        }
    ]
    answers = [
        {
            "query_id": query["query_id"],
            "answer_label": "grounded_answer",
            "answer": "Withdrawals can be requested from Cashier. [Bank withdrawal support §chunk_1]",
            "citations": ["[Bank withdrawal support §chunk_1]"],
            "used_chunk_ids": ["chunk_1"],
        }
    ]
    evaluation = {
        "records": [
            {
                "query_id": query["query_id"],
                "expected_doc_titles": ["Bank withdrawal support"],
                "retrieved_doc_titles_top3": [
                    "Bank withdrawal support",
                    "Bank withdrawal support",
                    "Account verification",
                ],
                "retrieval_status": "hit",
                "matched_expected_title": True,
                "explanation": "Expected document appeared in the top three.",
            }
        ],
        "summary": {
            "top3_hit_rate": 1.0,
            "total_queries": 1,
            "hits": 1,
            "partial_hits": 0,
            "misses": 0,
        },
    }
    return {
        "queries": [query],
        "chunks": chunks,
        "retrieval": retrieval,
        "answers": answers,
        "eval": evaluation,
    }


def write_all(root, fixtures):
    fixtures = copy.deepcopy(fixtures)
    write_json(root / "queries.json", fixtures["queries"])
    write_json(root / "artifacts" / "chunks.json", fixtures["chunks"])
    write_json(root / "artifacts" / "retrieval.json", fixtures["retrieval"])
    write_json(root / "artifacts" / "answers.json", fixtures["answers"])
    write_json(root / "artifacts" / "eval.json", fixtures["eval"])


if __name__ == "__main__":
    unittest.main()
