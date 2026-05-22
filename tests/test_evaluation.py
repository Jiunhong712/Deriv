import unittest

from rag_core.evaluation import evaluate_retrieval
from rag_core.models import Query, RetrievalHit, RetrievalResult


class EvaluationTests(unittest.TestCase):
    def test_hit_when_all_expected_titles_are_in_top_3(self):
        query = self._query("q_hit", ["Deposits", "Withdrawals"])
        retrieval = self._retrieval("q_hit", ["Deposits", "Profile", "Withdrawals", "Ignored"])

        result = evaluate_retrieval([query], [retrieval])

        self.assertEqual(
            result["records"],
            [
                {
                    "query_id": "q_hit",
                    "expected_doc_titles": ["Deposits", "Withdrawals"],
                    "retrieved_doc_titles_top3": ["Deposits", "Profile", "Withdrawals"],
                    "retrieval_status": "hit",
                    "matched_expected_title": True,
                    "explanation": "Expected title found at rank 1",
                }
            ],
        )
        self.assertEqual(
            result["summary"],
            {
                "top3_hit_rate": 1.0,
                "total_queries": 1,
                "hits": 1,
                "partial_hits": 0,
                "misses": 0,
            },
        )

    def test_partial_hit_when_some_expected_titles_are_in_top_3(self):
        query = self._query("q_partial", ["Deposits", "Withdrawals"])
        retrieval = self._retrieval("q_partial", ["Profile", "Withdrawals", "Limits"])

        result = evaluate_retrieval([query], [retrieval])

        self.assertEqual(result["records"][0]["retrieval_status"], "partial_hit")
        self.assertTrue(result["records"][0]["matched_expected_title"])
        self.assertEqual(
            result["records"][0]["explanation"],
            "Some expected titles found; first match at rank 2",
        )

    def test_miss_when_no_expected_titles_are_in_top_3(self):
        query = self._query("q_miss", ["Deposits"])
        retrieval = self._retrieval("q_miss", ["Profile", "Limits", "Security", "Deposits"])

        result = evaluate_retrieval([query], [retrieval])

        self.assertEqual(result["records"][0]["retrieval_status"], "miss")
        self.assertFalse(result["records"][0]["matched_expected_title"])
        self.assertEqual(
            result["records"][0]["explanation"],
            "No expected document title found in top 3",
        )

    def test_aggregate_summary_counts_and_hit_rate(self):
        queries = [
            self._query("q_hit", ["Deposits"]),
            self._query("q_partial", ["Deposits", "Withdrawals"]),
            self._query("q_miss", ["Security"]),
        ]
        retrievals = [
            self._retrieval("q_hit", ["Deposits", "Profile", "Limits"]),
            self._retrieval("q_partial", ["Deposits", "Profile", "Limits"]),
            self._retrieval("q_miss", ["Deposits", "Profile", "Limits"]),
        ]

        result = evaluate_retrieval(queries, retrievals)

        self.assertEqual(
            result["summary"],
            {
                "top3_hit_rate": 1 / 3,
                "total_queries": 3,
                "hits": 1,
                "partial_hits": 1,
                "misses": 1,
            },
        )

    def test_missing_retrieval_for_query_raises_value_error(self):
        query = self._query("q_missing", ["Deposits"])

        with self.assertRaisesRegex(ValueError, "No retrieval found for query_id q_missing"):
            evaluate_retrieval([query], [])

    def _query(self, query_id, expected_doc_titles):
        return Query(
            query_id=query_id,
            question=f"Question for {query_id}?",
            expected_doc_titles=expected_doc_titles,
            ground_truth_answer_points=[],
        )

    def _retrieval(self, query_id, doc_titles):
        return RetrievalResult(
            query_id=query_id,
            question=f"Question for {query_id}?",
            top_k=[
                RetrievalHit(
                    rank=index,
                    chunk_id=f"chunk_{index}",
                    doc_title=doc_title,
                    score=1.0 / index,
                    chunk_text=f"Text for {doc_title}",
                )
                for index, doc_title in enumerate(doc_titles, start=1)
            ],
        )


if __name__ == "__main__":
    unittest.main()