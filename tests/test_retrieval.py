import unittest

from rag_core.constants import TOP_K
from rag_core.models import Chunk, Query, RetrievalResult
from rag_core.retrieval import LexicalRetriever, normalize_tokens


class RetrievalTests(unittest.TestCase):
    def test_normalize_tokens_casefolds_stems_and_removes_stopwords(self):
        self.assertEqual(
            normalize_tokens("Bank withdrawals are processed after approvals."),
            ["bank", "withdrawal", "processed", "after", "approval"],
        )

    def test_normalize_tokens_handles_common_inflections_before_matching(self):
        self.assertEqual(
            normalize_tokens("Does returned delivery addresses get dispatched?"),
            ["return", "delivery", "address", "get", "dispatch"],
        )

    def test_retrieve_returns_top_three_hits_with_numeric_scores(self):
        chunks = [
            Chunk(
                chunk_id="chunk_1",
                doc_title="Cash withdrawal processing",
                section="Approvals",
                text="Bank withdrawals are processed after approvals and review.",
                start_char=0,
                end_char=64,
            ),
            Chunk(
                chunk_id="chunk_2",
                doc_title="Cash withdrawal processing",
                section="Timing",
                text="Withdrawal processing usually completes after approval.",
                start_char=65,
                end_char=119,
            ),
            Chunk(
                chunk_id="chunk_3",
                doc_title="Password reset",
                section="Email",
                text="Password reset approvals are unrelated to bank cashouts.",
                start_char=0,
                end_char=55,
            ),
            Chunk(
                chunk_id="chunk_4",
                doc_title="Identity verification",
                section="Documents",
                text="Upload identity documents before account verification.",
                start_char=0,
                end_char=54,
            ),
        ]
        query = Query(
            query_id="q1",
            question="How are bank withdrawal approvals processed?",
            expected_doc_titles=["Cash withdrawal processing"],
            ground_truth_answer_points=[],
        )

        result = LexicalRetriever(chunks).retrieve(query)

        self.assertIsInstance(result, RetrievalResult)
        self.assertEqual(result.query_id, "q1")
        self.assertEqual(result.question, query.question)
        self.assertEqual(len(result.top_k), TOP_K)
        self.assertEqual([hit.rank for hit in result.top_k], [1, 2, 3])
        self.assertEqual(result.top_k[0].chunk_id, "chunk_1")
        self.assertGreater(result.top_k[0].score, result.top_k[1].score)
        self.assertTrue(all(isinstance(hit.score, float) for hit in result.top_k))
        self.assertTrue(all(hit.score > 0.0 for hit in result.top_k))

    def test_retrieve_uses_stable_tie_breaks_for_equal_scores(self):
        chunks = [
            Chunk("chunk_2", "Beta Guide", "Main", "shared token", 5, 17),
            Chunk("chunk_1", "Alpha Guide", "Main", "shared token", 20, 32),
            Chunk("chunk_3", "Alpha Guide", "Main", "shared token", 10, 22),
            Chunk("chunk_0", "Alpha Guide", "Main", "shared token", 10, 22),
        ]
        query = Query("q2", "shared", [], [])

        result = LexicalRetriever(chunks).retrieve(query, top_k=4)

        self.assertEqual(
            [hit.chunk_id for hit in result.top_k],
            ["chunk_0", "chunk_3", "chunk_1", "chunk_2"],
        )
        self.assertEqual(len({hit.score for hit in result.top_k}), 1)


if __name__ == "__main__":
    unittest.main()
