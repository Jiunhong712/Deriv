import unittest

from rag_core.constants import (
    ALLOWED_ANSWER_LABELS,
    ALLOWED_RETRIEVAL_STATUSES,
    CITATION_RE,
    STAGES,
)
from rag_core.models import Chunk


class ConstantsAndModelsTests(unittest.TestCase):
    def test_controlled_vocabularies_match_prompt(self):
        self.assertEqual(
            ALLOWED_ANSWER_LABELS,
            {"grounded_answer", "insufficient_context", "conflicting_context"},
        )
        self.assertEqual(
            ALLOWED_RETRIEVAL_STATUSES,
            {"hit", "partial_hit", "miss"},
        )

    def test_stage_sequence_matches_prompt_exactly(self):
        self.assertEqual(
            STAGES,
            [
                "INIT",
                "DOCUMENTS_LOADED",
                "DOCUMENTS_CHUNKED",
                "INDEX_BUILT",
                "RETRIEVAL_COMPLETE",
                "ANSWERS_GENERATED",
                "EVALUATION_COMPLETE",
                "VALIDATION_COMPLETE",
                "RESULTS_FINALISED",
            ],
        )

    def test_citation_regex_accepts_required_shape(self):
        match = CITATION_RE.fullmatch("[Cash withdrawal processing §chunk_2]")
        self.assertIsNotNone(match)
        self.assertEqual(match.group("doc_title"), "Cash withdrawal processing")
        self.assertEqual(match.group("chunk_id"), "chunk_2")

    def test_chunk_to_dict_uses_required_fields(self):
        chunk = Chunk(
            chunk_id="chunk_1",
            doc_title="Password reset and account recovery",
            section="Login help",
            text="Reset links expire after 30 minutes.",
            start_char=0,
            end_char=36,
        )
        self.assertEqual(
            chunk.to_dict(),
            {
                "chunk_id": "chunk_1",
                "doc_title": "Password reset and account recovery",
                "section": "Login help",
                "text": "Reset links expire after 30 minutes.",
                "start_char": 0,
                "end_char": 36,
            },
        )


if __name__ == "__main__":
    unittest.main()
