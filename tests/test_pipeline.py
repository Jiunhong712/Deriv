from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag_core.constants import (
    ANSWERS_PATH,
    CHUNKS_PATH,
    EVAL_PATH,
    KB_DIR,
    QUERIES_PATH,
    RETRIEVAL_PATH,
    TOP_K,
)
from rag_core.io import read_json, write_json
from rag_core.pipeline import run_pipeline


class PipelineTest(unittest.TestCase):
    def test_sample_queries_all_receive_grounded_answers_with_expected_points(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            kb_dir = root / KB_DIR
            kb_dir.mkdir()

            (kb_dir / "renamed_login_doc.txt").write_text(
                "\n".join(
                    [
                        "Title: Password reset and account recovery",
                        "Section: Login help",
                        "",
                        "If a user forgets their password, they can request a reset email from the login page.",
                        "Reset links expire after 30 minutes.",
                        "For security reasons, support agents cannot see or manually reveal user passwords.",
                        "If two-factor authentication is enabled and the user lost access to their authenticator app, backup codes can be used.",
                        "If backup codes are unavailable, the user must complete identity verification before 2FA can be reset.",
                    ]
                ),
                encoding="utf-8",
            )
            (kb_dir / "z_payments.txt").write_text(
                "\n".join(
                    [
                        "Title: Cash withdrawal processing",
                        "Section: Payments",
                        "",
                        "Withdrawal requests submitted before 17:00 UTC are usually reviewed on the same business day.",
                        "Bank withdrawals may take 1 to 3 business days after approval.",
                        "E-wallet withdrawals are typically processed within 4 hours after approval.",
                        "If an account is under compliance review, withdrawals remain pending until the review is completed.",
                        "Users can check the withdrawal status from the cashier history page.",
                    ]
                ),
                encoding="utf-8",
            )
            (kb_dir / "address_and_identity.txt").write_text(
                "\n".join(
                    [
                        "Title: Document verification requirements",
                        "Section: Verification",
                        "",
                        "Proof of identity documents must be valid and unexpired.",
                        "Proof of address documents must show the user's full name, address, and issue date.",
                        "Utility bills older than 6 months are not accepted.",
                        "Bank statements older than 3 months are not accepted.",
                        "Images must be clear, uncropped, and readable.",
                    ]
                ),
                encoding="utf-8",
            )
            (kb_dir / "demo_random_name.txt").write_text(
                "\n".join(
                    [
                        "Title: Demo account behaviour",
                        "Section: Trading",
                        "",
                        "Demo accounts use virtual funds and do not reflect real-market execution exactly.",
                        "Prices may be delayed in some environments.",
                        "Demo profit cannot be withdrawn.",
                        "Users should switch to a real account to trade with real funds.",
                    ]
                ),
                encoding="utf-8",
            )

            sample_queries = [
                {
                    "query_id": "Q1",
                    "question": "I requested a bank withdrawal yesterday. How long can it take after approval?",
                    "expected_doc_titles": ["Cash withdrawal processing"],
                    "ground_truth_answer_points": [
                        "Bank withdrawals may take 1 to 3 business days after approval"
                    ],
                },
                {
                    "query_id": "Q2",
                    "question": "My reset link is not working after an hour. Is that expected?",
                    "expected_doc_titles": ["Password reset and account recovery"],
                    "ground_truth_answer_points": ["Reset links expire after 30 minutes"],
                },
                {
                    "query_id": "Q3",
                    "question": "Can support tell me what my password currently is?",
                    "expected_doc_titles": ["Password reset and account recovery"],
                    "ground_truth_answer_points": [
                        "Support agents cannot see or manually reveal user passwords"
                    ],
                },
                {
                    "query_id": "Q4",
                    "question": "Will a utility bill from 8 months ago work for proof of address?",
                    "expected_doc_titles": ["Document verification requirements"],
                    "ground_truth_answer_points": [
                        "Utility bills older than 6 months are not accepted"
                    ],
                },
                {
                    "query_id": "Q5",
                    "question": "Can I withdraw profit made on a demo account?",
                    "expected_doc_titles": ["Demo account behaviour"],
                    "ground_truth_answer_points": ["Demo profit cannot be withdrawn"],
                },
            ]
            write_json(root / QUERIES_PATH, sample_queries)

            run_pipeline(root)

            answers_by_id = {
                answer["query_id"]: answer for answer in read_json(root / ANSWERS_PATH)
            }
            for query in sample_queries:
                answer = answers_by_id[query["query_id"]]
                self.assertEqual(answer["answer_label"], "grounded_answer", query["query_id"])
                self.assertTrue(answer["citations"], query["query_id"])
                for expected_point in query["ground_truth_answer_points"]:
                    self.assertIn(expected_point.casefold(), answer["answer"].casefold(), query["query_id"])

    def test_run_pipeline_finalises_artifacts_from_filename_independent_kb(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            kb_dir = root / KB_DIR
            kb_dir.mkdir()

            (kb_dir / "z_renamed_policy.txt").write_text(
                "\n".join(
                    [
                        "Title: Deposits and transfers",
                        "Section: Funding",
                        "",
                        "Bank deposits are posted after the payment provider confirms the transfer.",
                    ]
                ),
                encoding="utf-8",
            )
            (kb_dir / "a_renamed_unrelated.txt").write_text(
                "\n".join(
                    [
                        "Title: Profile security settings",
                        "Section: Security",
                        "",
                        "Customers can update profile passwords and enable additional login protection.",
                    ]
                ),
                encoding="utf-8",
            )
            (kb_dir / "m_renamed_cash.txt").write_text(
                "\n".join(
                    [
                        "Title: Cash withdrawal processing",
                        "Section: Withdrawals",
                        "",
                        "You can make a bank withdrawal after your account is verified. "
                        "Withdrawal requests are reviewed before cash is released.",
                    ]
                ),
                encoding="utf-8",
            )

            write_json(
                root / QUERIES_PATH,
                [
                    {
                        "query_id": "q_bank_withdrawal",
                        "question": "How can I make a bank withdrawal?",
                        "expected_doc_titles": ["Cash withdrawal processing"],
                        "ground_truth_answer_points": [
                            "Bank withdrawal is possible after account verification."
                        ],
                    }
                ],
            )

            final_stage = run_pipeline(root)

            self.assertEqual(final_stage, "RESULTS_FINALISED")
            for artifact_path in [CHUNKS_PATH, RETRIEVAL_PATH, ANSWERS_PATH, EVAL_PATH]:
                self.assertTrue((root / artifact_path).exists(), artifact_path)

            retrieval = read_json(root / RETRIEVAL_PATH)
            self.assertEqual(len(retrieval), 1)
            self.assertEqual(len(retrieval[0]["top_k"]), TOP_K)
            rank_1_hit = retrieval[0]["top_k"][0]
            self.assertEqual(rank_1_hit["doc_title"], "Cash withdrawal processing")

            answers = read_json(root / ANSWERS_PATH)
            self.assertEqual(len(answers), 1)
            answer = answers[0]
            expected_citation = f'[{rank_1_hit["doc_title"]} §{rank_1_hit["chunk_id"]}]'
            self.assertEqual(answer["answer_label"], "grounded_answer")
            self.assertEqual(answer["citations"], [expected_citation])
            self.assertEqual(answer["used_chunk_ids"], [rank_1_hit["chunk_id"]])


if __name__ == "__main__":
    unittest.main()
