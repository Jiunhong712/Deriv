import unittest

from rag_core.answering import INSUFFICIENT_CONTEXT_MESSAGE, generate_answer
from rag_core.models import Query, RetrievalHit, RetrievalResult


class AnsweringTests(unittest.TestCase):
    def test_grounded_answer_uses_only_retrieved_chunk_and_exact_citation_for_bank_withdrawal_support(self):
        query = Query(
            query_id="q_bank_withdrawal",
            question="How can I withdraw money from my bank account?",
            expected_doc_titles=["Bank withdrawal support"],
            ground_truth_answer_points=[],
        )
        retrieval = RetrievalResult(
            query_id="q_bank_withdrawal",
            question=query.question,
            top_k=[
                RetrievalHit(
                    rank=1,
                    chunk_id="chunk_7",
                    doc_title="Bank withdrawal support",
                    score=0.91,
                    chunk_text=(
                        "Unrelated onboarding note.\n"
                        "You can withdraw money from your bank account by opening Cashier, "
                        "choosing Withdrawal, and following the secure instructions."
                    ),
                ),
                RetrievalHit(
                    rank=2,
                    chunk_id="chunk_9",
                    doc_title="Crypto deposits",
                    score=0.64,
                    chunk_text="Crypto deposits are confirmed after the required blockchain confirmations.",
                ),
            ],
        )

        answer = generate_answer(query, retrieval)

        self.assertEqual(answer.query_id, "q_bank_withdrawal")
        self.assertEqual(answer.answer_label, "grounded_answer")
        self.assertEqual(
            answer.answer,
            "You can withdraw money from your bank account by opening Cashier, "
            "choosing Withdrawal, and following the secure instructions. "
            "[Bank withdrawal support §chunk_7]",
        )
        self.assertEqual(answer.citations, ["[Bank withdrawal support §chunk_7]"])
        self.assertEqual(answer.used_chunk_ids, ["chunk_7"])

    def test_insufficient_context_when_retrieved_text_does_not_support_query(self):
        query = Query(
            query_id="q_password_reset",
            question="How long does a password reset link remain valid?",
            expected_doc_titles=["Password reset and account recovery"],
            ground_truth_answer_points=[],
        )
        retrieval = RetrievalResult(
            query_id="q_password_reset",
            question=query.question,
            top_k=[
                RetrievalHit(
                    rank=1,
                    chunk_id="chunk_3",
                    doc_title="Payment methods",
                    score=0.51,
                    chunk_text="Cards, bank transfers, and e-wallets are supported payment methods.",
                )
            ],
        )

        answer = generate_answer(query, retrieval)

        self.assertEqual(answer.query_id, "q_password_reset")
        self.assertEqual(answer.answer_label, "insufficient_context")
        self.assertEqual(answer.answer, INSUFFICIENT_CONTEXT_MESSAGE)
        self.assertEqual(answer.citations, [])
        self.assertEqual(answer.used_chunk_ids, [])

    def test_insufficient_context_for_unrelated_email_demo_context(self):
        query = Query(
            query_id="q_bank_withdrawal",
            question="How can I withdraw money from my bank account?",
            expected_doc_titles=["Bank withdrawal support"],
            ground_truth_answer_points=[],
        )
        retrieval = RetrievalResult(
            query_id="q_bank_withdrawal",
            question=query.question,
            top_k=[
                RetrievalHit(
                    rank=1,
                    chunk_id="chunk_12",
                    doc_title="Demo account email settings",
                    score=0.73,
                    chunk_text=(
                        "You can update the email address for your demo account from profile "
                        "settings after confirming the verification code."
                    ),
                )
            ],
        )

        answer = generate_answer(query, retrieval)

        self.assertEqual(answer.query_id, "q_bank_withdrawal")
        self.assertEqual(answer.answer_label, "insufficient_context")
        self.assertEqual(answer.answer, INSUFFICIENT_CONTEXT_MESSAGE)
        self.assertEqual(answer.citations, [])
        self.assertEqual(answer.used_chunk_ids, [])

    def test_insufficient_context_for_topical_overlap_without_answer_support(self):
        query = Query(
            query_id="q_withdrawal_time",
            question="How long does a bank withdrawal take to arrive?",
            expected_doc_titles=["Bank withdrawal timing"],
            ground_truth_answer_points=[],
        )
        retrieval = RetrievalResult(
            query_id="q_withdrawal_time",
            question=query.question,
            top_k=[
                RetrievalHit(
                    rank=1,
                    chunk_id="chunk_11",
                    doc_title="Cashier overview",
                    score=0.88,
                    chunk_text="Bank withdrawal is available in Cashier.",
                )
            ],
        )

        answer = generate_answer(query, retrieval)

        self.assertEqual(answer.query_id, "q_withdrawal_time")
        self.assertEqual(answer.answer_label, "insufficient_context")
        self.assertEqual(answer.answer, INSUFFICIENT_CONTEXT_MESSAGE)
        self.assertEqual(answer.citations, [])
        self.assertEqual(answer.used_chunk_ids, [])

    def test_sample_style_reset_link_expiry_is_grounded(self):
        query = Query(
            query_id="Q2",
            question="My reset link is not working after an hour. Is that expected?",
            expected_doc_titles=["Password reset and account recovery"],
            ground_truth_answer_points=[],
        )
        retrieval = RetrievalResult(
            query_id="Q2",
            question=query.question,
            top_k=[
                RetrievalHit(
                    rank=1,
                    chunk_id="chunk_4",
                    doc_title="Password reset and account recovery",
                    score=3.87,
                    chunk_text="Reset links expire after 30 minutes.",
                )
            ],
        )

        answer = generate_answer(query, retrieval)

        self.assertEqual(answer.answer_label, "grounded_answer")
        self.assertEqual(
            answer.answer,
            "Reset links expire after 30 minutes. "
            "[Password reset and account recovery §chunk_4]",
        )

    def test_sample_style_password_visibility_is_grounded(self):
        query = Query(
            query_id="Q3",
            question="Can support tell me what my password currently is?",
            expected_doc_titles=["Password reset and account recovery"],
            ground_truth_answer_points=[],
        )
        retrieval = RetrievalResult(
            query_id="Q3",
            question=query.question,
            top_k=[
                RetrievalHit(
                    rank=1,
                    chunk_id="chunk_4",
                    doc_title="Password reset and account recovery",
                    score=3.04,
                    chunk_text=(
                        "For security reasons, support agents cannot see or manually "
                        "reveal user passwords."
                    ),
                )
            ],
        )

        answer = generate_answer(query, retrieval)

        self.assertEqual(answer.answer_label, "grounded_answer")
        self.assertEqual(
            answer.answer,
            "For security reasons, support agents cannot see or manually reveal user passwords. "
            "[Password reset and account recovery §chunk_4]",
        )

    def test_sample_style_utility_bill_age_is_grounded(self):
        query = Query(
            query_id="Q4",
            question="Will a utility bill from 8 months ago work for proof of address?",
            expected_doc_titles=["Document verification requirements"],
            ground_truth_answer_points=[],
        )
        retrieval = RetrievalResult(
            query_id="Q4",
            question=query.question,
            top_k=[
                RetrievalHit(
                    rank=1,
                    chunk_id="chunk_3",
                    doc_title="Document verification requirements",
                    score=7.72,
                    chunk_text="Utility bills older than 6 months are not accepted.",
                )
            ],
        )

        answer = generate_answer(query, retrieval)

        self.assertEqual(answer.answer_label, "grounded_answer")
        self.assertEqual(
            answer.answer,
            "Utility bills older than 6 months are not accepted. "
            "[Document verification requirements §chunk_3]",
        )

    def test_sample_style_demo_profit_withdrawal_is_grounded(self):
        query = Query(
            query_id="Q5",
            question="Can I withdraw profit made on a demo account?",
            expected_doc_titles=["Demo account behaviour"],
            ground_truth_answer_points=[],
        )
        retrieval = RetrievalResult(
            query_id="Q5",
            question=query.question,
            top_k=[
                RetrievalHit(
                    rank=1,
                    chunk_id="chunk_2",
                    doc_title="Demo account behaviour",
                    score=4.17,
                    chunk_text="Demo profit cannot be withdrawn.",
                )
            ],
        )

        answer = generate_answer(query, retrieval)

        self.assertEqual(answer.answer_label, "grounded_answer")
        self.assertEqual(
            answer.answer,
            "Demo profit cannot be withdrawn. [Demo account behaviour §chunk_2]",
        )

    def test_take_effect_question_is_not_rejected_as_missing_duration(self):
        query = Query(
            query_id="S3",
            question="When does cancellation take effect?",
            expected_doc_titles=["Subscription cancellation and invoices"],
            ground_truth_answer_points=[],
        )
        retrieval = RetrievalResult(
            query_id="S3",
            question=query.question,
            top_k=[
                RetrievalHit(
                    rank=1,
                    chunk_id="chunk_4",
                    doc_title="Subscription cancellation and invoices",
                    score=5.46,
                    chunk_text=(
                        "Cancellation takes effect at the end of the current billing period."
                    ),
                )
            ],
        )

        answer = generate_answer(query, retrieval)

        self.assertEqual(answer.answer_label, "grounded_answer")
        self.assertEqual(
            answer.answer,
            "Cancellation takes effect at the end of the current billing period. "
            "[Subscription cancellation and invoices §chunk_4]",
        )

    def test_query_id_mismatch_raises_value_error(self):
        query = Query(
            query_id="q_original",
            question="How can I withdraw money from my bank account?",
            expected_doc_titles=[],
            ground_truth_answer_points=[],
        )
        retrieval = RetrievalResult(
            query_id="q_other",
            question=query.question,
            top_k=[],
        )

        with self.assertRaisesRegex(ValueError, "query.query_id must match retrieval.query_id"):
            generate_answer(query, retrieval)


if __name__ == "__main__":
    unittest.main()
