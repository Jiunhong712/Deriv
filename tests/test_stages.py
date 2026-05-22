from __future__ import annotations

import unittest

from rag_core.constants import STAGES
from rag_core.stages import StageGuard, StageTransitionError


class StageGuardTests(unittest.TestCase):
    def test_starts_at_init_and_advances_through_stages_in_order(self) -> None:
        guard = StageGuard()

        self.assertEqual("INIT", guard.current)

        for stage in STAGES[1:]:
            guard.advance(stage)
            self.assertEqual(stage, guard.current)

    def test_rejects_advancing_to_answers_before_retrieval_complete(self) -> None:
        guard = StageGuard(current="INDEX_BUILT")

        with self.assertRaises(StageTransitionError):
            guard.advance("ANSWERS_GENERATED")

        self.assertEqual("INDEX_BUILT", guard.current)

    def test_rejects_unknown_stage(self) -> None:
        guard = StageGuard()

        with self.assertRaises(StageTransitionError):
            guard.advance("UNKNOWN_STAGE")

        self.assertEqual("INIT", guard.current)

    def test_rejects_invalid_current_stage(self) -> None:
        guard = StageGuard(current="BAD_STAGE")

        with self.assertRaises(StageTransitionError):
            guard.advance("DOCUMENTS_LOADED")

        self.assertEqual("BAD_STAGE", guard.current)

    def test_rejects_advancing_after_results_finalised(self) -> None:
        guard = StageGuard(current="RESULTS_FINALISED")

        with self.assertRaisesRegex(StageTransitionError, "already finalised"):
            guard.advance("RESULTS_FINALISED")

        self.assertEqual("RESULTS_FINALISED", guard.current)


if __name__ == "__main__":
    unittest.main()
