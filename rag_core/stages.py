from __future__ import annotations

from dataclasses import dataclass

from rag_core.constants import STAGES


class StageTransitionError(RuntimeError):
    """Raised when a pipeline stage transition is invalid."""


@dataclass
class StageGuard:
    current: str = "INIT"

    def advance(self, next_stage: str) -> None:
        if next_stage not in STAGES:
            raise StageTransitionError(f"Unknown stage: {next_stage}")
        if self.current not in STAGES:
            raise StageTransitionError(f"Unknown current stage: {self.current}")
        if self.current == STAGES[-1]:
            raise StageTransitionError(f"Cannot advance from {self.current}; results already finalised")

        current_index = STAGES.index(self.current)
        expected_stage = STAGES[current_index + 1] if current_index + 1 < len(STAGES) else None

        if next_stage != expected_stage:
            raise StageTransitionError(
                f"Invalid stage transition from {self.current} to {next_stage}; "
                f"expected {expected_stage}"
            )

        self.current = next_stage
