from __future__ import annotations

from pathlib import Path

from rag_core.pipeline import run_pipeline


def main() -> int:
    final_stage = run_pipeline(Path("."))
    print(f"Pipeline completed: {final_stage}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
