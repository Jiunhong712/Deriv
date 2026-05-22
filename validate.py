from __future__ import annotations

import sys
from pathlib import Path

from rag_core.validation import ValidationError, validate_artifacts


def main() -> int:
    try:
        validate_artifacts(Path("."))
    except ValidationError as exc:
        print(f"VALIDATION FAILED: {exc}")
        return 1
    print("VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
