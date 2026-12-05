"""Environment diagnostic script verifying paths, runtime profile, and dependencies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exam_ml.cli.main import run_doctor_checks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify exam_ml runtime environment")
    parser.add_argument(
        "--runtime",
        choices=["local", "kaggle", "colab", "cloud"],
        default=None,
        help="Runtime profile to verify (auto-detected if omitted)",
    )
    args = parser.parse_args()
    report = run_doctor_checks(runtime=args.runtime)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
