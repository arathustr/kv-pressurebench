from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kv_pressurebench.cli import main  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the reproducible CPU-only KV PressureBench smoke benchmark.")
    parser.add_argument("--out", default="artifacts/runs/dry-smoke")
    parser.add_argument("--results-json", default="results/dry_smoke.json")
    parser.add_argument("--preset", default="tiny-ci")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    raise SystemExit(
        main(
            [
                "run",
                "--preset",
                args.preset,
                "--backend",
                "sim",
                "--out",
                args.out,
                "--results-json",
                args.results_json,
            ]
        )
    )

