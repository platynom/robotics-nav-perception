"""Entrypoint for single-use Phase 2 test evaluation and failure analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.evaluate import evaluate_test_once


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate final model once on test split.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--dataset", default="configs/dataset.yaml")
    args = parser.parse_args()

    results = evaluate_test_once(args.config, args.dataset)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
