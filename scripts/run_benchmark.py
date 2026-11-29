"""Entrypoint for Phase 4 edge optimization and benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.optimize.benchmark import run_benchmarks


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize and benchmark edge variants.")
    parser.add_argument("--config", default="configs/optimize.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--dataset", default="configs/dataset.yaml")
    parser.add_argument("--distance-config", default="configs/distance.yaml")
    args = parser.parse_args()

    payload = run_benchmarks(args.config, args.train_config, args.dataset, args.distance_config)
    print(json.dumps(payload["rows"], indent=2))


if __name__ == "__main__":
    main()
