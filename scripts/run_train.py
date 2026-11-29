"""Entrypoint for Phase 2 two-stage YOLO11 training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11 models with two-stage fine-tuning.")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--dataset", default="configs/dataset.yaml")
    args = parser.parse_args()

    summary = run_training(args.config, args.dataset)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
