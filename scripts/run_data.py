"""Entrypoint for Phase 1 dataset auditing, preparation, and verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.inspect_bdd100k import audit_bdd100k_schema
from src.data.prepare_dataset import build_dataset
from src.data.verify_labels import run_verification


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and verify YOLO dataset.")
    parser.add_argument("--config", default="configs/dataset.yaml")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if not args.verify_only:
        bdd_report = audit_bdd100k_schema(args.config)
        print("BDD100K schema audit:", json.dumps(bdd_report["target_class_counts"], indent=2))
        prep_report = build_dataset(args.config)
        print("Dataset preparation summary:", json.dumps(prep_report["counts"], indent=2))

    verify_report = run_verification(args.config)
    print("Dataset verification passed:", json.dumps(verify_report["splits"], indent=2))


if __name__ == "__main__":
    main()
