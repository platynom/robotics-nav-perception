"""Entrypoint for Phase 5 extra credit (BEV homography, cone tracking, epipolar diagram)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_yaml, resolve_repo_path
from src.viz.bev import run_bev_pipeline
from src.viz.epipolar_fig import generate_epipolar_diagram
from src.viz.tracking import run_cone_tracking


def _find_cone_barrier_test_images(dataset_cfg_path: str) -> list[Path]:
    ds_cfg = load_yaml(dataset_cfg_path)
    proc_dir = resolve_repo_path(ds_cfg["paths"]["processed_dir"])
    img_dir = proc_dir / "images" / "test"
    lbl_dir = proc_dir / "labels" / "test"
    cone_imgs: list[Path] = []
    for img_path in sorted(img_dir.glob("*")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        cids = {
            int(float(line.split()[0]))
            for line in lbl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        if 0 in cids or 1 in cids:
            cone_imgs.append(img_path)
    return cone_imgs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 extra credit deliverables.")
    parser.add_argument("--config", default="configs/extra_credit.yaml")
    parser.add_argument("--distance-config", default="configs/distance.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    args = parser.parse_args()

    cone_imgs = _find_cone_barrier_test_images(args.dataset_config)
    bev_summary = run_bev_pipeline(args.config, args.distance_config, args.train_config, cone_imgs)
    trk_summary = run_cone_tracking(args.config, args.distance_config, args.train_config, cone_imgs)
    epi_fig = generate_epipolar_diagram(args.config)

    print(
        json.dumps(
            {"bev": bev_summary, "tracking": trk_summary, "epipolar_diagram": str(epi_fig)},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
