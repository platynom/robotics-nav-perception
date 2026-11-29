"""Generate Phase 3 sensitivity table and annotated distance sample images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_yaml, resolve_repo_path
from src.distance.sensitivity import generate_sensitivity_table
from src.models.infer import infer_images


def _pick_diverse_samples(dataset_cfg_path: str, max_samples: int) -> list[Path]:
    ds_cfg = load_yaml(dataset_cfg_path)
    proc_dir = resolve_repo_path(ds_cfg["paths"]["processed_dir"])
    test_imgs = proc_dir / "images" / "test"
    test_lbls = proc_dir / "labels" / "test"

    by_bucket: dict[str, list[Path]] = {"cone": [], "barrier": [], "stop_sign": [], "bdd": []}
    for img_path in sorted(test_imgs.glob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl_path = test_lbls / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            by_bucket["bdd"].append(img_path)
            continue
        cids = {
            int(float(line.split()[0]))
            for line in lbl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        if 1 in cids:
            by_bucket["barrier"].append(img_path)
        elif 2 in cids:
            by_bucket["stop_sign"].append(img_path)
        elif 0 in cids:
            by_bucket["cone"].append(img_path)

    selected: list[Path] = []
    # Round-robin pick to guarantee all 3 target classes + BDD100K scenes
    per_bucket = max(1, max_samples // 4)
    for key in ("cone", "barrier", "stop_sign", "bdd"):
        selected.extend(by_bucket[key][:per_bucket])
    # Top up if needed
    remaining = [p for key in ("cone", "barrier", "stop_sign") for p in by_bucket[key][per_bucket:]]
    for p in remaining:
        if len(selected) >= max_samples:
            break
        selected.append(p)
    return selected[:max_samples]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 distance sensitivity and sample inference.")
    parser.add_argument("--distance-config", default="configs/distance.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    args = parser.parse_args()

    sens_info = generate_sensitivity_table(args.distance_config)
    print("Sensitivity table:", json.dumps(sens_info, indent=2))

    dist_cfg = load_yaml(args.distance_config)
    out_dir = resolve_repo_path(dist_cfg["sensitivity"]["output_dir"])
    sample_count = int(dist_cfg["sensitivity"]["sample_image_count"])
    samples = _pick_diverse_samples(args.dataset_config, sample_count)
    if samples:
        summaries = infer_images(
            image_inputs=samples,
            out_dir=out_dir,
            train_config_path=args.train_config,
            distance_config_path=args.distance_config,
        )
        print(f"Saved {len(summaries)} annotated distance images to {out_dir}")


if __name__ == "__main__":
    main()
