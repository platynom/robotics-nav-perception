"""CLI entrypoint for object detection + geometric distance inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import resolve_repo_path
from src.models.infer import infer_images


def _collect_inputs(image_arg: str) -> list[Path]:
    p = resolve_repo_path(image_arg)
    if p.is_dir():
        imgs = sorted(
            x for x in p.iterdir() if x.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not imgs:
            raise FileNotFoundError(f"No images found in directory: {p}")
        return imgs
    if not p.exists():
        raise FileNotFoundError(f"Input image not found: {p}")
    return [p]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run detection + distance estimation.")
    parser.add_argument("--image", default="assets/sample_road.jpg", help="Image file or folder")
    parser.add_argument("--out", default="results/infer", help="Output directory")
    parser.add_argument("--weights", default=None, help="Optional weights path override")
    parser.add_argument("--device", default=None, help="Optional device override (e.g. cpu or 0)")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--distance-config", default="configs/distance.yaml")
    args = parser.parse_args()

    inputs = _collect_inputs(args.image)
    out_dir = resolve_repo_path(args.out)
    summaries = infer_images(
        image_inputs=inputs,
        out_dir=out_dir,
        train_config_path=args.train_config,
        distance_config_path=args.distance_config,
        weights_override=args.weights,
        device=args.device,
    )
    print(f"Annotated {len(summaries)} image(s) -> {out_dir}")
    if summaries:
        print(json.dumps(summaries[0], indent=2))


if __name__ == "__main__":
    main()
