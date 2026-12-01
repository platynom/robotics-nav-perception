"""Render excluded figures using a local, prepared YOLO dataset."""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_yaml  # noqa: E402
from src.data.verify_labels import _draw_overlay  # noqa: E402
from src.models.infer import infer_images  # noqa: E402
from src.optimize.benchmark import _render_before_after  # noqa: E402


def load_figures() -> dict[str, list[str]]:
    rows = (ROOT / "docs/DATA_SOURCES.md").read_text(encoding="utf-8").splitlines()
    figures = {}
    for line in rows:
        if line.startswith("| `results/"):
            path, _, _, frames = line.strip("|").split("|")
            figures[path.strip().strip("`")] = re.findall(r"`([^`]+)`", frames)
    return figures


def render_labels(images: list[Path], output: Path, *, batch: bool) -> None:
    cfg = load_yaml(ROOT / "configs/dataset.yaml")
    names = {int(key): name for key, name in cfg["dataset"]["classes"].items()}
    tiles = []
    for image in images:
        label = image.parents[2] / "labels" / image.parent.name / (image.stem + ".txt")
        boxes = []
        if label.is_file():
            for line in label.read_text(encoding="utf-8").splitlines():
                cls, x, y, w, h = line.split()
                boxes.append((int(cls), float(x), float(y), float(w), float(h)))
        tiles.append(_draw_overlay(image, boxes, names))
    write_grid(tiles, output, column_major=batch)


def write_grid(
    tiles: list[np.ndarray], output: Path, *, column_major: bool = False
) -> None:
    if len(tiles) == 1:
        canvas = tiles[0]
    else:
        cols = math.ceil(math.sqrt(len(tiles)))
        rows = math.ceil(len(tiles) / cols)
        canvas = np.zeros((rows * 240, cols * 384, 3), dtype=np.uint8)
        for index, tile in enumerate(tiles):
            if column_major:
                col, row = divmod(index, rows)
            else:
                row, col = divmod(index, cols)
            canvas[row * 240 : (row + 1) * 240, col * 384 : (col + 1) * 384] = cv2.resize(
                tile, (384, 240)
            )
    if not cv2.imwrite(str(output), canvas):
        raise OSError(f"Could not write {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    figures = load_figures()
    parser.add_argument("--dataset", type=Path, required=True, help="Prepared dataset root")
    parser.add_argument("--figure", required=True, choices=figures)
    parser.add_argument("--out", type=Path, default=ROOT / "results/reproduced")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/yolo11n_best.pt")
    parser.add_argument("--onnx-int8", type=Path)
    parser.add_argument("--openvino-int8", type=Path)
    parser.add_argument("--pruned", type=Path)
    args = parser.parse_args()
    local = {
        image.stem: image.resolve()
        for image in (args.dataset / "images").glob("*/*")
        if image.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }
    ids = figures[args.figure]
    if not ids:
        parser.error("The historical figure has no recoverable frame IDs.")
    missing = set(ids) - local.keys()
    if missing:
        parser.error(f"Missing local source frames: {', '.join(sorted(missing))}")
    images = [local[frame] for frame in ids]
    output = args.out.resolve() / args.figure.removeprefix("results/")
    output.parent.mkdir(parents=True, exist_ok=True)
    train_cfg = ROOT / "configs/train.yaml"
    distance_cfg = ROOT / "configs/distance.yaml"
    batch = "_batch" in output.name

    if "/before_after/" in args.figure:
        if not all([args.onnx_int8, args.openvino_int8, args.pruned]):
            parser.error("Comparison requires --onnx-int8, --openvino-int8 and --pruned.")
        panels = [
            ("Before: PyTorch FP32", args.weights.resolve(), "cpu"),
            ("After: ONNX INT8", args.onnx_int8.resolve(), "cpu"),
            ("After: OpenVINO INT8", args.openvino_int8.resolve(), "cpu"),
            ("After: Pruned + FT", args.pruned.resolve(), "cpu"),
        ]
        with TemporaryDirectory() as tmp:
            rendered = _render_before_after(
                panels, images, Path(tmp), load_yaml(train_cfg), distance_cfg
            )
            output.write_bytes(Path(rendered[0]).read_bytes())
    elif "/distance/" in args.figure or output.name.endswith("_pred.jpg"):
        rendered = infer_images(
            images, output.parent / output.stem, train_cfg, distance_cfg,
            weights_override=str(args.weights.resolve()), device="cpu",
        )
        write_grid(
            [cv2.imread(result["output"]) for result in rendered], output, column_major=batch
        )
    else:
        render_labels(images, output, batch=batch)
    print(output)


if __name__ == "__main__":
    main()
