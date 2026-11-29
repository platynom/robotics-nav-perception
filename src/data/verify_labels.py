"""Validate YOLO dataset integrity and render random class label overlays."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.config import load_yaml, resolve_repo_path

CLASS_COLORS = {
    0: (0, 140, 255),  # cone: orange (BGR)
    1: (0, 215, 255),  # barrier: amber/yellow (BGR)
    2: (0, 0, 255),    # stop_sign: red (BGR)
}


def validate_yolo_label_line(line: str, num_classes: int) -> tuple[int, float, float, float, float]:
    """Parse and validate a single YOLO annotation line."""
    parts = line.strip().split()
    if len(parts) != 5:
        raise ValueError(f"Expected 5 columns, got {len(parts)}: {line!r}")
    cls_f = float(parts[0])
    if not cls_f.is_integer():
        raise ValueError(f"Non-integer class id: {parts[0]!r}")
    cls_id = int(cls_f)
    if cls_id < 0 or cls_id >= num_classes:
        raise ValueError(f"Class id out of range [0, {num_classes - 1}]: {cls_id}")

    xc, yc, w, h = (float(x) for x in parts[1:])
    for name, val in (("xc", xc), ("yc", yc), ("w", w), ("h", h)):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value for {name}: {val}")
    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
        raise ValueError(f"Center coordinates out of [0, 1]: xc={xc}, yc={yc}")
    if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise ValueError(f"Box dimensions out of (0, 1]: w={w}, h={h}")
    return cls_id, xc, yc, w, h


def audit_yolo_dataset(cfg: dict[str, Any]) -> dict[str, Any]:
    """Check images and labels across train/val/test splits for corruption or empty files."""
    processed_dir = resolve_repo_path(cfg["paths"]["processed_dir"])
    classes: dict[int, str] = {int(k): v for k, v in cfg["dataset"]["classes"].items()}
    num_classes = len(classes)

    report: dict[str, Any] = {
        "splits": {},
        "errors": [],
        "empty_label_files": [],
        "corrupt_label_files": [],
        "corrupt_images": [],
        "orphan_labels": [],
    }
    class_image_boxes: dict[int, list[tuple[Path, list[tuple[int, float, float, float, float]]]]] = (
        defaultdict(list)
    )

    for split in ("train", "val", "test"):
        img_dir = processed_dir / "images" / split
        lbl_dir = processed_dir / "labels" / split
        images = sorted(
            p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        labels = sorted(lbl_dir.glob("*.txt"))

        image_stems = {p.stem: p for p in images}
        label_stems = {p.stem: p for p in labels}

        for stem, lbl_path in label_stems.items():
            if stem not in image_stems:
                report["orphan_labels"].append(str(lbl_path))

        for img_path in images:
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
                if w <= 0 or h <= 0:
                    raise ValueError(f"Invalid dimensions {(w, h)}")
            except Exception as exc:
                report["corrupt_images"].append(f"{img_path}: {exc}")

        inst_counts = {name: 0 for name in classes.values()}
        labeled_images = 0
        background_images = 0

        for stem, img_path in image_stems.items():
            lbl_path = lbl_dir / f"{stem}.txt"
            if not lbl_path.exists():
                background_images += 1
                continue
            raw_text = lbl_path.read_text(encoding="utf-8").strip()
            if not raw_text:
                report["empty_label_files"].append(str(lbl_path))
                continue
            parsed_boxes: list[tuple[int, float, float, float, float]] = []
            for line_no, line in enumerate(raw_text.splitlines(), start=1):
                try:
                    box = validate_yolo_label_line(line, num_classes)
                    parsed_boxes.append(box)
                    inst_counts[classes[box[0]]] += 1
                except Exception as exc:
                    report["corrupt_label_files"].append(f"{lbl_path}:{line_no}: {exc}")
            if parsed_boxes:
                labeled_images += 1
                present = {b[0] for b in parsed_boxes}
                for cid in present:
                    class_image_boxes[cid].append((img_path, parsed_boxes))

        report["splits"][split] = {
            "total_images": len(images),
            "labeled_images": labeled_images,
            "hard_negative_images": background_images,
            "label_files": len(labels),
            "instances": inst_counts,
        }

    min_train = int(cfg["split"]["min_train_instances_per_class"])
    train_inst = report["splits"]["train"]["instances"]
    for cname, cnt in train_inst.items():
        if cnt < min_train:
            report["errors"].append(
                f"Train class '{cname}' has {cnt} instances (< {min_train} required)"
            )

    if report["empty_label_files"]:
        report["errors"].append(f"Found {len(report['empty_label_files'])} empty label files")
    if report["corrupt_label_files"]:
        report["errors"].append(f"Found {len(report['corrupt_label_files'])} corrupt label lines")
    if report["corrupt_images"]:
        report["errors"].append(f"Found {len(report['corrupt_images'])} corrupt images")
    if report["orphan_labels"]:
        report["errors"].append(f"Found {len(report['orphan_labels'])} orphan label files")

    report["_class_image_boxes"] = class_image_boxes
    return report


def _draw_overlay(
    img_path: Path,
    boxes: list[tuple[int, float, float, float, float]],
    classes: dict[int, str],
) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"Failed to read image: {img_path}")
    h, w = img.shape[:2]
    for cls_id, xc, yc, bw, bh in boxes:
        x1 = max(0, int((xc - bw / 2.0) * w))
        y1 = max(0, int((yc - bh / 2.0) * h))
        x2 = min(w - 1, int((xc + bw / 2.0) * w))
        y2 = min(h - 1, int((yc + bh / 2.0) * h))
        color = CLASS_COLORS.get(cls_id, (0, 255, 0))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = classes[cls_id]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty1 = max(0, y1 - th - 6)
        cv2.rectangle(img, (x1, ty1), (x1 + tw + 6, y1), color, -1)
        cv2.putText(
            img,
            label,
            (x1 + 3, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return img


def render_label_overlays(
    cfg: dict[str, Any],
    class_image_boxes: dict[int, list[tuple[Path, list[tuple[int, float, float, float, float]]]]],
) -> dict[str, Any]:
    """Render random overlays per class and stitch contact grids for visual inspection."""
    out_root = resolve_repo_path(cfg["paths"]["label_check_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    classes: dict[int, str] = {int(k): v for k, v in cfg["dataset"]["classes"].items()}
    n_overlays = int(cfg["verification"]["overlays_per_class"])
    cols = int(cfg["verification"]["grid_cols"])
    rows = int(cfg["verification"]["grid_rows"])
    rng = random.Random(int(cfg["dataset"]["seed"]))

    rendered: dict[str, Any] = {}
    tile_w, tile_h = 384, 240

    for cid, cname in classes.items():
        cls_dir = out_root / cname
        cls_dir.mkdir(parents=True, exist_ok=True)
        for old in cls_dir.glob("*.jpg"):
            old.unlink()

        candidates = list(class_image_boxes.get(cid, []))
        rng.shuffle(candidates)
        selected = candidates[:n_overlays]
        tiles: list[np.ndarray] = []

        for idx, (img_path, boxes) in enumerate(selected):
            vis = _draw_overlay(img_path, boxes, classes)
            out_file = cls_dir / f"{cname}_{idx:02d}_{img_path.stem}.jpg"
            cv2.imwrite(str(out_file), vis)
            tiles.append(cv2.resize(vis, (tile_w, tile_h)))

        grid = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
        for i, tile in enumerate(tiles[: rows * cols]):
            r, c = divmod(i, cols)
            grid[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile
        grid_path = out_root / f"grid_{cname}.png"
        cv2.imwrite(str(grid_path), grid)
        rendered[cname] = {"count": len(selected), "grid_path": str(grid_path)}

    return rendered


def run_verification(config_path: str | Path) -> dict[str, Any]:
    """Audit dataset and render visual label check overlays."""
    cfg = load_yaml(config_path)
    report = audit_yolo_dataset(cfg)
    class_image_boxes = report.pop("_class_image_boxes")
    rendered = render_label_overlays(cfg, class_image_boxes)
    report["overlays"] = rendered

    out_json = resolve_repo_path(cfg["paths"]["label_check_dir"]) / "dataset_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if report["errors"]:
        raise RuntimeError("Dataset gate failed: " + "; ".join(report["errors"]))
    return report
