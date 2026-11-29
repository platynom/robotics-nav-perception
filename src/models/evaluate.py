"""Single-use test set evaluation and visual failure-case analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import load_yaml, resolve_repo_path
from src.models.train import _extract_val_metrics


def _iou_xyxy(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _load_gt_xyxy(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, list[float]]]:
    if not label_path.exists():
        return []
    boxes: list[tuple[int, list[float]]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(float(parts[0]))
        xc, yc, bw, bh = (float(x) for x in parts[1:])
        x1 = (xc - bw / 2.0) * img_w
        y1 = (yc - bh / 2.0) * img_h
        x2 = (xc + bw / 2.0) * img_w
        y2 = (yc + bh / 2.0) * img_h
        boxes.append((cid, [x1, y1, x2, y2]))
    return boxes


def _analyze_failures(
    model: YOLO,
    processed_dir: Path,
    class_names: dict[int, str],
    eval_dir: Path,
    imgsz: int,
    conf_th: float,
    iou_th: float,
    max_images: int,
) -> dict[str, Any]:
    test_img_dir = processed_dir / "images" / "test"
    test_lbl_dir = processed_dir / "labels" / "test"
    fail_dir = eval_dir / "failures"
    fail_dir.mkdir(parents=True, exist_ok=True)
    for old in fail_dir.glob("*.jpg"):
        old.unlink()

    scored_cases: list[dict[str, Any]] = []
    total_fp = 0
    total_fn = 0
    confusion_pairs: dict[str, int] = {}

    for img_path in sorted(test_img_dir.glob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = _load_gt_xyxy(test_lbl_dir / f"{img_path.stem}.txt", w, h)

        res = model.predict(
            source=str(img_path), imgsz=imgsz, conf=conf_th, iou=0.5, verbose=False
        )[0]
        preds: list[tuple[int, float, list[float]]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box, score, cid in zip(
                res.boxes.xyxy.cpu().tolist(),
                res.boxes.conf.cpu().tolist(),
                [int(c) for c in res.boxes.cls.cpu().tolist()],
                strict=True,
            ):
                preds.append((cid, float(score), [float(v) for v in box]))

        matched_gt: set[int] = set()
        fp_list: list[tuple[int, float, list[float], str]] = []
        for pcid, pscore, pbox in sorted(preds, key=lambda x: -x[1]):
            best_iou = 0.0
            best_gi = -1
            for gi, (gcid, gbox) in enumerate(gt_boxes):
                if gi in matched_gt or gcid != pcid:
                    continue
                iou = _iou_xyxy(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi
            if best_iou >= iou_th and best_gi >= 0:
                matched_gt.add(best_gi)
            else:
                # Check if it overlaps a different class GT (classification confusion)
                reason = "FP"
                for gcid, gbox in gt_boxes:
                    if gcid != pcid and _iou_xyxy(pbox, gbox) >= iou_th:
                        pair = f"{class_names[gcid]}->{class_names[pcid]}"
                        confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
                        reason = f"Miscls({pair})"
                        break
                fp_list.append((pcid, pscore, pbox, reason))

        fn_list = [gt_boxes[gi] for gi in range(len(gt_boxes)) if gi not in matched_gt]
        total_fp += len(fp_list)
        total_fn += len(fn_list)

        err_score = len(fp_list) + len(fn_list)
        if err_score > 0:
            scored_cases.append(
                {
                    "img_path": img_path,
                    "gt_boxes": gt_boxes,
                    "matched_gt": matched_gt,
                    "fp_list": fp_list,
                    "fn_list": fn_list,
                    "err_score": err_score,
                }
            )

    scored_cases.sort(key=lambda c: -c["err_score"])
    selected = scored_cases[:max_images]
    saved_files: list[str] = []

    for idx, case in enumerate(selected):
        img = cv2.imread(str(case["img_path"]))
        if img is None:
            continue
        # Green = matched GT, Yellow = missed GT (FN), Red = False Positive / Misclassification
        for gi, (gcid, gbox) in enumerate(case["gt_boxes"]):
            x1, y1, x2, y2 = (int(round(v)) for v in gbox)
            if gi in case["matched_gt"]:
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
            else:
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 2)
                cv2.putText(
                    img,
                    f"FN:{class_names[gcid]}",
                    (x1, max(16, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 220, 255),
                    2,
                )
        for pcid, pscore, pbox, reason in case["fp_list"]:
            x1, y1, x2, y2 = (int(round(v)) for v in pbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                img,
                f"{reason}:{class_names[pcid]} {pscore:.2f}",
                (x1, min(img.shape[0] - 6, y2 + 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

        out_name = f"fail_{idx:02d}_{case['img_path'].stem}.jpg"
        cv2.imwrite(str(fail_dir / out_name), img)
        saved_files.append(out_name)

    # Also stitch a compact failure summary grid if any failure images exist
    if saved_files:
        tiles = [cv2.resize(cv2.imread(str(fail_dir / f)), (480, 300)) for f in saved_files[:6]]
        cols = min(3, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        grid = np.zeros((rows * 300, cols * 480, 3), dtype=np.uint8)
        for i, tile in enumerate(tiles):
            r, c = divmod(i, cols)
            grid[r * 300 : (r + 1) * 300, c * 480 : (c + 1) * 480] = tile
        cv2.imwrite(str(eval_dir / "failure_grid.png"), grid)

    md_lines = [
        "# Test Set Failure-Case Analysis",
        "",
        f"- **Evaluation threshold**: `conf >= {conf_th}`, `IoU >= {iou_th}`",
        f"- **Total False Positives (test split)**: {total_fp}",
        f"- **Total False Negatives / Missed GT (test split)**: {total_fn}",
        f"- **Class confusions**: {confusion_pairs if confusion_pairs else 'None at IoU >= 0.50'}",
        "",
        "## Legend for `results/eval/failures/`",
        "- **Green**: True Positive ground truth",
        "- **Yellow (`FN:<class>`)**: Missed ground-truth object (typically small/distant or heavily occluded cones/barriers)",
        "- **Red (`FP:<class>`)**: False positive or class confusion (e.g. orange barrels/drums or non-stop octagonal/red signs)",
        "",
        "## Saved Failure Overlays",
    ]
    for f in saved_files:
        md_lines.append(f"- `results/eval/failures/{f}`")
    (eval_dir / "failure_analysis.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "total_fp": total_fp,
        "total_fn": total_fn,
        "confusion_pairs": confusion_pairs,
        "saved_images": saved_files,
    }


def evaluate_test_once(train_config_path: str | Path, dataset_config_path: str | Path) -> dict[str, Any]:
    """Evaluate final locked model(s) once on the test split and write failure analysis."""
    train_cfg = load_yaml(train_config_path)
    ds_cfg = load_yaml(dataset_config_path)
    data_yaml = resolve_repo_path(ds_cfg["paths"]["data_yaml"])
    processed_dir = resolve_repo_path(ds_cfg["paths"]["processed_dir"])
    class_names = {int(k): str(v) for k, v in ds_cfg["dataset"]["classes"].items()}
    eval_dir = resolve_repo_path(train_cfg["paths"]["eval_root"])
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_cfg = train_cfg["eval"]

    results: dict[str, Any] = {}
    primary_weights = resolve_repo_path(train_cfg["paths"]["primary_weights_export"])
    primary_model = YOLO(str(primary_weights))
    test_res = primary_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=int(train_cfg["imgsz"]),
        batch=1,
        conf=float(eval_cfg["val_conf"]),
        iou=float(eval_cfg["val_iou"]),
        device=str(train_cfg["device"]),
        project=str(eval_dir),
        name="yolo11n_test",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    results["yolo11n"] = _extract_val_metrics(test_res, class_names)
    results["failure_analysis"] = _analyze_failures(
        primary_model,
        processed_dir,
        class_names,
        eval_dir,
        int(train_cfg["imgsz"]),
        float(eval_cfg["failure_conf"]),
        float(eval_cfg["failure_iou"]),
        int(eval_cfg["max_failure_images"]),
    )

    sec_weights = resolve_repo_path(train_cfg["paths"]["secondary_weights_export"])
    if sec_weights.exists():
        sec_model = YOLO(str(sec_weights))
        sec_res = sec_model.val(
            data=str(data_yaml),
            split="test",
            imgsz=int(train_cfg["imgsz"]),
            batch=1,
            conf=float(eval_cfg["val_conf"]),
            iou=float(eval_cfg["val_iou"]),
            device=str(train_cfg["device"]),
            project=str(eval_dir),
            name="yolo11s_test",
            exist_ok=True,
            plots=True,
            verbose=False,
        )
        results["yolo11s"] = _extract_val_metrics(sec_res, class_names)

    (eval_dir / "test_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
