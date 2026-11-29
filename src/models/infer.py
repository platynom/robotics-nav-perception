"""End-to-end object detection + geometric distance inference on images."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

from src.config import load_yaml, resolve_repo_path
from src.distance.estimator import FusedDistanceEstimator
from src.viz.annotate import DetectionWithDistance, draw_detections


def resolve_weights_path(train_cfg: dict[str, Any], weights_override: str | None = None) -> Path:
    """Locate trained model weights with clean fallback for fresh clones."""
    if weights_override:
        p = resolve_repo_path(weights_override)
        if not p.exists():
            raise FileNotFoundError(f"Weights not found: {p}")
        return p

    exported = resolve_repo_path(train_cfg["paths"]["primary_weights_export"])
    if exported.exists():
        return exported

    stage2_best = (
        resolve_repo_path(train_cfg["paths"]["output_root"])
        / train_cfg["models"]["primary"]["name"]
        / "stage2"
        / "weights"
        / "best.pt"
    )
    if stage2_best.exists():
        return stage2_best

    raise FileNotFoundError(
        f"No trained weights found at {exported} or {stage2_best}. Run `make train` first."
    )


def infer_images(
    image_inputs: list[Path],
    out_dir: Path,
    train_config_path: str | Path,
    distance_config_path: str | Path,
    weights_override: str | None = None,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Run YOLO11 detection + fused geometric distance estimation and save annotated images."""
    train_cfg = load_yaml(train_config_path)
    weights_path = resolve_weights_path(train_cfg, weights_override)
    estimator = FusedDistanceEstimator.from_yaml(distance_config_path)

    inf_cfg = train_cfg["inference"]
    conf_th = float(inf_cfg["conf_threshold"])
    iou_th = float(inf_cfg["iou_threshold"])
    max_det = int(inf_cfg["max_det"])
    imgsz = int(train_cfg["imgsz"])

    model = YOLO(str(weights_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    for img_path in image_inputs:
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Unable to read image: {img_path}")
        h, w = img.shape[:2]

        predict_kwargs: dict[str, Any] = {
            "source": str(img_path),
            "imgsz": imgsz,
            "conf": conf_th,
            "iou": iou_th,
            "max_det": max_det,
            "verbose": False,
        }
        if device is not None:
            predict_kwargs["device"] = device

        results = model.predict(**predict_kwargs)
        result = results[0]
        names = result.names

        detections: list[DetectionWithDistance] = []
        det_records: list[dict[str, Any]] = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy_list = result.boxes.xyxy.cpu().tolist()
            conf_list = result.boxes.conf.cpu().tolist()
            cls_list = [int(c) for c in result.boxes.cls.cpu().tolist()]
            for box, score, cid in zip(xyxy_list, conf_list, cls_list, strict=True):
                cname = str(names[cid])
                dist_res = estimator.estimate_box(
                    (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    cname,
                    image_size=(w, h),
                )
                detections.append(
                    DetectionWithDistance(
                        class_name=cname,
                        confidence=float(score),
                        bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        distance_m=dist_res.distance_m,
                        lateral_x_m=dist_res.lateral_x_m,
                        method_used=dist_res.method_used,
                    )
                )
                det_records.append(
                    {
                        "class": cname,
                        "confidence": round(float(score), 4),
                        "bbox_xyxy": [round(float(v), 2) for v in box],
                        "distance_m": round(dist_res.distance_m, 2),
                        "pinhole_m": round(dist_res.pinhole_m, 2)
                        if dist_res.pinhole_m is not None
                        else None,
                        "ground_plane_m": round(dist_res.ground_plane_m, 2)
                        if dist_res.ground_plane_m is not None
                        else None,
                        "lateral_x_m": round(dist_res.lateral_x_m, 2),
                        "method": dist_res.method_used,
                        "truncated": dist_res.is_truncated,
                    }
                )

        annotated = draw_detections(img, detections)
        out_img = out_dir / f"{img_path.stem}_annotated.jpg"
        cv2.imwrite(str(out_img), annotated)
        summaries.append(
            {
                "input": str(img_path),
                "output": str(out_img),
                "num_detections": len(detections),
                "detections": det_records,
            }
        )

    summary_json = out_dir / "infer_summary.json"
    summary_json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return summaries
