"""Homography-based Bird's-Eye View (BEV) with metric grid and Phase 3 distance cross-check."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import load_yaml, resolve_repo_path
from src.distance.estimator import CameraIntrinsics, FusedDistanceEstimator
from src.models.infer import resolve_weights_path
from src.viz.annotate import (
    CLASS_COLORS_BGR,
    DetectionWithDistance,
    draw_detections,
    format_distance_label,
)


def compute_ground_homographies(
    intrinsics: CameraIntrinsics,
    camera_height_m: float,
    camera_pitch_rad: float,
    x_min_m: float,
    x_max_m: float,
    z_min_m: float,
    z_max_m: float,
    pixels_per_meter: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Compute image<->ground and image->BEV homographies from pinhole intrinsics & extrinsics."""
    k_mat = np.array(
        [
            [intrinsics.fx_px, 0.0, intrinsics.cx_px],
            [0.0, intrinsics.fy_px, intrinsics.cy_px],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    s_th = math.sin(camera_pitch_rad)
    c_th = math.cos(camera_pitch_rad)
    # Maps [X_m, Z_m, 1]^T on the road plane (Y_world=0) to homogeneous camera coords [x_c, y_c, z_c]^T
    ground_to_cam = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -s_th, camera_height_m * c_th],
            [0.0, c_th, camera_height_m * s_th],
        ],
        dtype=np.float64,
    )
    h_img_from_ground = k_mat @ ground_to_cam
    h_ground_from_img = np.linalg.inv(h_img_from_ground)

    ppm = float(pixels_per_meter)
    bev_w = int(round((x_max_m - x_min_m) * ppm))
    bev_h = int(round((z_max_m - z_min_m) * ppm))
    # BEV pixel (u_bev, v_bev) -> metric ground (X, Z) with +Z pointing upward
    a_bev_to_ground = np.array(
        [
            [1.0 / ppm, 0.0, x_min_m],
            [0.0, -1.0 / ppm, z_max_m],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    h_img_from_bev = h_img_from_ground @ a_bev_to_ground
    h_bev_from_img = np.linalg.inv(h_img_from_bev)
    return h_bev_from_img, h_ground_from_img, h_img_from_ground, (bev_w, bev_h)


def project_image_point_to_ground(
    u: float, v: float, h_ground_from_img: np.ndarray
) -> tuple[float, float] | None:
    """Project an image pixel (u, v) onto ground-plane metric coordinates (X_m, Z_m)."""
    pt = h_ground_from_img @ np.array([u, v, 1.0], dtype=np.float64)
    if abs(pt[2]) < 1e-8:
        return None
    x_m = float(pt[0] / pt[2])
    z_m = float(pt[1] / pt[2])
    if z_m <= 0.0:
        return None
    return x_m, z_m


def render_bev_map(
    image_bgr: np.ndarray,
    detections: list[DetectionWithDistance],
    intrinsics: CameraIntrinsics,
    estimator: FusedDistanceEstimator,
    bev_cfg: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, float | str]]]:
    """Warp an image to metric BEV, overlay grid & detections, and return cross-check records."""
    x_min = float(bev_cfg["x_min_m"])
    x_max = float(bev_cfg["x_max_m"])
    z_min = float(bev_cfg["z_min_m"])
    z_max = float(bev_cfg["z_max_m"])
    ppm = int(bev_cfg["pixels_per_meter"])
    step_x = float(bev_cfg["grid_step_x_m"])
    step_z = float(bev_cfg["grid_step_z_m"])

    h_bev_from_img, h_ground_from_img, _h_ig, (bev_w, bev_h) = compute_ground_homographies(
        intrinsics=intrinsics,
        camera_height_m=estimator.extrinsics.camera_height_m,
        camera_pitch_rad=estimator.extrinsics.camera_pitch_rad,
        x_min_m=x_min,
        x_max_m=x_max,
        z_min_m=z_min,
        z_max_m=z_max,
        pixels_per_meter=ppm,
    )

    bev = cv2.warpPerspective(
        image_bgr,
        h_bev_from_img,
        (bev_w, bev_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(24, 24, 24),
    )

    # Draw metric grid
    gx = x_min
    while gx <= x_max + 1e-6:
        px = int(round((gx - x_min) * ppm))
        color = (120, 120, 120) if abs(gx) < 1e-6 else (65, 65, 65)
        cv2.line(bev, (px, 0), (px, bev_h - 1), color, 1)
        cv2.putText(
            bev, f"{gx:+.0f}m", (max(2, px - 14), bev_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 190, 190), 1
        )
        gx += step_x

    gz = math.ceil(z_min / step_z) * step_z
    while gz <= z_max + 1e-6:
        py = int(round((z_max - gz) * ppm))
        cv2.line(bev, (0, py), (bev_w - 1, py), (75, 75, 75), 1)
        cv2.putText(
            bev, f"{gz:.0f}m", (6, max(14, py - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1
        )
        gz += step_z

    # Ego camera reference arrow at bottom center
    ego_px = int(round((0.0 - x_min) * ppm))
    cv2.drawMarker(bev, (ego_px, bev_h - 16), (0, 255, 0), cv2.MARKER_TRIANGLE_UP, 14, 2)

    crosscheck: list[dict[str, float | str]] = []
    for det in detections:
        x1, _y1, x2, y2 = det.bbox_xyxy
        u_bot = 0.5 * (x1 + x2)
        v_bot = y2
        projected = project_image_point_to_ground(u_bot, v_bot, h_ground_from_img)
        z_gp = estimator.ground_plane.estimate(det.bbox_xyxy, det.class_name, intrinsics)
        if projected is None or z_gp is None:
            continue
        x_bev, z_bev = projected
        if not (x_min <= x_bev <= x_max and z_min <= z_bev <= z_max):
            continue

        px = int(round((x_bev - x_min) * ppm))
        py = int(round((z_max - z_bev) * ppm))
        color = CLASS_COLORS_BGR.get(det.class_name, (0, 255, 0))
        cv2.circle(bev, (px, py), 6, color, -1)
        cv2.circle(bev, (px, py), 7, (255, 255, 255), 1)
        cv2.putText(
            bev,
            format_distance_label(det.class_name, z_bev),
            (min(bev_w - 95, px + 8), max(14, py + 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        gp_diff_pct = abs(z_bev - z_gp) / max(1e-6, z_gp) * 100.0
        fused_diff_pct = abs(z_bev - det.distance_m) / max(1e-6, det.distance_m) * 100.0
        crosscheck.append(
            {
                "class": det.class_name,
                "x_bev_m": round(x_bev, 3),
                "z_bev_m": round(z_bev, 3),
                "z_ground_plane_m": round(z_gp, 3),
                "z_fused_m": round(det.distance_m, 3),
                "gp_vs_bev_diff_pct": round(gp_diff_pct, 4),
                "fused_vs_bev_diff_pct": round(fused_diff_pct, 2),
            }
        )

    cv2.putText(
        bev, "Bird's-Eye View (Metric)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
    )
    return bev, crosscheck


def run_bev_pipeline(
    extra_cfg_path: str | Path,
    distance_cfg_path: str | Path,
    train_cfg_path: str | Path,
    sample_images: list[Path],
) -> dict[str, Any]:
    """Generate BEV panels and Phase 3 distance cross-check tables."""
    extra_cfg = load_yaml(extra_cfg_path)
    train_cfg = load_yaml(train_cfg_path)
    bev_cfg = extra_cfg["bev"]
    out_dir = resolve_repo_path(extra_cfg["output_dir"]) / "bev"
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = resolve_weights_path(train_cfg)
    model = YOLO(str(weights))
    est = FusedDistanceEstimator.from_yaml(distance_cfg_path)
    conf_th = float(train_cfg["inference"]["conf_threshold"])
    iou_th = float(train_cfg["inference"]["iou_threshold"])
    imgsz = int(train_cfg["imgsz"])

    all_checks: list[dict[str, Any]] = []
    saved_panels: list[str] = []

    for idx, img_path in enumerate(sample_images[: int(bev_cfg["sample_count"])]):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        intr = est.intrinsics_for_image(w, h)
        res = model.predict(source=str(img_path), imgsz=imgsz, conf=conf_th, iou=iou_th, verbose=False)[0]
        dets: list[DetectionWithDistance] = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box, score, cid in zip(
                res.boxes.xyxy.cpu().tolist(),
                res.boxes.conf.cpu().tolist(),
                [int(c) for c in res.boxes.cls.cpu().tolist()],
                strict=True,
            ):
                cname = str(res.names[cid])
                d = est.estimate_box(
                    (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    cname,
                    intrinsics=intr,
                )
                dets.append(
                    DetectionWithDistance(
                        class_name=cname,
                        confidence=float(score),
                        bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        distance_m=d.distance_m,
                        lateral_x_m=d.lateral_x_m,
                        method_used=d.method_used,
                    )
                )

        cam_vis = draw_detections(img, dets, show_header="Camera Perspective")
        bev_vis, checks = render_bev_map(img, dets, intr, est, bev_cfg)
        for c in checks:
            c["image"] = img_path.name
            all_checks.append(c)

        # Match panel heights side-by-side
        target_h = bev_vis.shape[0]
        cam_w = int(round(cam_vis.shape[1] * (target_h / cam_vis.shape[0])))
        cam_resized = cv2.resize(cam_vis, (cam_w, target_h))
        combined = np.hstack([cam_resized, bev_vis])
        out_img = out_dir / f"bev_{idx:02d}_{img_path.stem}.jpg"
        cv2.imwrite(str(out_img), combined)
        saved_panels.append(str(out_img))

    if all_checks:
        csv_path = out_dir / "bev_crosscheck.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_checks[0].keys()))
            writer.writeheader()
            writer.writerows(all_checks)

        mean_gp_diff = float(np.mean([c["gp_vs_bev_diff_pct"] for c in all_checks]))
        mean_fused_diff = float(np.mean([c["fused_vs_bev_diff_pct"] for c in all_checks]))
        md_lines = [
            "# Homography BEV vs. Phase 3 Distance Cross-Check",
            "",
            f"- **Objects cross-checked**: {len(all_checks)}",
            f"- **Mean |Z_BEV - Z_ground_plane| / Z_ground_plane**: `{mean_gp_diff:.6f}%` (mathematically exact homography equivalence)",
            f"- **Mean |Z_BEV - Z_fused| / Z_fused**: `{mean_fused_diff:.2f}%`",
            "",
            "| Image | Class | X_BEV (m) | Z_BEV (m) | Z_GroundPlane (m) | Z_Fused (m) | GP Diff (%) | Fused Diff (%) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for c in all_checks[:25]:
            md_lines.append(
                f"| {c['image']} | {c['class']} | {c['x_bev_m']:+.2f} | {c['z_bev_m']:.2f} | "
                f"{c['z_ground_plane_m']:.2f} | {c['z_fused_m']:.2f} | {c['gp_vs_bev_diff_pct']:.4f}% | {c['fused_vs_bev_diff_pct']:.2f}% |"
            )
        (out_dir / "bev_crosscheck.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {"panels": saved_panels, "crosschecked_objects": len(all_checks)}
