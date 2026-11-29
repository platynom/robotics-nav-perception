"""Sensitivity analysis for monocular geometric distance estimation."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from src.config import load_yaml, resolve_repo_path
from src.distance.estimator import CameraIntrinsics, FusedDistanceEstimator


def _project_box(
    z_m: float,
    height_m: float,
    width_m: float,
    intrinsics: CameraIntrinsics,
    h_c: float,
    theta: float,
    ground_contact: bool,
) -> tuple[float, float, float, float]:
    if not ground_contact:
        h_px = (intrinsics.fy_px * height_m) / z_m
        w_px = (intrinsics.fx_px * width_m) / z_m
        xc = intrinsics.cx_px
        yc = intrinsics.cy_px - 0.1 * intrinsics.height_px
        return xc - w_px / 2.0, yc - h_px / 2.0, xc + w_px / 2.0, yc + h_px / 2.0

    def proj(y_above_ground: float, dx: float) -> tuple[float, float]:
        y_rel = h_c - y_above_ground
        y_c = math.cos(theta) * y_rel - math.sin(theta) * z_m
        z_c = math.sin(theta) * y_rel + math.cos(theta) * z_m
        u = intrinsics.cx_px + intrinsics.fx_px * (dx / z_c)
        v = intrinsics.cy_px + intrinsics.fy_px * (y_c / z_c)
        return u, v

    u1, v1 = proj(height_m, -width_m / 2.0)
    u2, v2 = proj(0.0, width_m / 2.0)
    return u1, v1, u2, v2


def generate_sensitivity_table(config_path: str | Path) -> dict[str, Any]:
    """Evaluate +/-10% focal-length error and +/-5 px box error across target ranges."""
    cfg = load_yaml(config_path)
    est = FusedDistanceEstimator(cfg)
    intr = est.intrinsics_for_image(est.ref_w, est.ref_h)
    sens_cfg = cfg["sensitivity"]
    out_dir = resolve_repo_path(sens_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for cname, geom in est.class_geometries.items():
        for z_true in sens_cfg["test_distances_m"]:
            z_true = float(z_true)
            bbox = _project_box(
                z_true,
                geom.height_m,
                geom.width_m,
                intr,
                est.extrinsics.camera_height_m,
                est.extrinsics.camera_pitch_rad,
                geom.ground_contact,
            )

            scenarios: list[tuple[str, tuple[float, float, float, float], CameraIntrinsics]] = [
                ("nominal", bbox, intr),
            ]
            for df in sens_cfg["focal_length_perturbations"]:
                df_f = float(df)
                pert_intr = CameraIntrinsics(
                    fx_px=intr.fx_px * (1.0 + df_f),
                    fy_px=intr.fy_px * (1.0 + df_f),
                    cx_px=intr.cx_px,
                    cy_px=intr.cy_px,
                    width_px=intr.width_px,
                    height_px=intr.height_px,
                )
                scenarios.append((f"focal_{df_f:+.0%}", bbox, pert_intr))

            for dpx in sens_cfg["bbox_pixel_perturbations"]:
                dpx_f = float(dpx)
                x1, y1, x2, y2 = bbox
                # Perturb box height & bottom edge by dpx_f
                pert_bbox = (x1, y1, x2, max(y1 + 2.0, y2 + dpx_f))
                scenarios.append((f"bbox_{dpx_f:+.0f}px", pert_bbox, intr))

            for scen_name, s_bbox, s_intr in scenarios:
                res = est.estimate_box(s_bbox, cname, intrinsics=s_intr)
                pin = res.pinhole_m if res.pinhole_m is not None else float("nan")
                gp = res.ground_plane_m if res.ground_plane_m is not None else float("nan")
                fused = res.distance_m
                rel_err_pct = ((fused - z_true) / z_true) * 100.0
                abs_err_m = fused - z_true
                rows.append(
                    {
                        "class": cname,
                        "true_z_m": z_true,
                        "perturbation": scen_name,
                        "pinhole_m": round(pin, 3) if math.isfinite(pin) else None,
                        "ground_plane_m": round(gp, 3) if math.isfinite(gp) else None,
                        "fused_m": round(fused, 3),
                        "abs_err_m": round(abs_err_m, 3),
                        "rel_err_pct": round(rel_err_pct, 2),
                        "method": res.method_used,
                    }
                )

    csv_path = out_dir / "sensitivity_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Geometric Distance Sensitivity Analysis",
        "",
        "Perturbations evaluated on synthetic projections at 1280x720 (`f_x = f_y = 763 px`, `h_c = 1.25 m`, `theta = 0.035 rad`).",
        "Note: **No ground-truth metric depth** is present in BDD100K, ROADWork, or COCO; accuracy is verified via synthetic camera projections and geometric sensitivity bounds.",
        "",
        "| Class | True Z (m) | Perturbation | Pinhole (m) | Ground-Plane (m) | Fused (m) | Error (m) | Rel Error (%) | Method |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        pin_s = f"{r['pinhole_m']:.2f}" if r["pinhole_m"] is not None else "N/A"
        gp_s = f"{r['ground_plane_m']:.2f}" if r["ground_plane_m"] is not None else "N/A"
        md_lines.append(
            f"| {r['class']} | {r['true_z_m']:.1f} | {r['perturbation']} | {pin_s} | {gp_s} | "
            f"{r['fused_m']:.2f} | {r['abs_err_m']:+.2f} | {r['rel_err_pct']:+.2f}% | `{r['method']}` |"
        )

    md_path = out_dir / "sensitivity_table.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {"rows": len(rows), "csv_path": str(csv_path), "md_path": str(md_path)}
