"""Unit tests verifying BEV homography consistency with Phase 3 ground-plane distance."""

from __future__ import annotations

import pytest

from src.config import load_yaml
from src.distance.estimator import FusedDistanceEstimator
from src.viz.bev import compute_ground_homographies, project_image_point_to_ground


@pytest.mark.parametrize("v_bot", [420.0, 480.0, 560.0, 650.0])
def test_bev_homography_matches_ground_plane_estimator(v_bot: float) -> None:
    dist_cfg = load_yaml("configs/distance.yaml")
    extra_cfg = load_yaml("configs/extra_credit.yaml")
    est = FusedDistanceEstimator(dist_cfg)
    intr = est.intrinsics_for_image(1280, 720)

    bev_cfg = extra_cfg["bev"]
    _hb, h_ground_from_img, _hig, _sz = compute_ground_homographies(
        intrinsics=intr,
        camera_height_m=est.extrinsics.camera_height_m,
        camera_pitch_rad=est.extrinsics.camera_pitch_rad,
        x_min_m=float(bev_cfg["x_min_m"]),
        x_max_m=float(bev_cfg["x_max_m"]),
        z_min_m=float(bev_cfg["z_min_m"]),
        z_max_m=float(bev_cfg["z_max_m"]),
        pixels_per_meter=int(bev_cfg["pixels_per_meter"]),
    )

    u_bot = 680.0
    z_gp = est.ground_plane.estimate((u_bot - 20.0, v_bot - 50.0, u_bot + 20.0, v_bot), "cone", intr)
    proj = project_image_point_to_ground(u_bot, v_bot, h_ground_from_img)
    assert z_gp is not None and proj is not None
    _x_bev, z_bev = proj
    assert abs(z_bev - z_gp) / z_gp < 1e-4
