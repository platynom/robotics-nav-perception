"""Unit tests for geometric distance estimation (synthetic projections & edge cases)."""

from __future__ import annotations

import math

import pytest

from src.config import load_yaml
from src.distance.estimator import CameraIntrinsics, FusedDistanceEstimator
from src.viz.annotate import format_distance_label


def _project_ground_object(
    z_m: float,
    x_m: float,
    height_m: float,
    width_m: float,
    intrinsics: CameraIntrinsics,
    h_c: float,
    theta: float,
) -> tuple[float, float, float, float]:
    """Exact pinhole + tilted ground-plane 3D-to-2D projection of a standing object."""

    def proj(y_above_ground: float, dx: float) -> tuple[float, float]:
        y_rel = h_c - y_above_ground
        y_c = math.cos(theta) * y_rel - math.sin(theta) * z_m
        z_c = math.sin(theta) * y_rel + math.cos(theta) * z_m
        u = intrinsics.cx_px + intrinsics.fx_px * (dx / z_c)
        v = intrinsics.cy_px + intrinsics.fy_px * (y_c / z_c)
        return u, v

    u_left, v_top = proj(height_m, x_m - width_m / 2.0)
    u_right, v_bot = proj(0.0, x_m + width_m / 2.0)
    return u_left, v_top, u_right, v_bot


@pytest.mark.parametrize("class_name", ["cone", "barrier", "stop_sign"])
@pytest.mark.parametrize("true_z", [2.0, 5.0, 10.0, 20.0])
def test_pinhole_exact_synthetic_projection(class_name: str, true_z: float) -> None:
    """Given exact zero-pitch camera projection, PinholeEstimator recovers Z within < 0.5%."""
    cfg = load_yaml("configs/distance.yaml")
    est = FusedDistanceEstimator(cfg)
    intr = est.intrinsics_for_image(1280, 720)
    geom = est.class_geometries[class_name]
    bbox = _project_ground_object(
        z_m=true_z,
        x_m=0.5,
        height_m=geom.height_m,
        width_m=geom.width_m,
        intrinsics=intr,
        h_c=est.extrinsics.camera_height_m,
        theta=0.0,
    )
    z_pin = est.pinhole.estimate(bbox, class_name, intr)
    assert z_pin is not None
    assert abs(z_pin - true_z) / true_z < 0.005


@pytest.mark.parametrize("class_name", ["cone", "barrier"])
@pytest.mark.parametrize("true_z", [3.0, 5.0, 10.0, 20.0])
def test_ground_plane_and_fused_accuracy_under_2_percent(class_name: str, true_z: float) -> None:
    """Given tilted camera projection, ground-plane & fused estimates stay within < 2%."""
    cfg = load_yaml("configs/distance.yaml")
    est = FusedDistanceEstimator(cfg)
    intr = est.intrinsics_for_image(1280, 720)
    geom = est.class_geometries[class_name]
    bbox = _project_ground_object(
        z_m=true_z,
        x_m=0.8,
        height_m=geom.height_m,
        width_m=geom.width_m,
        intrinsics=intr,
        h_c=est.extrinsics.camera_height_m,
        theta=est.extrinsics.camera_pitch_rad,
    )

    z_gp = est.ground_plane.estimate(bbox, class_name, intr)
    fused = est.estimate_box(bbox, class_name, intrinsics=intr)

    assert z_gp is not None
    assert abs(z_gp - true_z) / true_z < 0.005
    assert abs(fused.distance_m - true_z) / true_z < 0.02


def test_stop_sign_synthetic_pinhole_accuracy() -> None:
    cfg = load_yaml("configs/distance.yaml")
    est = FusedDistanceEstimator(cfg)
    intr = est.intrinsics_for_image(1280, 720)
    geom = est.class_geometries["stop_sign"]
    true_z = 8.0
    h_px = (intr.fy_px * geom.height_m) / true_z
    w_px = (intr.fx_px * geom.width_m) / true_z
    bbox = (500.0, 220.0, 500.0 + w_px, 220.0 + h_px)

    res = est.estimate_box(bbox, "stop_sign", intrinsics=intr)
    assert res.method_used == "pinhole_elevated"
    assert abs(res.distance_m - true_z) / true_z < 0.005


def test_truncated_ground_object_uses_ground_plane_alone() -> None:
    cfg = load_yaml("configs/distance.yaml")
    est = FusedDistanceEstimator(cfg)
    intr = est.intrinsics_for_image(1280, 720)
    geom = est.class_geometries["cone"]
    true_z = 4.0
    _u1, _v1, _u2, v_bot = _project_ground_object(
        z_m=true_z,
        x_m=-2.0,
        height_m=geom.height_m,
        width_m=geom.width_m,
        intrinsics=intr,
        h_c=est.extrinsics.camera_height_m,
        theta=est.extrinsics.camera_pitch_rad,
    )
    truncated_bbox = (1.0, v_bot - 40.0, 65.0, v_bot)
    res = est.estimate_box(truncated_bbox, "cone", intrinsics=intr)
    assert res.is_truncated is True
    assert res.method_used == "ground_plane_truncated"
    assert abs(res.distance_m - true_z) / true_z < 0.02


def test_horizon_singularity_fallback() -> None:
    cfg = load_yaml("configs/distance.yaml")
    est = FusedDistanceEstimator(cfg)
    intr = est.intrinsics_for_image(1280, 720)
    above_horizon_bbox = (600.0, 100.0, 650.0, 220.0)
    res = est.estimate_box(above_horizon_bbox, "cone", intrinsics=intr)
    assert res.ground_plane_m is None
    assert res.method_used == "pinhole_horizon_fallback"
    assert res.distance_m > 0.0


def test_label_formatting() -> None:
    assert format_distance_label("cone", 1.54) == "Cone, 1.5m"
    assert format_distance_label("stop_sign", 3.21) == "Stop Sign, 3.2m"
    assert format_distance_label("barrier", 4.25) == "Barrier, 4.2m"
