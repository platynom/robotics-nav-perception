"""Geometry-based monocular distance estimation (pinhole + ground-plane fusion)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import load_yaml


@dataclass(frozen=True)
class CameraIntrinsics:
    """Camera intrinsic parameters for a specific image resolution."""

    fx_px: float
    fy_px: float
    cx_px: float
    cy_px: float
    width_px: int
    height_px: int


@dataclass(frozen=True)
class CameraExtrinsics:
    """Camera mounting geometry relative to the road plane."""

    camera_height_m: float
    camera_pitch_rad: float
    min_ground_angle_rad: float = 0.01


@dataclass(frozen=True)
class ClassGeometry:
    """Physical dimensions and placement metadata for a target class."""

    name: str
    height_m: float
    width_m: float
    ground_contact: bool
    citation: str


@dataclass(frozen=True)
class DistanceResult:
    """Unified distance estimation output for one bounding box."""

    distance_m: float
    pinhole_m: float | None
    ground_plane_m: float | None
    lateral_x_m: float
    method_used: str
    is_truncated: bool


class BaseDistanceEstimator(ABC):
    """Unified interface for monocular geometric distance estimators."""

    @abstractmethod
    def estimate(
        self,
        bbox_xyxy: tuple[float, float, float, float],
        class_name: str,
        intrinsics: CameraIntrinsics,
    ) -> float | None:
        """Estimate longitudinal distance Z (meters) from camera to object."""


class PinholeEstimator(BaseDistanceEstimator):
    """Pinhole vertical-size estimator: Z = (f_y * H_real) / h_px."""

    def __init__(self, class_geometries: dict[str, ClassGeometry]) -> None:
        self.class_geometries = class_geometries

    def estimate(
        self,
        bbox_xyxy: tuple[float, float, float, float],
        class_name: str,
        intrinsics: CameraIntrinsics,
    ) -> float | None:
        geom = self.class_geometries.get(class_name)
        if geom is None:
            raise KeyError(f"Unknown class geometry for {class_name!r}")
        _, y1, _, y2 = bbox_xyxy
        h_px = float(y2 - y1)
        if h_px <= 1e-6:
            return None
        return (intrinsics.fy_px * geom.height_m) / h_px

    def estimate_from_width(
        self,
        bbox_xyxy: tuple[float, float, float, float],
        class_name: str,
        intrinsics: CameraIntrinsics,
    ) -> float | None:
        """Fallback horizontal pinhole estimator Z = (f_x * W_real) / w_px."""
        geom = self.class_geometries.get(class_name)
        if geom is None:
            raise KeyError(f"Unknown class geometry for {class_name!r}")
        x1, _, x2, _ = bbox_xyxy
        w_px = float(x2 - x1)
        if w_px <= 1e-6:
            return None
        return (intrinsics.fx_px * geom.width_m) / w_px


class GroundPlaneEstimator(BaseDistanceEstimator):
    """Flat-ground ray intersection: Z = h_c / tan(theta + atan((v_bottom - c_y) / f_y))."""

    def __init__(self, extrinsics: CameraExtrinsics) -> None:
        self.extrinsics = extrinsics

    def estimate(
        self,
        bbox_xyxy: tuple[float, float, float, float],
        class_name: str,
        intrinsics: CameraIntrinsics,
    ) -> float | None:
        del class_name
        _, _, _, y2 = bbox_xyxy
        ray_angle = math.atan2(float(y2) - intrinsics.cy_px, intrinsics.fy_px)
        total_angle = self.extrinsics.camera_pitch_rad + ray_angle
        if total_angle <= self.extrinsics.min_ground_angle_rad:
            return None
        tan_val = math.tan(total_angle)
        if tan_val <= 1e-6:
            return None
        return self.extrinsics.camera_height_m / tan_val


class FusedDistanceEstimator:
    """Combines PinholeEstimator and GroundPlaneEstimator with edge-truncation handling."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        intr = config["intrinsics"]
        self.ref_w = int(intr["reference_width_px"])
        self.ref_h = int(intr["reference_height_px"])
        self.ref_fx = float(intr["fx_px"])
        self.ref_fy = float(intr["fy_px"])
        self.ref_cx = float(intr["cx_px"])
        self.ref_cy = float(intr["cy_px"])

        ext = config["extrinsics"]
        self.extrinsics = CameraExtrinsics(
            camera_height_m=float(ext["camera_height_m"]),
            camera_pitch_rad=float(ext["camera_pitch_rad"]),
            min_ground_angle_rad=float(ext.get("min_ground_angle_rad", 0.01)),
        )

        self.class_geometries: dict[str, ClassGeometry] = {}
        for cname, info in config["object_heights_m"].items():
            self.class_geometries[cname] = ClassGeometry(
                name=cname,
                height_m=float(info["height_m"]),
                width_m=float(info["width_m"]),
                ground_contact=bool(info["ground_contact"]),
                citation=str(info["citation"]),
            )

        fusion_cfg = config["fusion"]
        self.edge_margin_px = float(fusion_cfg["edge_margin_px"])
        self.pinhole_sigma_px = float(fusion_cfg["pinhole_height_sigma_px"])
        self.ground_sigma_px = float(fusion_cfg["ground_bottom_sigma_px"])
        self.min_dist_m = float(fusion_cfg["min_valid_distance_m"])
        self.max_dist_m = float(fusion_cfg["max_valid_distance_m"])

        self.pinhole = PinholeEstimator(self.class_geometries)
        self.ground_plane = GroundPlaneEstimator(self.extrinsics)

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> FusedDistanceEstimator:
        return cls(load_yaml(config_path))

    def intrinsics_for_image(self, width_px: int, height_px: int) -> CameraIntrinsics:
        """Scale reference intrinsics proportionally to an image's resolution."""
        sx = float(width_px) / float(self.ref_w)
        sy = float(height_px) / float(self.ref_h)
        return CameraIntrinsics(
            fx_px=self.ref_fx * sx,
            fy_px=self.ref_fy * sy,
            cx_px=self.ref_cx * sx,
            cy_px=self.ref_cy * sy,
            width_px=int(width_px),
            height_px=int(height_px),
        )

    def _is_truncated(
        self, bbox_xyxy: tuple[float, float, float, float], width_px: int, height_px: int
    ) -> tuple[bool, bool]:
        x1, y1, x2, y2 = bbox_xyxy
        m = self.edge_margin_px
        any_edge = (
            x1 <= m
            or y1 <= m
            or x2 >= (float(width_px) - m)
            or y2 >= (float(height_px) - m)
        )
        bottom_clipped = y2 >= (float(height_px) - m)
        return any_edge, bottom_clipped

    def _clamp(self, z: float) -> float:
        return max(self.min_dist_m, min(self.max_dist_m, z))

    def estimate_box(
        self,
        bbox_xyxy: tuple[float, float, float, float],
        class_name: str,
        image_size: tuple[int, int] | None = None,
        intrinsics: CameraIntrinsics | None = None,
    ) -> DistanceResult:
        """Estimate distance for a detected bounding box using fused monocular geometry."""
        if intrinsics is None:
            if image_size is None:
                raise ValueError("Either image_size=(W, H) or intrinsics must be provided.")
            intrinsics = self.intrinsics_for_image(image_size[0], image_size[1])

        geom = self.class_geometries.get(class_name)
        if geom is None:
            raise KeyError(f"Unknown class_name {class_name!r}")

        x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
        h_px = max(1.0, y2 - y1)
        is_trunc, bottom_clipped = self._is_truncated(
            (x1, y1, x2, y2), intrinsics.width_px, intrinsics.height_px
        )

        z_pin = self.pinhole.estimate((x1, y1, x2, y2), class_name, intrinsics)
        z_gp = self.ground_plane.estimate((x1, y1, x2, y2), class_name, intrinsics)

        if not geom.ground_contact:
            # Elevated pole-mounted sign (e.g., stop_sign): v_bottom is not on the ground plane.
            if is_trunc and (y1 <= self.edge_margin_px or bottom_clipped):
                z_w = self.pinhole.estimate_from_width((x1, y1, x2, y2), class_name, intrinsics)
                chosen = z_w if z_w is not None else (z_pin or self.max_dist_m)
                method = "pinhole_width_truncated"
            else:
                chosen = z_pin if z_pin is not None else self.max_dist_m
                method = "pinhole_elevated"
        elif is_trunc and not bottom_clipped and z_gp is not None:
            # Top/side truncated ground-contact object: use ground-plane model alone.
            chosen = z_gp
            method = "ground_plane_truncated"
        elif z_pin is not None and z_gp is not None:
            # Inverse-variance weighted fusion based on analytical pixel-error propagation.
            sigma_pin = max(1e-3, z_pin * (self.pinhole_sigma_px / h_px))
            h_c = self.extrinsics.camera_height_m
            sigma_gp = max(
                1e-3,
                ((z_gp * z_gp + h_c * h_c) / (h_c * intrinsics.fy_px)) * self.ground_sigma_px,
            )
            w_pin = 1.0 / (sigma_pin * sigma_pin)
            w_gp = 1.0 / (sigma_gp * sigma_gp)
            chosen = (w_pin * z_pin + w_gp * z_gp) / (w_pin + w_gp)
            method = "fused_inverse_variance"
        elif z_gp is not None:
            chosen = z_gp
            method = "ground_plane_only"
        elif z_pin is not None:
            chosen = z_pin
            method = "pinhole_horizon_fallback"
        else:
            chosen = self.max_dist_m
            method = "fallback_max"

        z_final = self._clamp(float(chosen))
        u_center = 0.5 * (x1 + x2)
        lateral_x = z_final * (u_center - intrinsics.cx_px) / intrinsics.fx_px

        return DistanceResult(
            distance_m=z_final,
            pinhole_m=z_pin,
            ground_plane_m=z_gp,
            lateral_x_m=lateral_x,
            method_used=method,
            is_truncated=is_trunc,
        )
