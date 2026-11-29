"""Bounding-box annotation utilities with exact `Class, X.Xm` formatting."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "cone": (0, 140, 255),
    "barrier": (0, 200, 255),
    "stop_sign": (40, 40, 240),
}

DISPLAY_NAMES: dict[str, str] = {
    "cone": "Cone",
    "barrier": "Barrier",
    "stop_sign": "Stop Sign",
}


@dataclass(frozen=True)
class DetectionWithDistance:
    """Single detection with geometry-estimated distance."""

    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    distance_m: float
    lateral_x_m: float
    method_used: str


def format_distance_label(class_name: str, distance_m: float) -> str:
    """Format label strictly as e.g. 'Cone, 1.5m' or 'Stop Sign, 3.2m'."""
    display = DISPLAY_NAMES.get(class_name, class_name.replace("_", " ").title())
    return f"{display}, {distance_m:.1f}m"


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[DetectionWithDistance],
    show_header: str | None = None,
) -> np.ndarray:
    """Render bounding boxes and distance labels onto a BGR image copy."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, min(0.85, w / 1600.0))
    thickness = 2

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox_xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        color = CLASS_COLORS_BGR.get(det.class_name, (0, 255, 0))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        text = format_distance_label(det.class_name, det.distance_m)
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        pad = 4
        pill_top = max(0, y1 - th - 2 * pad)
        pill_bot = pill_top + th + 2 * pad
        pill_right = min(w - 1, x1 + tw + 2 * pad)
        cv2.rectangle(canvas, (x1, pill_top), (pill_right, pill_bot), color, -1)
        txt_color = (0, 0, 0) if det.class_name == "barrier" else (255, 255, 255)
        cv2.putText(
            canvas,
            text,
            (x1 + pad, pill_bot - pad - baseline // 2),
            font,
            scale,
            txt_color,
            thickness,
            cv2.LINE_AA,
        )

    if show_header:
        cv2.rectangle(canvas, (8, 8), (8 + 12 * len(show_header), 38), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            show_header,
            (14, 30),
            font,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas
