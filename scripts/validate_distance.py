"""Compare calibrated monocular distance estimates with measured photo distances."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from src.config import load_yaml  # noqa: E402
from src.distance.estimator import FusedDistanceEstimator  # noqa: E402
from src.models.infer import resolve_weights_path  # noqa: E402

METHODS = ("Pinhole", "Ground plane", "Fused")


@dataclass(frozen=True)
class Measurement:
    photo: str
    true_m: float
    predicted_m: tuple[float | None, float | None, float | None]
    status: str


def photo_target(photo: Path, classes: set[str]) -> tuple[str, float]:
    """Read the target and positive, finite distance from the JPEG filename."""
    try:
        class_name, distance = photo.stem.rsplit("_", 1)
        true_m = float(distance)
    except ValueError as exc:
        raise ValueError(f"Expected <class>_<true_m>.jpg, got {photo.name!r}") from exc
    if class_name not in classes or not math.isfinite(true_m) or true_m <= 0:
        raise ValueError(f"Invalid target class or distance in {photo.name!r}")
    return class_name, true_m


def calibrated_estimator(camera_path: Path, distance_path: Path) -> FusedDistanceEstimator:
    camera = load_yaml(camera_path)
    dimensions = ("width_px", "height_px")
    if any(key in camera for key in dimensions) and not all(key in camera for key in dimensions):
        raise ValueError("Provide both calibration dimensions or omit both.")
    try:
        fx, fy, cx, cy, height, pitch = (
            float(camera[key]) for key in ("fx", "fy", "cx", "cy", "height", "pitch")
        )
        width, image_height = (int(camera.get(key, 1)) for key in dimensions)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Fill in the numeric fields in the camera YAML.") from exc
    if (
        not all(math.isfinite(value) for value in (fx, fy, cx, cy, height, pitch))
        or min(fx, fy, height, width, image_height) <= 0
        or abs(pitch) >= math.pi / 2
    ):
        raise ValueError("Use positive focal lengths, height and dimensions, and pitch in radians.")

    config = load_yaml(distance_path)
    config["intrinsics"].update(
        reference_width_px=width,
        reference_height_px=image_height,
        fx_px=fx,
        fy_px=fy,
        cx_px=cx,
        cy_px=cy,
    )
    config["extrinsics"].update(camera_height_m=height, camera_pitch_rad=pitch)
    return FusedDistanceEstimator(config)


def measure_box(
    estimator: FusedDistanceEstimator,
    photo: str,
    true_m: float,
    class_name: str,
    bbox: tuple[float, float, float, float],
    image_size: tuple[int, int],
) -> Measurement:
    # With no reference dimensions, the camera parameters are in the photo's pixel coordinates.
    calibrated_size = image_size if (estimator.ref_w, estimator.ref_h) != (1, 1) else (1, 1)
    width, height = image_size
    intrinsics = estimator.intrinsics_for_image(*calibrated_size)
    if calibrated_size != image_size:
        intrinsics = replace(intrinsics, width_px=width, height_px=height)
    result = estimator.estimate_box(bbox, class_name, intrinsics=intrinsics)
    geometry = estimator.class_geometries[class_name]
    ground_m = result.ground_plane_m if geometry.ground_contact else None
    if bbox[3] >= height - estimator.edge_margin_px:
        ground_m = None
    return Measurement(
        photo,
        true_m,
        (result.pinhole_m, ground_m, result.distance_m),
        result.method_used,
    )


def validate_photos(args: argparse.Namespace) -> list[Measurement]:
    from ultralytics import YOLO

    estimator = calibrated_estimator(args.camera.resolve(), args.distance_config.resolve())
    photos = sorted(
        path
        for path in args.photos.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )
    if not photos:
        raise ValueError(f"No JPEG photos in {args.photos}")
    targets = [photo_target(path, set(estimator.class_geometries)) for path in photos]
    train_cfg = load_yaml(args.train_config.resolve())
    model = YOLO(str(resolve_weights_path(train_cfg, args.weights)))
    inference = train_cfg["inference"]

    measurements = []
    for photo, (class_name, true_m) in zip(photos, targets, strict=True):
        image = cv2.imread(str(photo))
        if image is None:
            measurements.append(Measurement(photo.name, true_m, (None, None, None), "Unreadable"))
            continue
        height, width = image.shape[:2]
        result = model.predict(
            source=image,
            device="cpu",
            imgsz=int(train_cfg["imgsz"]),
            conf=float(inference["conf_threshold"]),
            iou=float(inference["iou_threshold"]),
            max_det=int(inference["max_det"]),
            verbose=False,
        )[0]
        candidates = []
        if result.boxes is not None:
            candidates = [
                (score, tuple(box))
                for box, score, cid in zip(
                    result.boxes.xyxy.cpu().tolist(),
                    result.boxes.conf.cpu().tolist(),
                    result.boxes.cls.cpu().tolist(),
                    strict=True,
                )
                if result.names[int(cid)] == class_name
            ]
        if not candidates:
            measurements.append(
                Measurement(photo.name, true_m, (None, None, None), "No matching detection")
            )
            continue
        _, bbox = max(candidates, key=lambda candidate: candidate[0])
        measurements.append(
            measure_box(estimator, photo.name, true_m, class_name, bbox, (width, height))
        )
    return measurements


def summarize(measurements: list[Measurement]) -> list[tuple[int, float | None, float | None]]:
    stats = []
    for index in range(len(METHODS)):
        errors = [
            (abs(predicted - row.true_m), row.true_m)
            for row in measurements
            if (predicted := row.predicted_m[index]) is not None
        ]
        if not errors:
            stats.append((0, None, None))
        else:
            stats.append(
                (
                    len(errors),
                    mean(error for error, _ in errors),
                    median(100 * error / true_m for error, true_m in errors),
                )
            )
    return stats


def display(value: float | None, suffix: str = "") -> str:
    return "UNAVAILABLE" if value is None else f"{value:.2f}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path, help="Directory of <class>_<true_m>.jpg photos")
    parser.add_argument("camera", type=Path, help="Calibrated camera YAML")
    parser.add_argument(
        "--weights", help="Path to the trained weights (defaults to the project model)"
    )
    parser.add_argument("--distance-config", type=Path, default=Path("configs/distance.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train.yaml"))
    args = parser.parse_args()

    try:
        rows = validate_photos(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print("| Photo | True (m) | Pinhole (m) | Ground plane (m) | Fused (m) | Method/status |")
    print("| --- | ---: | ---: | ---: | ---: | --- |")
    for row in rows:
        predictions = " | ".join(display(value) for value in row.predicted_m)
        print(f"| {row.photo} | {row.true_m:.2f} | {predictions} | {row.status} |")

    print("\n| Estimator | Photos scored | MAE (m) | Median absolute error (%) |")
    print("| --- | ---: | ---: | ---: |")
    for method, (count, mae, median_pct) in zip(METHODS, summarize(rows), strict=True):
        print(f"| {method} | {count}/{len(rows)} | {display(mae)} | {display(median_pct, '%')} |")

    if not any(row.predicted_m[2] is not None for row in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
