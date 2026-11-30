from pathlib import Path

import pytest

from scripts.validate_distance import (
    Measurement,
    calibrated_estimator,
    measure_box,
    photo_target,
    summarize,
)


def test_distance_validation_with_synthetic_boxes(tmp_path: Path) -> None:
    camera = tmp_path / "camera.yaml"
    camera.write_text(
        "fx: 800\nfy: 800\ncx: 320\ncy: 240\nheight: 1.0\npitch: 0.0\n",
        encoding="utf-8",
    )
    estimator = calibrated_estimator(camera, Path("configs/distance.yaml").resolve())
    class_name, true_m = photo_target(Path("cone_4.jpg"), {"cone", "stop_sign"})
    # A 0.71 m cone at 4 m has height 142 px; its foot is 200 px below the principal point.
    cone = measure_box(
        estimator, "cone_4.jpg", true_m, class_name, (290, 298, 350, 440), (640, 480)
    )
    assert cone.predicted_m == pytest.approx((4.0, 4.0, 4.0))

    class_name, true_m = photo_target(Path("stop_sign_4.0.jpg"), {"cone", "stop_sign"})
    sign = measure_box(
        estimator, "stop_sign_4.0.jpg", true_m, class_name, (230, 88, 400, 240.4), (640, 480)
    )
    assert sign.predicted_m[0] == pytest.approx(4.0)
    assert sign.predicted_m[1] is None
    assert sign.predicted_m[2] == pytest.approx(4.0)
    missing = Measurement("cone_2.jpg", 2.0, (None, None, None), "No matching detection")
    summary = summarize(
        [cone, sign, missing, Measurement("cone_6.jpg", 6.0, (7.5, None, 9.0), "synthetic")]
    )
    assert summary[0] == pytest.approx((3, 0.5, 0.0))
    assert summary[1] == pytest.approx((1, 0.0, 0.0))
    assert summary[2] == pytest.approx((3, 1.0, 0.0))
