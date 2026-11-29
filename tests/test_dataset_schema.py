"""Unit tests for YOLO label format validation."""

from __future__ import annotations

import pytest

from src.data.verify_labels import validate_yolo_label_line


def test_valid_yolo_label_line() -> None:
    cls_id, xc, yc, w, h = validate_yolo_label_line("0 0.5 0.5 0.1 0.2", num_classes=3)
    assert cls_id == 0
    assert xc == pytest.approx(0.5)
    assert yc == pytest.approx(0.5)
    assert w == pytest.approx(0.1)
    assert h == pytest.approx(0.2)


@pytest.mark.parametrize(
    "bad_line",
    [
        "",
        "0 0.5 0.5 0.1",
        "3 0.5 0.5 0.1 0.2",
        "-1 0.5 0.5 0.1 0.2",
        "0 1.2 0.5 0.1 0.2",
        "0 0.5 0.5 0.0 0.2",
        "0 0.5 nan 0.1 0.2",
        "1.5 0.5 0.5 0.1 0.2",
    ],
)
def test_invalid_yolo_label_lines_raise(bad_line: str) -> None:
    with pytest.raises(ValueError):
        validate_yolo_label_line(bad_line, num_classes=3)
