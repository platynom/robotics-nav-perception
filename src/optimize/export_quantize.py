"""Export and quantize YOLO11n to ONNX FP32, ONNX Runtime static INT8, OpenVINO FP32/INT8, and probe TensorRT."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO


def letterbox_preprocess(image_path: Path, imgsz: int = 640) -> np.ndarray:
    """Letterbox-resize and normalize a BGR image to (1, 3, imgsz, imgsz) float32 [0, 1]."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"Failed to read calibration image: {image_path}")
    h, w = img.shape[:2]
    scale = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    dw = (imgsz - nw) // 2
    dh = (imgsz - nh) // 2
    canvas[dh : dh + nh, dw : dw + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.expand_dims(chw, axis=0)


class YoloCalibrationDataReader(CalibrationDataReader):
    """ONNX Runtime static calibration reader over validation images."""

    def __init__(self, input_name: str, image_paths: list[Path], imgsz: int = 640) -> None:
        self.input_name = input_name
        self.image_paths = image_paths
        self.imgsz = imgsz
        self._iter = iter(self.image_paths)

    def get_next(self) -> dict[str, np.ndarray] | None:
        for img_path in self._iter:
            try:
                arr = letterbox_preprocess(img_path, self.imgsz)
                return {self.input_name: arr}
            except Exception:
                continue
        return None

    def rewind(self) -> None:
        self._iter = iter(self.image_paths)


def export_onnx_fp32(
    weights_path: Path, out_onnx: Path, imgsz: int = 640, opset: int = 17
) -> Path:
    """Export PyTorch YOLO weights to ONNX FP32 and verify the graph."""
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    exported = Path(
        model.export(format="onnx", imgsz=imgsz, opset=opset, dynamic=False, simplify=False)
    )
    if exported.resolve() != out_onnx.resolve():
        shutil.move(str(exported), str(out_onnx))
    model_proto = onnx.load(str(out_onnx))
    onnx.checker.check_model(model_proto)
    return out_onnx


def quantize_onnx_static_int8(
    fp32_onnx: Path,
    int8_onnx: Path,
    calib_images: list[Path],
    imgsz: int = 640,
    exclude_patterns: list[str] | None = None,
) -> dict[str, Any]:
    """Run static QDQ INT8 quantization calibrated on real validation images."""
    int8_onnx.parent.mkdir(parents=True, exist_ok=True)
    preproc_onnx = int8_onnx.with_name(fp32_onnx.stem + "_preproc.onnx")
    quant_pre_process(str(fp32_onnx), str(preproc_onnx), skip_symbolic_shape=False)

    model_proto = onnx.load(str(preproc_onnx))
    patterns = exclude_patterns or ["/model.23/", "dfl"]
    nodes_to_exclude = [
        node.name
        for node in model_proto.graph.node
        if node.name and any(pat.lower() in node.name.lower() for pat in patterns)
    ]

    sess = ort.InferenceSession(str(preproc_onnx), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    reader = YoloCalibrationDataReader(input_name, calib_images, imgsz=imgsz)

    quantize_static(
        model_input=str(preproc_onnx),
        model_output=str(int8_onnx),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv", "MatMul"],
        nodes_to_exclude=nodes_to_exclude,
    )
    if preproc_onnx.exists():
        preproc_onnx.unlink()

    # Smoke-test session load
    ort_int8 = ort.InferenceSession(str(int8_onnx), providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    _ = ort_int8.run(None, {ort_int8.get_inputs()[0].name: dummy})

    return {
        "onnx_int8_path": str(int8_onnx),
        "calibration_images": len(calib_images),
        "excluded_detect_nodes": len(nodes_to_exclude),
    }


def export_openvino_fp32_and_int8(
    weights_path: Path,
    models_dir: Path,
    calib_images: list[Path],
    imgsz: int = 640,
) -> dict[str, Any]:
    """Export OpenVINO FP32 IR and quantize to INT8 via NNCF on validation images."""
    import nncf
    import openvino as ov

    models_dir.mkdir(parents=True, exist_ok=True)
    fp32_dir = models_dir / f"{weights_path.stem}_openvino_fp32"
    int8_dir = models_dir / f"{weights_path.stem}_openvino_int8"

    model = YOLO(str(weights_path))
    exported_dir = Path(model.export(format="openvino", imgsz=imgsz, int8=False, half=False))
    if fp32_dir.exists():
        shutil.rmtree(fp32_dir)
    shutil.move(str(exported_dir), str(fp32_dir))

    xml_files = list(fp32_dir.glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"OpenVINO FP32 XML not found in {fp32_dir}")
    fp32_xml = xml_files[0]

    core = ov.Core()
    ov_model = core.read_model(str(fp32_xml))
    input_name = ov_model.inputs[0].get_any_name()

    calib_tensors = [letterbox_preprocess(p, imgsz) for p in calib_images]
    calibration_dataset = nncf.Dataset(calib_tensors, lambda x: {input_name: x})

    quantized_model = nncf.quantize(
        model=ov_model,
        calibration_dataset=calibration_dataset,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calib_tensors),
        fast_bias_correction=True,
    )

    if int8_dir.exists():
        shutil.rmtree(int8_dir)
    int8_dir.mkdir(parents=True, exist_ok=True)
    int8_xml = int8_dir / fp32_xml.name
    ov.save_model(quantized_model, str(int8_xml))
    # Copy Ultralytics metadata.yaml if present
    meta_yaml = fp32_dir / "metadata.yaml"
    if meta_yaml.exists():
        shutil.copy2(meta_yaml, int8_dir / "metadata.yaml")

    # Smoke-test compilation on CPU
    compiled = core.compile_model(str(int8_xml), "CPU")
    _ = compiled({input_name: np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)})

    return {
        "openvino_fp32_dir": str(fp32_dir),
        "openvino_fp32_xml": str(fp32_xml),
        "openvino_int8_dir": str(int8_dir),
        "openvino_int8_xml": str(int8_xml),
        "calibration_images": len(calib_tensors),
    }


def probe_tensorrt(weights_path: Path, imgsz: int = 640) -> dict[str, Any]:
    """Probe TensorRT availability cleanly without failing the benchmark pipeline."""
    try:
        import tensorrt as trt  # type: ignore[import-not-found]
    except Exception as exc:
        return {
            "available": False,
            "reason": (
                f"TensorRT Python runtime not installed ({type(exc).__name__}: {exc}). "
                "Host GPU GTX 1650 Ti uses Windows Driver 517.00 (max CUDA 11.7); "
                "PyPI TensorRT 10.x requires CUDA 12.x / Driver >=525."
            ),
        }

    try:
        model = YOLO(str(weights_path))
        engine = model.export(format="engine", imgsz=imgsz, half=True, device=0)
        return {"available": True, "engine_path": str(engine), "trt_version": trt.__version__}
    except Exception as exc:
        return {
            "available": False,
            "trt_version": getattr(trt, "__version__", "unknown"),
            "reason": f"TensorRT export failed: {type(exc).__name__}: {exc}",
        }
