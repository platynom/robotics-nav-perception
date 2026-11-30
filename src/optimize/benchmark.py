"""Unified Phase 4 benchmarking: mAP50-95, size MB, 50-warmup/300-run CPU & GPU latency, plots, before/after visuals."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import openvino as ov
import torch
from ultralytics import YOLO

from src.config import load_yaml, resolve_repo_path
from src.distance.estimator import FusedDistanceEstimator
from src.optimize.export_quantize import (
    export_onnx_fp32,
    export_openvino_fp32_and_int8,
    probe_tensorrt,
    quantize_onnx_static_int8,
)
from src.optimize.prune import prune_and_finetune
from src.viz.annotate import DetectionWithDistance, draw_detections


def _dir_or_file_size_mb(path: Path) -> float:
    if path.is_dir():
        total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        return round(total / (1024.0 * 1024.0), 3)
    return round(path.stat().st_size / (1024.0 * 1024.0), 3)


def _latency_stats(times_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "mean_ms": round(mean_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "fps": round(fps, 2),
    }


def _time_pytorch(
    weights_path: Path, device_str: str, half: bool, imgsz: int, warmup: int, runs: int
) -> dict[str, float]:
    yolo = YOLO(str(weights_path))
    model = yolo.model.to(device_str).eval()
    x = torch.randn(1, 3, imgsz, imgsz, device=device_str)
    if half:
        model = model.half()
        x = x.half()
    else:
        model = model.float()

    is_cuda = device_str.startswith("cuda")
    times: list[float] = []
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if is_cuda:
            torch.cuda.synchronize()
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(x)
            if is_cuda:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    return _latency_stats(times)


def _time_onnx_cpu(onnx_path: Path, imgsz: int, warmup: int, runs: int) -> dict[str, float]:
    opts = ort.SessionOptions()
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(warmup):
        _ = sess.run(None, {in_name: x})
    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {in_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return _latency_stats(times)


def _time_openvino_cpu(xml_path: Path, imgsz: int, warmup: int, runs: int) -> dict[str, float]:
    core = ov.Core()
    compiled = core.compile_model(str(xml_path), "CPU")
    in_name = compiled.input(0).get_any_name()
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(warmup):
        _ = compiled({in_name: x})
    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = compiled({in_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    return _latency_stats(times)


def _eval_map(
    model_path: Path, data_yaml: Path, imgsz: int, val_conf: float, val_iou: float, device: str
) -> tuple[float, float]:
    yolo = YOLO(str(model_path), task="detect")
    res = yolo.val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        batch=1,
        conf=val_conf,
        iou=val_iou,
        device=device,
        plots=False,
        verbose=False,
    )
    return round(float(res.box.map), 4), round(float(res.box.map50), 4)


def _render_before_after(
    variants: list[tuple[str, Path, str]],
    sample_images: list[Path],
    out_dir: Path,
    train_cfg: dict[str, Any],
    distance_cfg_path: Path,
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()

    est = FusedDistanceEstimator.from_yaml(distance_cfg_path)
    conf_th = float(train_cfg["inference"]["conf_threshold"])
    iou_th = float(train_cfg["inference"]["iou_threshold"])
    imgsz = int(train_cfg["imgsz"])

    loaded = [(label, YOLO(str(path), task="detect"), dev) for label, path, dev in variants]
    saved_paths: list[str] = []

    for idx, img_path in enumerate(sample_images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        panels: list[np.ndarray] = []
        for label, model, dev in loaded:
            res = model.predict(
                source=str(img_path),
                imgsz=imgsz,
                conf=conf_th,
                iou=iou_th,
                device=dev,
                verbose=False,
            )[0]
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
                        image_size=(w, h),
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
            vis = draw_detections(img, dets, show_header=label)
            panels.append(cv2.resize(vis, (640, 384)))

        cols = 2
        rows = (len(panels) + 1) // 2
        grid = np.zeros((rows * 384, cols * 640, 3), dtype=np.uint8)
        for pi, panel in enumerate(panels):
            r, c = divmod(pi, cols)
            grid[r * 384 : (r + 1) * 384, c * 640 : (c + 1) * 640] = panel
        out_file = out_dir / f"compare_{idx:02d}_{img_path.stem}.jpg"
        cv2.imwrite(str(out_file), grid)
        saved_paths.append(str(out_file))

    return saved_paths


def _plot_benchmarks(rows: list[dict[str, Any]], out_dir: Path) -> None:
    runnable = [r for r in rows if r["status"] == "OK"]
    if not runnable:
        return

    # Plot 1: CPU & GPU FPS bar comparison
    names = [r["variant"] for r in runnable]
    cpu_fps = [r["cpu_fps"] or 0.0 for r in runnable]
    gpu_fps = [r["gpu_fps"] or 0.0 for r in runnable]

    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 5))
    b1 = ax.bar(x - width / 2, cpu_fps, width, label="CPU FPS (i7-10750H)", color="#2b7bba")
    b2 = ax.bar(x + width / 2, gpu_fps, width, label="GPU FPS (GTX 1650 Ti)", color="#e67e22")
    ax.set_ylabel("Throughput (FPS, batch=1, 640x640)")
    ax.set_title("Edge Optimization Throughput Comparison (50 Warm-up + 300 Timed Runs)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    for bar in list(b1) + list(b2):
        val = bar.get_height()
        if val > 0:
            ax.annotate(
                f"{val:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(out_dir / "latency_fps_comparison.png", dpi=160)
    plt.close(fig)

    # Plot 2: Pareto accuracy (mAP50-95) vs CPU FPS (bubble size = model MB)
    cpu_rows = [r for r in runnable if r["cpu_fps"] is not None and r["map50_95"] is not None]
    if cpu_rows:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for r in cpu_rows:
            sz = max(40.0, float(r["size_mb"]) * 18.0)
            color = "#c0392b" if r["flag"] else "#1f77b4"
            ax.scatter(r["cpu_fps"], r["map50_95"], s=sz, alpha=0.75, color=color, edgecolors="k")
            ax.annotate(
                f"{r['variant']}\n({r['size_mb']:.1f} MB)",
                (r["cpu_fps"], r["map50_95"]),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set_xlabel("CPU Throughput (FPS)")
        ax.set_ylabel("Validation mAP50-95")
        ax.set_title("Accuracy vs. CPU Speed Trade-off (Bubble Size = Model Size MB)")
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_dir / "pareto_map_vs_fps.png", dpi=160)
        plt.close(fig)


def run_benchmarks(
    opt_config_path: str | Path,
    train_config_path: str | Path,
    dataset_config_path: str | Path,
    distance_config_path: str | Path,
) -> dict[str, Any]:
    """Run all Phase 4 exports, quantization, pruning, benchmarks, plots, and before/after images."""
    opt_cfg = load_yaml(opt_config_path)
    train_cfg = load_yaml(train_config_path)
    ds_cfg = load_yaml(dataset_config_path)

    bench_cfg = opt_cfg["benchmark"]
    quant_cfg = opt_cfg["quantization"]
    imgsz = int(bench_cfg["imgsz"])
    warmup = int(bench_cfg["warmup_runs"])
    runs = int(bench_cfg["timed_runs"])
    val_conf = float(bench_cfg["val_conf"])
    val_iou = float(bench_cfg["val_iou"])
    max_drop = float(bench_cfg["max_allowed_map_drop"])

    out_dir = resolve_repo_path(bench_cfg["output_dir"])
    models_dir = resolve_repo_path(bench_cfg["models_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = resolve_repo_path(ds_cfg["paths"]["data_yaml"])
    proc_dir = resolve_repo_path(ds_cfg["paths"]["processed_dir"])
    val_images = sorted(
        p for p in (proc_dir / "images" / "val").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    calib_n = min(int(quant_cfg["calibration_images"]), len(val_images))
    calib_images = val_images[:calib_n]

    primary_pt = resolve_repo_path(train_cfg["paths"]["primary_weights_export"])
    secondary_pt = resolve_repo_path(train_cfg["paths"]["secondary_weights_export"])
    cuda_ok = torch.cuda.is_available()
    if not cuda_ok and train_cfg.get("cpu_threads"):
        torch.set_num_threads(int(train_cfg["cpu_threads"]))

    # 1. Export & Quantize & Prune
    onnx_fp32 = export_onnx_fp32(
        primary_pt, models_dir / "yolo11n_fp32.onnx", imgsz=imgsz, opset=int(quant_cfg["onnx_opset"])
    )
    onnx_int8_path = models_dir / "yolo11n_int8.onnx"
    onnx_int8_meta = quantize_onnx_static_int8(
        onnx_fp32,
        onnx_int8_path,
        calib_images,
        imgsz=imgsz,
        exclude_patterns=list(quant_cfg.get("onnx_exclude_tail_patterns", [])),
    )

    ov_meta = export_openvino_fp32_and_int8(primary_pt, models_dir, calib_images, imgsz=imgsz)
    trt_meta = probe_tensorrt(primary_pt, imgsz=imgsz)
    prune_meta = prune_and_finetune(primary_pt, data_yaml, train_cfg, opt_cfg, models_dir)

    rows: list[dict[str, Any]] = []

    def add_row(
        variant: str,
        model_path: Path | None,
        map50_95: float | None,
        map50: float | None,
        cpu_stats: dict[str, float] | None,
        gpu_stats: dict[str, float] | None,
        status: str = "OK",
        notes: str = "",
    ) -> None:
        rows.append(
            {
                "variant": variant,
                "status": status,
                "size_mb": _dir_or_file_size_mb(model_path) if model_path else None,
                "map50_95": map50_95,
                "map50": map50,
                "cpu_mean_ms": cpu_stats["mean_ms"] if cpu_stats else None,
                "cpu_p95_ms": cpu_stats["p95_ms"] if cpu_stats else None,
                "cpu_fps": cpu_stats["fps"] if cpu_stats else None,
                "gpu_mean_ms": gpu_stats["mean_ms"] if gpu_stats else None,
                "gpu_p95_ms": gpu_stats["p95_ms"] if gpu_stats else None,
                "gpu_fps": gpu_stats["fps"] if gpu_stats else None,
                "delta_map50_95": None,
                "flag": "",
                "notes": notes,
            }
        )

    # Variant A: YOLO11n PyTorch FP32 (baseline)
    m_95, m_50 = _eval_map(primary_pt, data_yaml, imgsz, val_conf, val_iou, "0" if cuda_ok else "cpu")
    cpu_s = _time_pytorch(primary_pt, "cpu", False, imgsz, warmup, runs)
    gpu_s = _time_pytorch(primary_pt, "cuda:0", False, imgsz, warmup, runs) if cuda_ok else None
    add_row("YOLO11n PyTorch FP32", primary_pt, m_95, m_50, cpu_s, gpu_s, notes="Baseline")

    # Variant B: YOLO11n PyTorch FP16 (GPU)
    if cuda_ok:
        yolo_fp16 = YOLO(str(primary_pt))
        res16 = yolo_fp16.val(
            data=str(data_yaml),
            split="val",
            imgsz=imgsz,
            batch=1,
            conf=val_conf,
            iou=val_iou,
            device="0",
            half=True,
            plots=False,
            verbose=False,
        )
        gpu_s16 = _time_pytorch(primary_pt, "cuda:0", True, imgsz, warmup, runs)
        add_row(
            "YOLO11n PyTorch FP16",
            primary_pt,
            round(float(res16.box.map), 4),
            round(float(res16.box.map50), 4),
            None,
            gpu_s16,
            notes="GPU half precision",
        )

    # Variant C: ONNX FP32 (CPU)
    m_95, m_50 = _eval_map(onnx_fp32, data_yaml, imgsz, val_conf, val_iou, "cpu")
    cpu_s = _time_onnx_cpu(onnx_fp32, imgsz, warmup, runs)
    add_row("YOLO11n ONNX FP32", onnx_fp32, m_95, m_50, cpu_s, None, notes="ORT CPUExecutionProvider")

    # Variant D: ONNX Runtime Static INT8 (CPU, 300 val calib)
    m_95, m_50 = _eval_map(onnx_int8_path, data_yaml, imgsz, val_conf, val_iou, "cpu")
    cpu_s = _time_onnx_cpu(onnx_int8_path, imgsz, warmup, runs)
    add_row(
        "YOLO11n ONNX INT8 (Static)",
        onnx_int8_path,
        m_95,
        m_50,
        cpu_s,
        None,
        notes=f"QDQ MinMax, {onnx_int8_meta['calibration_images']} val imgs",
    )

    # Variant E: OpenVINO FP32 (CPU)
    ov_fp32_dir = Path(ov_meta["openvino_fp32_dir"])
    ov_fp32_xml = Path(ov_meta["openvino_fp32_xml"])
    m_95, m_50 = _eval_map(ov_fp32_dir, data_yaml, imgsz, val_conf, val_iou, "cpu")
    cpu_s = _time_openvino_cpu(ov_fp32_xml, imgsz, warmup, runs)
    add_row("YOLO11n OpenVINO FP32", ov_fp32_dir, m_95, m_50, cpu_s, None, notes="OpenVINO CPU")

    # Variant F: OpenVINO INT8 (CPU, NNCF 300 val calib)
    ov_int8_dir = Path(ov_meta["openvino_int8_dir"])
    ov_int8_xml = Path(ov_meta["openvino_int8_xml"])
    m_95, m_50 = _eval_map(ov_int8_dir, data_yaml, imgsz, val_conf, val_iou, "cpu")
    cpu_s = _time_openvino_cpu(ov_int8_xml, imgsz, warmup, runs)
    add_row(
        "YOLO11n OpenVINO INT8",
        ov_int8_dir,
        m_95,
        m_50,
        cpu_s,
        None,
        notes=f"NNCF MIXED, {ov_meta['calibration_images']} val imgs",
    )

    # Variant G: Structured Pruned + Short Fine-tune
    pruned_pt = Path(prune_meta["pruned_weights_path"])
    m_95, m_50 = _eval_map(pruned_pt, data_yaml, imgsz, val_conf, val_iou, "0" if cuda_ok else "cpu")
    cpu_s = _time_pytorch(pruned_pt, "cpu", False, imgsz, warmup, runs)
    gpu_s = _time_pytorch(pruned_pt, "cuda:0", False, imgsz, warmup, runs) if cuda_ok else None
    add_row(
        "YOLO11n Pruned + FT",
        pruned_pt,
        m_95,
        m_50,
        cpu_s,
        gpu_s,
        notes=f"-{prune_meta['param_reduction_pct']}% params ({prune_meta['pruned_gflops']} vs {prune_meta['orig_gflops']} GFLOPs)",
    )

    # Variant H: YOLO11s PyTorch FP32 (heavier backbone comparison)
    if secondary_pt.exists():
        m_95, m_50 = _eval_map(
            secondary_pt, data_yaml, imgsz, val_conf, val_iou, "0" if cuda_ok else "cpu"
        )
        cpu_s = _time_pytorch(secondary_pt, "cpu", False, imgsz, warmup, runs)
        gpu_s = _time_pytorch(secondary_pt, "cuda:0", False, imgsz, warmup, runs) if cuda_ok else None
        add_row("YOLO11s PyTorch FP32", secondary_pt, m_95, m_50, cpu_s, gpu_s, notes="Larger backbone")
    else:
        sec_ref_weights = Path(train_cfg["models"]["secondary"]["pretrained_weights"])
        cpu_s = _time_pytorch(sec_ref_weights, "cpu", False, imgsz, warmup, runs)
        add_row(
            "YOLO11s PyTorch FP32 (Speed/Size Ref)",
            sec_ref_weights,
            None,
            None,
            cpu_s,
            None,
            notes="Backbone speed/size ref; not fine-tuned due to CPU budget",
        )

    # Variant I: TensorRT FP16/INT8 (if available)
    if trt_meta.get("available"):
        eng = Path(trt_meta["engine_path"])
        m_95, m_50 = _eval_map(eng, data_yaml, imgsz, val_conf, val_iou, "0")
        add_row("YOLO11n TensorRT FP16", eng, m_95, m_50, None, None, notes="TRT engine")
    else:
        add_row(
            "YOLO11n TensorRT FP16/INT8",
            None,
            None,
            None,
            None,
            None,
            status="UNAVAILABLE",
            notes=str(trt_meta["reason"]),
        )

    # Flag >2 mAP drop relative to YOLO11n PyTorch FP32 baseline
    base_95 = rows[0]["map50_95"]
    base_50 = rows[0]["map50"]
    for r in rows:
        if r["map50_95"] is not None and base_95 is not None:
            d95 = round(r["map50_95"] - base_95, 4)
            d50 = round(r["map50"] - base_50, 4)
            r["delta_map50_95"] = d95
            if d95 < -max_drop or d50 < -max_drop:
                r["flag"] = "DROP > 2 mAP"

    # Save CSV & JSON & Markdown table
    csv_path = out_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Edge Optimization Benchmark Results",
        "",
        f"Protocol: `imgsz={imgsz}`, `batch=1`, `{warmup}` warm-up runs, `{runs}` timed runs.",
        "",
        "| Variant | Status | Size (MB) | mAP50-95 | mAP50 | ΔmAP50-95 | CPU Mean/p95 (ms) | CPU FPS | GPU Mean/p95 (ms) | GPU FPS | Flag | Notes |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in rows:
        sz = f"{r['size_mb']:.2f}" if r["size_mb"] is not None else "—"
        m95 = f"{r['map50_95']:.4f}" if r["map50_95"] is not None else "—"
        m50 = f"{r['map50']:.4f}" if r["map50"] is not None else "—"
        dm = f"{r['delta_map50_95']:+.4f}" if r["delta_map50_95"] is not None else "—"
        clat = (
            f"{r['cpu_mean_ms']:.2f} / {r['cpu_p95_ms']:.2f}"
            if r["cpu_mean_ms"] is not None
            else "—"
        )
        cfps = f"{r['cpu_fps']:.1f}" if r["cpu_fps"] is not None else "—"
        glat = (
            f"{r['gpu_mean_ms']:.2f} / {r['gpu_p95_ms']:.2f}"
            if r["gpu_mean_ms"] is not None
            else "—"
        )
        gfps = f"{r['gpu_fps']:.1f}" if r["gpu_fps"] is not None else "—"
        md_lines.append(
            f"| {r['variant']} | {r['status']} | {sz} | {m95} | {m50} | {dm} | "
            f"{clat} | {cfps} | {glat} | {gfps} | {r['flag'] or 'OK'} | {r['notes']} |"
        )
    (out_dir / "benchmark_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    _plot_benchmarks(rows, out_dir)

    # Before/after detection comparison images
    sample_n = int(bench_cfg["before_after_sample_count"])
    labeled_vals = [
        p for p in val_images if (proc_dir / "labels" / "val" / f"{p.stem}.txt").exists()
    ]
    before_after_imgs = _render_before_after(
        variants=[
            ("Before: PyTorch FP32", primary_pt, "0" if cuda_ok else "cpu"),
            ("After: ONNX INT8", onnx_int8_path, "cpu"),
            ("After: OpenVINO INT8", ov_int8_dir, "cpu"),
            ("After: Pruned + FT", pruned_pt, "0" if cuda_ok else "cpu"),
        ],
        sample_images=labeled_vals[:sample_n],
        out_dir=resolve_repo_path(bench_cfg["before_after_dir"]),
        train_cfg=train_cfg,
        distance_cfg_path=resolve_repo_path(distance_config_path),
    )

    payload = {
        "rows": rows,
        "onnx_int8": onnx_int8_meta,
        "openvino": ov_meta,
        "tensorrt": trt_meta,
        "pruning": prune_meta,
        "before_after_images": before_after_imgs,
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
