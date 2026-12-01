"""Train and gate YOLO11s on a Colab A100 or L4 with mounted Drive."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, quantiles
from zipfile import ZipFile

GPU_LIMIT_SECONDS = 80 * 60
PUBLISH_RESERVE_SECONDS = 60
PROMOTION_THRESHOLD = 0.410
MAX_EPOCHS = 100
IMAGE_SIZE = 640
CALIBRATION_IMAGES = 300
WARMUP_RUNS = 50
TIMED_RUNS = 300
CHECKPOINT_INTERVAL_SECONDS = 120


def utc(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def write_summary(path: Path, summary: dict) -> None:
    draft = path.with_suffix(".tmp")
    with draft.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    draft.replace(path)


def install(*packages: str) -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", *packages],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


def metric_summary(metrics) -> dict[str, float]:
    return {"map50": float(metrics.box.map50), "map50_95": float(metrics.box.map)}


def stop_at_epoch_limit(trainer) -> None:
    # Ultralytics can derive its epoch count from the time option during training.
    if trainer.epoch + 1 >= MAX_EPOCHS:
        trainer.stop = True


def copy_artifact(source: Path, destination: Path) -> None:
    draft = destination.with_name(f".{destination.name}.tmp")
    with source.open("rb") as original, draft.open("wb") as staged:
        shutil.copyfileobj(original, staged)
        staged.flush()
        os.fsync(staged.fileno())
    draft.replace(destination)


def run_workload(archive: Path, output: Path, job: Path, summary: dict) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    gpu = torch.cuda.get_device_name(0)
    summary["gpu"] = gpu
    if not any(name in gpu for name in ("A100", "L4")):
        raise RuntimeError(f"Unexpected Colab GPU: {gpu}")

    install("ultralytics==8.4.19")
    import yaml
    from ultralytics import YOLO

    dataset = job / "dataset"
    local_archive = job / archive.name
    shutil.copyfile(archive, local_archive)
    with ZipFile(local_archive) as zipped:
        zipped.extractall(dataset)
    data = dataset / "data.yaml"
    balanced = dataset / "data_balanced.yaml"
    if not balanced.is_file():
        raise FileNotFoundError("The original balanced training manifest is missing")

    best = job / "train" / "weights" / "best.pt"
    results = job / "train" / "results.csv"
    last_publish = None

    def publish_checkpoint(_trainer=None, *, force=False):
        nonlocal last_publish
        now = time.monotonic()
        if (
            not force
            and last_publish is not None
            and now - last_publish < CHECKPOINT_INTERVAL_SECONDS
        ):
            return
        for source in (best, results):
            if source.is_file():
                copy_artifact(source, output / source.name)
        last_publish = now

    detector = YOLO("yolo11s.pt")
    detector.add_callback("on_model_save", publish_checkpoint)
    detector.add_callback("on_fit_epoch_end", stop_at_epoch_limit)
    try:
        detector.train(
            data=str(balanced),
            epochs=MAX_EPOCHS,
            imgsz=IMAGE_SIZE,
            batch=16,
            workers=2,
            patience=20,
            cos_lr=True,
            close_mosaic=10,
            time=1.0,
            amp=True,
            device=0,
            seed=42,
            project=str(job),
            name="train",
            plots=False,
            verbose=False,
        )
    finally:
        publish_checkpoint(force=True)

    options = {
        "data": str(data),
        "imgsz": IMAGE_SIZE,
        "device": 0,
        "conf": 0.001,
        "iou": 0.70,
        "batch": 1,
        "plots": False,
        "verbose": False,
        "project": str(job / "evaluation"),
    }
    summary["val"] = metric_summary(YOLO(str(best)).val(split="val", **options))
    if summary["val"]["map50_95"] < PROMOTION_THRESHOLD:
        summary["status"] = "below_threshold"
        return

    # Claim the only test evaluation before its first forward pass.
    with (output / "test.started").open("x", encoding="utf-8") as marker:
        marker.write(utc(time.time()) + "\n")
    summary["test"] = metric_summary(YOLO(str(best)).val(split="test", **options))

    cuda_major = (torch.version.cuda or "12").split(".", 1)[0]
    install("onnx", f"tensorrt-cu{cuda_major}>=10,<11")
    from ultralytics.nn.autobackend import AutoBackend

    val_images = sorted((dataset / "images" / "val").glob("*.jpg"))
    if len(val_images) < CALIBRATION_IMAGES:
        raise ValueError("TensorRT INT8 needs 300 validation images")
    image_list = dataset / "calibration_300.txt"
    image_list.write_text(
        "".join(f"{p}\n" for p in val_images[:CALIBRATION_IMAGES]), encoding="utf-8"
    )
    calibration = dataset / "calibration.yaml"
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    config.update(path=str(dataset), val=image_list.name)
    config.pop("test", None)
    calibration.write_text(yaml.safe_dump(config), encoding="utf-8")
    engine = YOLO(str(best)).export(
        format="engine",
        imgsz=IMAGE_SIZE,
        batch=1,
        device=0,
        int8=True,
        data=str(calibration),
        split="val",
        simplify=False,
    )
    backend = AutoBackend(str(engine), device=torch.device("cuda:0"), fp16=False)
    dtype = torch.float16 if backend.fp16 else torch.float32
    example = torch.rand((1, 3, IMAGE_SIZE, IMAGE_SIZE), device="cuda:0", dtype=dtype)
    timings = []
    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            backend(example)
        torch.cuda.synchronize()
        for _ in range(TIMED_RUNS):
            start = time.perf_counter()
            backend(example)
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
    mean_ms = mean(timings)
    summary["tensorrt_int8"] = {
        "fps": 1000 / mean_ms,
        "mean_ms": mean_ms,
        "p95_ms": quantiles(timings, n=100, method="inclusive")[94],
        "val": metric_summary(YOLO(str(engine), task="detect").val(split="val", **options)),
        "imgsz": IMAGE_SIZE,
        "batch": 1,
        "warmup_runs": WARMUP_RUNS,
        "timed_runs": TIMED_RUNS,
        "calibration_images": CALIBRATION_IMAGES,
    }
    summary["status"] = "promoted"


def deadline_reached(_signum, _frame) -> None:
    raise TimeoutError("Stopped to publish the result before the 80-minute runtime cap")


def run_on_colab(drive: Path, allocated_at: float) -> None:
    from google.colab import runtime

    started = time.time()
    summary = {
        "status": "failed",
        "gpu": None,
        "allocated_at_utc": utc(allocated_at),
        "started_at_utc": utc(started),
        "val": None,
        "test": None,
        "tensorrt_int8": None,
        "promotion_threshold": PROMOTION_THRESHOLD,
    }
    archive = drive / "dataset_yolo.zip"
    output = drive / "yolo11s"
    target = output / "summary.json"
    publish_to_drive = False
    try:
        if not archive.is_file():
            raise FileNotFoundError("Authorized Drive mount or dataset_yolo.zip is missing")
        output.mkdir(exist_ok=True)
        if target.exists() or (output / "test.started").exists():
            raise FileExistsError("A prior summary or test claim already exists")
        with (output / f"run.{int(allocated_at)}.started").open("x", encoding="utf-8") as marker:
            marker.write(utc(started) + "\n")
        publish_to_drive = True
        budget = math.floor(allocated_at + GPU_LIMIT_SECONDS - PUBLISH_RESERVE_SECONDS - started)
        if allocated_at > started or budget <= 0:
            raise TimeoutError("Invalid Colab allocation timestamp or expired runtime budget")
        signal.signal(signal.SIGALRM, deadline_reached)
        signal.alarm(budget)
        with tempfile.TemporaryDirectory(prefix="eric-yolo11s-", dir="/content") as temporary:
            with open(os.devnull, "w", encoding="utf-8") as quiet:
                with redirect_stdout(quiet), redirect_stderr(quiet):
                    run_workload(archive, output, Path(temporary), summary)
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        signal.alarm(0)
        ended = time.time()
        seconds = max(0.0, ended - allocated_at)
        gpu = summary["gpu"] or ""
        rate = 12 if "A100" in gpu else 5 if "L4" in gpu else None
        summary.update(
            ended_at_utc=utc(ended),
            runtime_minutes=round(seconds / 60, 2),
            estimated_compute_units=round(rate * seconds / 3600, 2) if rate else None,
        )
        try:
            destination = (
                target if publish_to_drive else Path("/content/yolo11s_summary_unpersisted.json")
            )
            write_summary(destination, summary)
        finally:
            runtime.unassign()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allocated-at", type=float, required=True, help="Runtime allocation UNIX timestamp."
    )
    parser.add_argument("--drive", type=Path, default=Path("/content/drive/MyDrive/eric_robotics"))
    parser.add_argument(
        "--watchdog-session", help="Run locally to release this CLI session at the hard deadline."
    )
    args = parser.parse_args()
    if not math.isfinite(args.allocated_at) or args.allocated_at <= 0:
        parser.error("--allocated-at must be a positive finite UNIX timestamp")
    if args.watchdog_session:
        time.sleep(max(0.0, args.allocated_at + GPU_LIMIT_SECONDS - time.time()))
        subprocess.run(
            ["colab", "stop", "-s", args.watchdog_session],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        run_on_colab(args.drive, args.allocated_at)


if __name__ == "__main__":
    main()
