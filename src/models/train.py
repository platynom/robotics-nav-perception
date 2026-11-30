"""Two-stage (plus optional class-balanced continuation) transfer learning for YOLO11."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import YOLO

from src.config import load_yaml, resolve_repo_path


def _extract_val_metrics(val_res: Any, class_names: dict[int, str]) -> dict[str, Any]:
    box = val_res.box
    per_class: dict[str, dict[str, float]] = {}
    for idx, cname in sorted(class_names.items()):
        ap50 = float(box.ap50[idx]) if idx < len(box.ap50) else 0.0
        ap = float(box.ap[idx]) if idx < len(box.ap) else 0.0
        per_class[cname] = {
            "map50": round(ap50, 4),
            "map50_95": round(ap, 4),
        }
    return {
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "per_class": per_class,
    }


def _build_balanced_train_yaml(data_yaml: Path, barrier_repeat_factor: int) -> Path:
    """Create a train-only manifest oversampling barrier images without touching val/test."""
    ds_root = data_yaml.parent
    train_img_dir = ds_root / "images" / "train"
    train_lbl_dir = ds_root / "labels" / "train"

    entries: list[str] = []
    for img_path in sorted(train_img_dir.glob("*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        rel_str = str(img_path.resolve())
        entries.append(rel_str)
        lbl_path = train_lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            cids = {
                int(float(line.split()[0]))
                for line in lbl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            if 1 in cids:
                for _ in range(max(0, barrier_repeat_factor - 1)):
                    entries.append(rel_str)

    bal_txt = ds_root / "train_balanced.txt"
    bal_txt.write_text("\n".join(entries) + "\n", encoding="utf-8")

    base_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    base_cfg["train"] = "train_balanced.txt"
    bal_yaml = ds_root / "data_balanced.yaml"
    bal_yaml.write_text(yaml.safe_dump(base_cfg, sort_keys=False), encoding="utf-8")
    return bal_yaml


def _train_model_variant(
    variant_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    data_yaml: Path,
    class_names: dict[int, str],
) -> dict[str, Any]:
    if str(train_cfg["device"]).lower() == "cpu" and train_cfg.get("cpu_threads"):
        torch.set_num_threads(int(train_cfg["cpu_threads"]))

    name = variant_cfg["name"]
    out_root = resolve_repo_path(train_cfg["paths"]["output_root"]) / name
    aug = train_cfg["augmentation"]
    train_imgsz = int(train_cfg.get("train_imgsz", train_cfg["imgsz"]))

    common_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "imgsz": train_imgsz,
        "batch": int(variant_cfg["batch"]),
        "device": str(train_cfg["device"]),
        "workers": int(train_cfg["workers"]),
        "cache": train_cfg.get("cache", False),
        "amp": bool(train_cfg["amp"]),
        "seed": int(train_cfg["seed"]),
        "deterministic": bool(train_cfg["deterministic"]),
        "exist_ok": True,
        "plots": True,
        "verbose": True,
        "flipud": float(aug["flipud"]),
        "fliplr": float(aug["fliplr"]),
        "degrees": float(aug["degrees"]),
        "translate": float(aug["translate"]),
        "scale": float(aug["scale"]),
        "shear": float(aug["shear"]),
        "perspective": float(aug["perspective"]),
        "hsv_h": float(aug["hsv_h"]),
        "hsv_s": float(aug["hsv_s"]),
        "hsv_v": float(aug["hsv_v"]),
        "mosaic": float(aug["mosaic"]),
        "mixup": float(aug["mixup"]),
    }

    # Stage 1: Frozen backbone head adaptation
    s1 = variant_cfg["stage1"]
    s1_best = out_root / "stage1" / "weights" / "best.pt"
    if not s1_best.exists():
        model_s1 = YOLO(str(variant_cfg["pretrained_weights"]))
        model_s1.train(
            **common_kwargs,
            project=str(out_root),
            name="stage1",
            epochs=int(s1["epochs"]),
            freeze=int(s1["freeze_layers"]),
            lr0=float(s1["lr0"]),
            lrf=float(s1["lrf"]),
            warmup_epochs=float(s1["warmup_epochs"]),
            optimizer=str(s1["optimizer"]),
            cos_lr=bool(s1["cos_lr"]),
            patience=int(s1["epochs"]),
        )
        if not s1_best.exists():
            s1_best = out_root / "stage1" / "weights" / "last.pt"

    # Stage 2: Unfrozen full-network fine-tuning with early stopping
    s2 = variant_cfg["stage2"]
    s2_best = out_root / "stage2" / "weights" / "best.pt"
    if not s2_best.exists():
        model_s2 = YOLO(str(s1_best))
        model_s2.train(
            **common_kwargs,
            project=str(out_root),
            name="stage2",
            epochs=int(s2["epochs"]),
            patience=int(s2["patience"]),
            freeze=int(s2["freeze_layers"]),
            lr0=float(s2["lr0"]),
            lrf=float(s2["lrf"]),
            warmup_epochs=float(s2["warmup_epochs"]),
            optimizer=str(s2["optimizer"]),
            cos_lr=bool(s2["cos_lr"]),
            close_mosaic=int(s2["close_mosaic"]),
        )
        if not s2_best.exists():
            s2_best = out_root / "stage2" / "weights" / "last.pt"

    final_best = s2_best
    final_stage_dir = out_root / "stage2"

    # Optional Stage 3: Barrier class-balanced continuation fine-tuning
    s3 = variant_cfg.get("stage3_balanced", {})
    if s3.get("enabled", False):
        bal_yaml = _build_balanced_train_yaml(
            data_yaml, int(s3.get("barrier_repeat_factor", 2))
        )
        s3_kwargs = dict(common_kwargs)
        s3_kwargs["data"] = str(bal_yaml)
        model_s3 = YOLO(str(s2_best))
        model_s3.train(
            **s3_kwargs,
            project=str(out_root),
            name="stage3_balanced",
            epochs=int(s3["epochs"]),
            patience=int(s3["patience"]),
            freeze=0,
            lr0=float(s3["lr0"]),
            lrf=float(s3["lrf"]),
            warmup_epochs=float(s3["warmup_epochs"]),
            optimizer=str(s3["optimizer"]),
            cos_lr=bool(s3["cos_lr"]),
            close_mosaic=int(s3["close_mosaic"]),
        )
        s3_best = out_root / "stage3_balanced" / "weights" / "best.pt"
        if not s3_best.exists():
            s3_best = out_root / "stage3_balanced" / "weights" / "last.pt"
        final_best = s3_best
        final_stage_dir = out_root / "stage3_balanced"

    eval_cfg = train_cfg["eval"]
    val_model = YOLO(str(final_best))
    val_res = val_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=int(train_cfg["imgsz"]),
        batch=1,
        conf=float(eval_cfg["val_conf"]),
        iou=float(eval_cfg["val_iou"]),
        device=str(train_cfg["device"]),
        project=str(final_stage_dir),
        name="val_640",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    metrics = _extract_val_metrics(val_res, class_names)
    metrics["best_weights"] = str(final_best)

    metrics_file = final_stage_dir / "val_metrics.json"
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def run_training(train_config_path: str | Path, dataset_config_path: str | Path) -> dict[str, Any]:
    """Train primary (YOLO11n) and optional secondary (YOLO11s) models and check val gate."""
    train_cfg = load_yaml(train_config_path)
    ds_cfg = load_yaml(dataset_config_path)
    data_yaml = resolve_repo_path(ds_cfg["paths"]["data_yaml"])
    class_names = {int(k): str(v) for k, v in ds_cfg["dataset"]["classes"].items()}

    summary: dict[str, Any] = {}

    primary_metrics = _train_model_variant(
        train_cfg["models"]["primary"], train_cfg, data_yaml, class_names
    )
    summary["primary"] = primary_metrics

    export_primary = resolve_repo_path(train_cfg["paths"]["primary_weights_export"])
    export_primary.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(primary_metrics["best_weights"], export_primary)

    gates = train_cfg["gates"]
    min_overall = float(gates["min_overall_val_map50"])
    min_cls = float(gates["min_per_class_val_map50"])
    gate_failures: list[str] = []
    if primary_metrics["map50"] < min_overall:
        gate_failures.append(
            f"Primary overall val mAP50={primary_metrics['map50']:.4f} < {min_overall:.2f}"
        )
    for cname, cvals in primary_metrics["per_class"].items():
        if cvals["map50"] < min_cls:
            gate_failures.append(
                f"Primary class '{cname}' val mAP50={cvals['map50']:.4f} < {min_cls:.2f}"
            )

    sec_cfg = train_cfg["models"].get("secondary", {})
    if sec_cfg.get("enabled", False) and not gate_failures:
        sec_metrics = _train_model_variant(sec_cfg, train_cfg, data_yaml, class_names)
        summary["secondary"] = sec_metrics
        export_sec = resolve_repo_path(train_cfg["paths"]["secondary_weights_export"])
        export_sec.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sec_metrics["best_weights"], export_sec)

    summary_path = resolve_repo_path(train_cfg["paths"]["output_root"]) / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if gate_failures:
        raise RuntimeError("Training gate failed: " + "; ".join(gate_failures))
    return summary
