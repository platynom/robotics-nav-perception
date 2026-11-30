"""Structured channel pruning via torch-pruning + short recovery fine-tune."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch_pruning as tp
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules import C3k2, Detect
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.torch_utils import de_parallel


def _make_pruned_trainer_cls(pruned_nn_model: nn.Module):
    class PrunedDetectionTrainer(DetectionTrainer):
        def setup_model(self) -> nn.Module | None:
            model = deepcopy(pruned_nn_model)
            for param in model.parameters():
                param.requires_grad = True
            self.model = model
            return None

    return PrunedDetectionTrainer


def prune_and_finetune(
    weights_path: Path,
    data_yaml: Path,
    train_cfg: dict[str, Any],
    opt_cfg: dict[str, Any],
    models_dir: Path,
) -> dict[str, Any]:
    """Apply L2 structured channel pruning to YOLO11n and run short recovery fine-tuning."""
    models_dir.mkdir(parents=True, exist_ok=True)
    prune_cfg = opt_cfg["pruning"]
    imgsz = int(opt_cfg["benchmark"]["imgsz"])
    ratio = float(prune_cfg["pruning_ratio"])
    round_to = int(prune_cfg["round_to"])

    yolo = YOLO(str(weights_path))
    model = deepcopy(yolo.model).float().cpu().eval()
    for p in model.parameters():
        p.requires_grad = True

    example_inputs = torch.randn(1, 3, imgsz, imgsz)
    orig_macs, orig_params = tp.utils.count_ops_and_params(model, example_inputs)

    final_pruned_path = models_dir / "yolo11n_pruned.pt"
    if final_pruned_path.exists():
        reloaded = YOLO(str(final_pruned_path))
        reloaded_model = de_parallel(reloaded.model).float().cpu().eval()
        final_macs, final_params = tp.utils.count_ops_and_params(reloaded_model, example_inputs)
        if final_params < orig_params:
            return {
                "pruned_weights_path": str(final_pruned_path),
                "orig_params": int(orig_params),
                "pruned_params": int(final_params),
                "param_reduction_pct": round((1.0 - final_params / orig_params) * 100.0, 2),
                "orig_gflops": round((2.0 * orig_macs) / 1e9, 3),
                "pruned_gflops": round((2.0 * final_macs) / 1e9, 3),
            }

    ignored_layers: list[nn.Module] = []
    for module in model.modules():
        cls_name = type(module).__name__
        if isinstance(module, Detect) or "PSA" in cls_name or "Attention" in cls_name:
            ignored_layers.append(module)
        elif isinstance(module, C3k2):
            # C3k2.cv1 uses .chunk(2, 1) and cv2 joins residual Concat; prune internal bottlenecks & stem/downsampling Convs cleanly.
            ignored_layers.append(module.cv1)
            ignored_layers.append(module.cv2)

    importance = tp.importance.MagnitudeImportance(p=2)
    pruner = tp.pruner.MagnitudePruner(
        model,
        example_inputs,
        importance=importance,
        pruning_ratio=ratio,
        round_to=round_to,
        ignored_layers=ignored_layers,
    )
    pruner.step()

    # Validate forward pass on pruned model
    with torch.no_grad():
        _ = model(example_inputs)
    pruned_macs, pruned_params = tp.utils.count_ops_and_params(model, example_inputs)

    if str(train_cfg["device"]).lower() == "cpu" and train_cfg.get("cpu_threads"):
        torch.set_num_threads(int(train_cfg["cpu_threads"]))

    # Fine-tune the exact pruned architecture via custom DetectionTrainer
    aug = train_cfg["augmentation"]
    recovery_imgsz = int(prune_cfg.get("recovery_imgsz", imgsz))
    recovery_dir = models_dir / "pruned_recovery"
    overrides = {
        "model": str(weights_path),
        "data": str(data_yaml),
        "epochs": int(prune_cfg["recovery_epochs"]),
        "patience": int(prune_cfg["recovery_patience"]),
        "imgsz": recovery_imgsz,
        "batch": int(prune_cfg["recovery_batch"]),
        "device": str(train_cfg["device"]),
        "workers": int(train_cfg["workers"]),
        "cache": train_cfg.get("cache", False),
        "amp": False,
        "lr0": float(prune_cfg["recovery_lr0"]),
        "lrf": float(prune_cfg["recovery_lrf"]),
        "warmup_epochs": 1.0,
        "optimizer": "AdamW",
        "cos_lr": True,
        "flipud": float(aug["flipud"]),
        "fliplr": float(aug["fliplr"]),
        "degrees": float(aug["degrees"]),
        "translate": float(aug["translate"]),
        "scale": float(aug["scale"]),
        "hsv_h": float(aug["hsv_h"]),
        "hsv_s": float(aug["hsv_s"]),
        "hsv_v": float(aug["hsv_v"]),
        "mosaic": 0.5,
        "close_mosaic": 3,
        "project": str(models_dir),
        "name": "pruned_recovery",
        "exist_ok": True,
        "plots": True,
        "verbose": True,
    }
    trainer_cls = _make_pruned_trainer_cls(model)
    trainer = trainer_cls(cfg=DEFAULT_CFG, overrides=overrides)
    trainer.train()

    best_pruned = recovery_dir / "weights" / "best.pt"
    if not best_pruned.exists():
        best_pruned = recovery_dir / "weights" / "last.pt"

    final_pruned_path = models_dir / "yolo11n_pruned.pt"
    # Verify reloaded weights preserve pruned parameter count (did not reset to unpruned)
    reloaded = YOLO(str(best_pruned))
    reloaded_model = de_parallel(reloaded.model).float().cpu().eval()
    final_macs, final_params = tp.utils.count_ops_and_params(reloaded_model, example_inputs)
    if final_params >= orig_params:
        raise RuntimeError(
            f"Pruned checkpoint parameter count ({final_params}) was not reduced below original ({orig_params})"
        )

    # Save clean portable checkpoint
    torch.save({"model": deepcopy(reloaded_model).half()}, str(final_pruned_path))

    return {
        "pruned_weights_path": str(final_pruned_path),
        "orig_params": int(orig_params),
        "pruned_params": int(final_params),
        "param_reduction_pct": round((1.0 - final_params / orig_params) * 100.0, 2),
        "orig_gflops": round((2.0 * orig_macs) / 1e9, 3),
        "pruned_gflops": round((2.0 * final_macs) / 1e9, 3),
    }
