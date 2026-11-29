"""Inspect BDD100K detection schema and verify absence of target classes."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import requests

from src.config import load_yaml, resolve_repo_path


def download_file(url: str, dst: Path, timeout: int = 120) -> Path:
    """Stream-download a file if it does not already exist locally."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dst)
    return dst


def audit_bdd100k_schema(config_path: str | Path) -> dict[str, Any]:
    """Download BDD100K samples.json (10k val samples) and audit all label classes."""
    cfg = load_yaml(config_path)
    bdd_cfg = cfg["sources"]["bdd100k"]
    samples_path = resolve_repo_path(bdd_cfg["samples_json_local"])
    download_file(bdd_cfg["samples_json_url"], samples_path)

    with samples_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    samples = payload.get("samples", [])
    class_counts: Counter[str] = Counter()
    images_without_traffic_sign = 0
    for sample in samples:
        dets = (sample.get("detections") or {}).get("detections") or []
        labels = [d.get("label", "") for d in dets if d.get("label")]
        class_counts.update(labels)
        if "traffic sign" not in labels:
            images_without_traffic_sign += 1

    target_queries = {
        "cone": sum(v for k, v in class_counts.items() if "cone" in k.lower()),
        "barrier": sum(v for k, v in class_counts.items() if "barrier" in k.lower()),
        "stop_sign": sum(v for k, v in class_counts.items() if "stop" in k.lower()),
    }
    assert all(v == 0 for v in target_queries.values()), (
        f"Unexpected target class matches in BDD100K: {target_queries}"
    )

    report = {
        "source": bdd_cfg["samples_json_url"],
        "total_samples": len(samples),
        "unique_classes": sorted(class_counts.keys()),
        "class_instance_counts": dict(sorted(class_counts.items())),
        "target_class_counts": target_queries,
        "images_without_traffic_sign": images_without_traffic_sign,
        "finding": (
            "Confirmed 0 occurrences of cone, barrier, or stop_sign in BDD100K. "
            "BDD100K collapses all regulatory signs into generic 'traffic sign' and has no "
            "work-zone cone/barrier categories."
        ),
    }

    audit_out = resolve_repo_path(cfg["paths"]["bdd100k_audit_json"])
    audit_out.parent.mkdir(parents=True, exist_ok=True)
    audit_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
