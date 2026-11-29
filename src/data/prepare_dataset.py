"""Download, convert, deduplicate, and split ROADWork + COCO + BDD100K into YOLO format."""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
import yaml
from PIL import Image
from remotezip import RemoteZip
from tqdm import tqdm

from src.config import load_yaml, resolve_repo_path
from src.data.inspect_bdd100k import download_file


@dataclass
class SampleRecord:
    """Unified image record prior to deduplication and splitting."""

    sample_id: str
    source: str
    group_id: str
    image_path: Path
    width: int
    height: int
    boxes_xyxy: list[tuple[int, float, float, float, float]] = field(default_factory=list)


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_dhash(path: Path, hash_size: int = 8) -> int:
    with Image.open(path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | int(pixels[offset + col] > pixels[offset + col + 1])
    return bits


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _extract_roadwork_group(file_name: str) -> str:
    stem = Path(file_name).stem
    # Patterns: pgh<seq_id>_<frame_id> or <city>_<seq_id>_<vid_id>_<frame_id>
    if "_" in stem:
        return stem.rsplit("_", 1)[0]
    m = re.match(r"^(pgh\d+)", stem)
    return m.group(1) if m else stem


def _clip_and_filter_coco_box(
    bbox: list[float],
    img_w: int,
    img_h: int,
    min_w: float,
    min_h: float,
    min_area: float,
) -> tuple[float, float, float, float] | None:
    x, y, w, h = (float(v) for v in bbox)
    x1 = max(0.0, min(float(img_w), x))
    y1 = max(0.0, min(float(img_h), y))
    x2 = max(0.0, min(float(img_w), x + w))
    y2 = max(0.0, min(float(img_h), y + h))
    bw = x2 - x1
    bh = y2 - y1
    if bw < min_w or bh < min_h or (bw * bh) < min_area:
        return None
    return x1, y1, x2, y2


def _download_http_image(url: str, dst: Path, retries: int = 3) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            tmp.write_bytes(resp.content)
            tmp.replace(dst)
            return True
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    return False


def _prepare_roadwork(cfg: dict[str, Any]) -> tuple[list[SampleRecord], dict[str, Any]]:
    rw_cfg = cfg["sources"]["roadwork"]
    filt = cfg["filtering"]
    ann_zip = resolve_repo_path(rw_cfg["annotations_zip_local"])
    ann_dir = resolve_repo_path(rw_cfg["annotations_dir"])
    img_dir = resolve_repo_path(rw_cfg["images_dir"])
    img_dir.mkdir(parents=True, exist_ok=True)

    download_file(rw_cfg["annotations_url"], ann_zip)
    if not ann_dir.exists() or not any(ann_dir.rglob("*.json")):
        ann_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ann_zip, "r") as zf:
            zf.extractall(ann_dir)

    raw_images: dict[str, dict[str, Any]] = {}
    raw_boxes: dict[str, list[tuple[str, list[float]]]] = defaultdict(list)
    cat_total_counts: Counter[str] = Counter()

    for split_name in rw_cfg["split_files"]:
        matches = list(ann_dir.rglob(split_name))
        if not matches:
            raise FileNotFoundError(f"Could not find {split_name} inside {ann_dir}")
        with matches[0].open("r", encoding="utf-8") as f:
            coco = json.load(f)
        id_to_cat = {c["id"]: c["name"] for c in coco.get("categories", [])}
        id_to_img = {im["id"]: im for im in coco.get("images", [])}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0) == 1:
                continue
            cname = id_to_cat.get(ann["category_id"], "")
            im = id_to_img.get(ann["image_id"])
            if not im:
                continue
            fname = im["file_name"]
            raw_images[fname] = im
            raw_boxes[fname].append((cname, ann["bbox"]))
            cat_total_counts[cname] += 1

    cone_name = rw_cfg["cone_category"]
    barrier_name = rw_cfg["barrier_category"]
    fallback_barrier = rw_cfg.get("fallback_barrier_category")
    use_fallback_barricade = (
        cat_total_counts[barrier_name] < int(rw_cfg["min_barrier_total_before_fallback"])
    )
    barrier_names = {barrier_name}
    if use_fallback_barricade and fallback_barrier:
        barrier_names.add(fallback_barrier)

    # Convert and filter candidate images
    barrier_imgs: list[tuple[str, dict[str, Any], list[tuple[int, float, float, float, float]]]] = []
    cone_only_imgs: list[tuple[str, dict[str, Any], list[tuple[int, float, float, float, float]]]] = []

    for fname, im in raw_images.items():
        w, h = int(im["width"]), int(im["height"])
        boxes: list[tuple[int, float, float, float, float]] = []
        has_barrier = False
        for cname, bbox in raw_boxes.get(fname, []):
            if cname == cone_name:
                cls_id = 0
            elif cname in barrier_names:
                cls_id = 1
                has_barrier = True
            else:
                continue
            clipped = _clip_and_filter_coco_box(
                bbox,
                w,
                h,
                float(filt["min_box_width_px"]),
                float(filt["min_box_height_px"]),
                float(filt["min_box_area_px2"]),
            )
            if clipped is not None:
                boxes.append((cls_id, *clipped))
        if not boxes:
            continue
        if has_barrier:
            barrier_imgs.append((fname, im, boxes))
        else:
            cone_only_imgs.append((fname, im, boxes))

    rng = random.Random(int(cfg["dataset"]["seed"]))
    # Prioritize already-cached ROADWork images first, then deterministic shuffle
    barrier_imgs.sort(key=lambda x: (not (img_dir / Path(x[0]).name).exists(), x[0]))
    cone_only_imgs.sort(key=lambda x: (not (img_dir / Path(x[0]).name).exists(), x[0]))
    cached_bar = [x for x in barrier_imgs if (img_dir / Path(x[0]).name).exists()]
    uncached_bar = [x for x in barrier_imgs if not (img_dir / Path(x[0]).name).exists()]
    rng.shuffle(uncached_bar)
    barrier_imgs = cached_bar + uncached_bar

    cached_cone = [x for x in cone_only_imgs if (img_dir / Path(x[0]).name).exists()]
    uncached_cone = [x for x in cone_only_imgs if not (img_dir / Path(x[0]).name).exists()]
    rng.shuffle(uncached_cone)
    cone_only_imgs = cached_cone + uncached_cone

    max_barrier = int(rw_cfg.get("max_barrier_images", len(barrier_imgs)))
    max_cone_only = int(rw_cfg["max_cone_only_images"])
    max_total = int(rw_cfg["max_total_images"])
    kept_bar = barrier_imgs[:max_barrier]
    kept_cone = cone_only_imgs[: max(0, min(max_cone_only, max_total - len(kept_bar)))]
    selected = kept_bar + kept_cone

    # Map basename -> internal zip path inside remote images.zip
    with RemoteZip(rw_cfg["images_url"]) as rz:
        namelist = rz.namelist()
    zip_lookup: dict[str, str] = {}
    for entry in namelist:
        if entry.lower().endswith((".jpg", ".jpeg", ".png")):
            zip_lookup[Path(entry).name] = entry
            zip_lookup[entry] = entry

    to_fetch: list[tuple[str, str, Path]] = []
    for fname, _im, _boxes in selected:
        dst = img_dir / Path(fname).name
        if dst.exists() and dst.stat().st_size > 0:
            continue
        zpath = zip_lookup.get(fname) or zip_lookup.get(Path(fname).name)
        if zpath:
            to_fetch.append((fname, zpath, dst))

    if to_fetch:
        import threading

        n_workers = max(1, int(rw_cfg.get("download_workers", 12)))
        chunk_size = max(1, (len(to_fetch) + n_workers - 1) // n_workers)
        batches = [to_fetch[i : i + chunk_size] for i in range(0, len(to_fetch), chunk_size)]
        lock = threading.Lock()
        pbar = tqdm(total=len(to_fetch), desc="ROADWork images")

        def _fetch_batch_pbar(batch: list[tuple[str, str, Path]]) -> int:
            downloaded = 0
            with RemoteZip(rw_cfg["images_url"]) as rz:
                for _fname, zpath, dst in batch:
                    for attempt in range(3):
                        try:
                            data = rz.read(zpath)
                            tmp = dst.with_suffix(dst.suffix + ".tmp")
                            tmp.write_bytes(data)
                            tmp.replace(dst)
                            downloaded += 1
                            break
                        except Exception:
                            if attempt + 1 < 3:
                                time.sleep(1.5 * (attempt + 1))
                    with lock:
                        pbar.update(1)
            return downloaded

        print(f"Downloading {len(to_fetch)} ROADWork images via RemoteZip ({len(batches)} workers)...")
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_fetch_batch_pbar, b) for b in batches]
            for fut in as_completed(futs):
                fut.result()
        pbar.close()

    records: list[SampleRecord] = []
    for fname, im, boxes in selected:
        local_path = img_dir / Path(fname).name
        if not local_path.exists() or local_path.stat().st_size == 0:
            continue
        records.append(
            SampleRecord(
                sample_id=f"rw_{Path(fname).stem}",
                source="roadwork",
                group_id=f"rw_{_extract_roadwork_group(fname)}",
                image_path=local_path,
                width=int(im["width"]),
                height=int(im["height"]),
                boxes_xyxy=boxes,
            )
        )

    meta = {
        "raw_cone_instances": cat_total_counts[cone_name],
        "raw_barrier_instances": cat_total_counts[barrier_name],
        "raw_barricade_instances": cat_total_counts.get(fallback_barrier or "", 0),
        "used_barricade_fallback": use_fallback_barricade,
        "selected_images": len(records),
    }
    return records, meta


def _prepare_coco_stop_signs(cfg: dict[str, Any]) -> tuple[list[SampleRecord], dict[str, Any]]:
    coco_cfg = cfg["sources"]["coco"]
    filt = cfg["filtering"]
    ann_zip = resolve_repo_path(coco_cfg["annotations_zip_local"])
    ann_dir = resolve_repo_path(coco_cfg["annotations_dir"])
    img_dir = resolve_repo_path(coco_cfg["images_dir"])
    img_dir.mkdir(parents=True, exist_ok=True)

    download_file(coco_cfg["annotations_url"], ann_zip)
    if not ann_dir.exists() or not any(ann_dir.rglob("instances_*2017.json")):
        ann_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ann_zip, "r") as zf:
            for member in zf.namelist():
                if member.endswith(("instances_train2017.json", "instances_val2017.json")):
                    zf.extract(member, ann_dir)

    candidates: list[tuple[str, str, dict[str, Any], list[tuple[int, float, float, float, float]]]] = []
    cat_name = coco_cfg["category_name"]

    for sp in coco_cfg["splits"]:
        matches = list(ann_dir.rglob(sp["json_file"]))
        if not matches:
            raise FileNotFoundError(f"Could not find {sp['json_file']} in {ann_dir}")
        with matches[0].open("r", encoding="utf-8") as f:
            coco = json.load(f)
        stop_ids = {c["id"] for c in coco["categories"] if c["name"] == cat_name}
        id_to_img = {im["id"]: im for im in coco["images"]}
        boxes_by_img: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0) == 1 or ann["category_id"] not in stop_ids:
                continue
            im = id_to_img[ann["image_id"]]
            clipped = _clip_and_filter_coco_box(
                ann["bbox"],
                int(im["width"]),
                int(im["height"]),
                float(filt["min_box_width_px"]),
                float(filt["min_box_height_px"]),
                float(filt["min_box_area_px2"]),
            )
            if clipped is not None:
                boxes_by_img[ann["image_id"]].append((2, *clipped))

        for img_id, boxes in boxes_by_img.items():
            im = id_to_img[img_id]
            url = f"{sp['image_base_url']}/{im['file_name']}"
            candidates.append((sp["name"], url, im, boxes))

    rng = random.Random(int(cfg["dataset"]["seed"]))
    # Prefer val2017 images plus sampled train2017 up to max_images
    val_cands = [c for c in candidates if c[0] == "val2017"]
    train_cands = [c for c in candidates if c[0] == "train2017"]
    rng.shuffle(train_cands)
    max_imgs = int(coco_cfg["max_images"])
    selected = val_cands + train_cands[: max(0, max_imgs - len(val_cands))]

    n_workers = max(1, int(coco_cfg.get("download_workers", 8)))
    print(f"Downloading up to {len(selected)} COCO stop_sign images...")
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = {
            pool.submit(
                _download_http_image, url, img_dir / f"{sp_name}_{im['file_name']}"
            ): (sp_name, im, boxes)
            for sp_name, url, im, boxes in selected
        }
        records: list[SampleRecord] = []
        for fut in tqdm(as_completed(futs), total=len(futs), desc="COCO stop_sign"):
            sp_name, im, boxes = futs[fut]
            ok = fut.result()
            local_path = img_dir / f"{sp_name}_{im['file_name']}"
            if ok and local_path.exists():
                records.append(
                    SampleRecord(
                        sample_id=f"coco_{sp_name}_{Path(im['file_name']).stem}",
                        source="coco",
                        group_id=f"coco_{im['id']}",
                        image_path=local_path,
                        width=int(im["width"]),
                        height=int(im["height"]),
                        boxes_xyxy=boxes,
                    )
                )

    meta = {"available_images": len(candidates), "selected_images": len(records)}
    return records, meta


def _prepare_bdd_hard_negatives(cfg: dict[str, Any]) -> tuple[list[SampleRecord], dict[str, Any]]:
    bdd_cfg = cfg["sources"]["bdd100k"]
    samples_path = resolve_repo_path(bdd_cfg["samples_json_local"])
    img_dir = resolve_repo_path(bdd_cfg["images_dir"])
    img_dir.mkdir(parents=True, exist_ok=True)
    exclude = set(bdd_cfg.get("exclude_categories", []))

    with samples_path.open("r", encoding="utf-8") as f:
        samples = json.load(f).get("samples", [])

    eligible: list[dict[str, Any]] = []
    for s in samples:
        dets = (s.get("detections") or {}).get("detections") or []
        labels = {d.get("label", "") for d in dets}
        if labels & exclude:
            continue
        eligible.append(s)

    rng = random.Random(int(cfg["dataset"]["seed"]))
    rng.shuffle(eligible)
    target_n = int(bdd_cfg["hard_negative_count"])
    chosen = eligible[:target_n]

    base_url = bdd_cfg["image_base_url"].rstrip("/")
    records: list[SampleRecord] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {}
        for s in chosen:
            fp = s["filepath"]  # e.g. data/b1c66a42-6f7d68ca.jpg
            fname = Path(fp).name
            url = f"{base_url}/{fname}"
            dst = img_dir / fname
            futs[pool.submit(_download_http_image, url, dst)] = (s, dst)

        for fut in tqdm(as_completed(futs), total=len(futs), desc="BDD100K hard negatives"):
            s, dst = futs[fut]
            if fut.result() and dst.exists():
                meta = s.get("metadata") or {}
                records.append(
                    SampleRecord(
                        sample_id=f"bdd_{dst.stem}",
                        source="bdd100k_neg",
                        group_id=f"bdd_{dst.stem}",
                        image_path=dst,
                        width=int(meta.get("width", 1280)),
                        height=int(meta.get("height", 720)),
                        boxes_xyxy=[],
                    )
                )

    return records, {"eligible_no_traffic_sign": len(eligible), "selected_images": len(records)}


def _deduplicate(records: list[SampleRecord], hamming_thresh: int) -> tuple[list[SampleRecord], dict[str, int]]:
    # Sort deterministically so barrier-rich / primary samples are preserved first
    records_sorted = sorted(records, key=lambda r: (r.source != "roadwork", r.sample_id))
    seen_sha: set[str] = set()
    seen_dhashes: list[int] = []
    kept: list[SampleRecord] = []
    exact_dups = 0
    near_dups = 0

    for rec in tqdm(records_sorted, desc="Deduplicating"):
        try:
            with Image.open(rec.image_path) as im:
                w, h = im.size
            if w <= 0 or h <= 0:
                continue
            rec.width, rec.height = w, h
        except Exception:
            continue

        sha = _compute_sha256(rec.image_path)
        if sha in seen_sha:
            exact_dups += 1
            continue
        dh = _compute_dhash(rec.image_path)
        if any(_hamming_distance(dh, prev) <= hamming_thresh for prev in seen_dhashes):
            near_dups += 1
            continue

        seen_sha.add(sha)
        seen_dhashes.append(dh)
        kept.append(rec)

    return kept, {"exact_dups_removed": exact_dups, "near_dups_removed": near_dups}


def _stratified_group_split(
    records: list[SampleRecord],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, list[SampleRecord]]:
    groups: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in records:
        groups[rec.group_id].append(rec)

    # Stratify per signature tuple (has_cone, has_barrier, has_stop, is_neg)
    buckets: dict[tuple[bool, bool, bool, bool], list[list[SampleRecord]]] = defaultdict(list)
    for _gid, grp_recs in sorted(groups.items()):
        cls_present = {b[0] for r in grp_recs for b in r.boxes_xyxy}
        sig = (0 in cls_present, 1 in cls_present, 2 in cls_present, len(cls_present) == 0)
        buckets[sig].append(grp_recs)

    rng = random.Random(seed)
    splits: dict[str, list[SampleRecord]] = {"train": [], "val": [], "test": []}
    totals = {"train": 0, "val": 0, "test": 0}
    target_ratios = {"train": train_ratio, "val": val_ratio, "test": max(0.0, 1.0 - train_ratio - val_ratio)}

    for _sig, grp_list in sorted(buckets.items()):
        rng.shuffle(grp_list)
        # Largest groups assigned first for tight split balance
        grp_list.sort(key=len, reverse=True)
        bucket_counts = {"train": 0, "val": 0, "test": 0}
        bucket_total = sum(len(g) for g in grp_list)
        for grp in grp_list:
            # Pick split furthest below its proportional target within this stratum
            best_split = min(
                ("train", "val", "test"),
                key=lambda s: (
                    (bucket_counts[s] / max(1, bucket_total)) - target_ratios[s],
                    totals[s],
                ),
            )
            splits[best_split].extend(grp)
            bucket_counts[best_split] += len(grp)
            totals[best_split] += len(grp)

    return splits


def _export_yolo_split(cfg: dict[str, Any], splits: dict[str, list[SampleRecord]]) -> dict[str, Any]:
    out_dir = resolve_repo_path(cfg["paths"]["processed_dir"])
    if out_dir.exists():
        shutil.rmtree(out_dir)

    counts: dict[str, Any] = {}
    for split_name, recs in splits.items():
        img_out = out_dir / "images" / split_name
        lbl_out = out_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        inst_counter = Counter()
        hard_neg_count = 0
        for rec in recs:
            ext = rec.image_path.suffix.lower()
            if ext not in {".jpg", ".jpeg", ".png"}:
                ext = ".jpg"
            dst_img = img_out / f"{rec.sample_id}{ext}"
            shutil.copy2(rec.image_path, dst_img)

            if not rec.boxes_xyxy:
                # Ultralytics treats images without label files as background/hard negatives,
                # preserving zero empty label files across labels/.
                hard_neg_count += 1
                continue

            lines: list[str] = []
            for cls_id, x1, y1, x2, y2 in rec.boxes_xyxy:
                xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / rec.width))
                yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / rec.height))
                bw = max(1e-5, min(1.0, (x2 - x1) / rec.width))
                bh = max(1e-5, min(1.0, (y2 - y1) / rec.height))
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                inst_counter[cls_id] += 1

            dst_lbl = lbl_out / f"{rec.sample_id}.txt"
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")

        classes = {int(k): v for k, v in cfg["dataset"]["classes"].items()}
        counts[split_name] = {
            "images": len(recs),
            "hard_negatives": hard_neg_count,
            "instances": {classes[cid]: inst_counter.get(cid, 0) for cid in sorted(classes)},
        }

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {int(k): v for k, v in cfg["dataset"]["classes"].items()},
    }
    data_yaml_path = resolve_repo_path(cfg["paths"]["data_yaml"])
    data_yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    # Seed committed sample asset image for fresh-clone `make infer`
    sample_dst = resolve_repo_path(cfg["paths"]["sample_asset_image"])
    sample_dst.parent.mkdir(parents=True, exist_ok=True)
    # Pick a test image that contains both cone and barrier if available, else first cone test image
    preferred = [
        r for r in splits["test"]
        if {b[0] for b in r.boxes_xyxy} >= {0, 1}
    ] or [r for r in splits["test"] if len(r.boxes_xyxy) >= 2] or splits["test"]
    if preferred:
        shutil.copy2(preferred[0].image_path, sample_dst)

    return counts


def build_dataset(config_path: str | Path) -> dict[str, Any]:
    """Run full Phase 1 acquisition, deduplication, splitting, and YOLO export."""
    cfg = load_yaml(config_path)
    rw_records, rw_meta = _prepare_roadwork(cfg)
    coco_records, coco_meta = _prepare_coco_stop_signs(cfg)
    bdd_records, bdd_meta = _prepare_bdd_hard_negatives(cfg)

    all_records = rw_records + coco_records + bdd_records
    deduped, dedup_meta = _deduplicate(
        all_records, int(cfg["filtering"]["dhash_hamming_threshold"])
    )
    splits = _stratified_group_split(
        deduped,
        float(cfg["split"]["train_ratio"]),
        float(cfg["split"]["val_ratio"]),
        int(cfg["dataset"]["seed"]),
    )
    split_counts = _export_yolo_split(cfg, splits)

    manifest = {
        "sources": {
            "roadwork": rw_meta,
            "coco_stop_sign": coco_meta,
            "bdd100k_hard_negatives": bdd_meta,
        },
        "deduplication": dedup_meta,
        "counts": split_counts,
    }
    manifest_path = resolve_repo_path(cfg["paths"]["manifest_json"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
