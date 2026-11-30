"""Cone tracking across video frames using two-stage ByteTrack-style IoU matching + Lucas-Kanade optical flow."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from remotezip import RemoteZip
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from src.config import load_yaml, resolve_repo_path
from src.distance.estimator import FusedDistanceEstimator
from src.models.infer import resolve_weights_path
from src.viz.annotate import DetectionWithDistance, draw_detections


@dataclass
class _Track:
    track_id: int
    class_id: int
    bbox: list[float]
    age_lost: int = 0


def _iou_matrix(tracks: list[_Track], boxes: list[list[float]]) -> np.ndarray:
    mat = np.zeros((len(tracks), len(boxes)), dtype=np.float64)
    for i, tr in enumerate(tracks):
        ax1, ay1, ax2, ay2 = tr.bbox
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        for j, b in enumerate(boxes):
            bx1, by1, bx2, by2 = b
            ix1 = max(ax1, bx1)
            iy1 = max(ay1, by1)
            ix2 = min(ax2, bx2)
            iy2 = min(ay2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            union = area_a + area_b - inter
            mat[i, j] = inter / union if union > 0.0 else 0.0
    return mat


class TwoStageByteTracker:
    """Self-contained ByteTrack-style two-stage (high/low score) IoU tracker using scipy Hungarian assignment."""

    def __init__(
        self, high_thresh: float = 0.30, low_thresh: float = 0.12, iou_thresh: float = 0.25, max_lost: int = 12
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost
        self._next_id = 1
        self._tracks: list[_Track] = []

    def _associate(
        self, track_indices: list[int], det_boxes: list[list[float]], det_cids: list[int]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not track_indices or not det_boxes:
            return [], list(track_indices), list(range(len(det_boxes)))

        sub_tracks = [self._tracks[i] for i in track_indices]
        ious = _iou_matrix(sub_tracks, det_boxes)
        # Disallow cross-class matching
        for ri, tr in enumerate(sub_tracks):
            for ci, cid in enumerate(det_cids):
                if tr.class_id != cid:
                    ious[ri, ci] = 0.0

        row_ind, col_ind = linear_sum_assignment(1.0 - ious)
        matched: list[tuple[int, int]] = []
        used_t: set[int] = set()
        used_d: set[int] = set()
        for r, c in zip(row_ind, col_ind, strict=True):
            if ious[r, c] >= self.iou_thresh:
                t_idx = track_indices[r]
                matched.append((t_idx, c))
                used_t.add(t_idx)
                used_d.add(c)

        unmatched_t = [i for i in track_indices if i not in used_t]
        unmatched_d = [j for j in range(len(det_boxes)) if j not in used_d]
        return matched, unmatched_t, unmatched_d

    def update(
        self, boxes: list[list[float]], confs: list[float], cids: list[int]
    ) -> list[tuple[list[float], float, int, int]]:
        """Update tracks with current frame detections and return (box, conf, cid, track_id) for kept boxes."""
        high_idx = [i for i, c in enumerate(confs) if c >= self.high_thresh]
        low_idx = [i for i, c in enumerate(confs) if self.low_thresh <= c < self.high_thresh]

        all_t_idx = list(range(len(self._tracks)))
        # Stage 1: match high-confidence detections
        m1, rem_t1, rem_high = self._associate(
            all_t_idx, [boxes[i] for i in high_idx], [cids[i] for i in high_idx]
        )
        outputs: list[tuple[list[float], float, int, int]] = []
        for t_idx, local_d in m1:
            d_idx = high_idx[local_d]
            self._tracks[t_idx].bbox = boxes[d_idx]
            self._tracks[t_idx].age_lost = 0
            outputs.append((boxes[d_idx], confs[d_idx], cids[d_idx], self._tracks[t_idx].track_id))

        # Stage 2: recover occluded tracks using low-confidence detections
        m2, rem_t2, _rem_low = self._associate(
            rem_t1, [boxes[i] for i in low_idx], [cids[i] for i in low_idx]
        )
        for t_idx, local_d in m2:
            d_idx = low_idx[local_d]
            self._tracks[t_idx].bbox = boxes[d_idx]
            self._tracks[t_idx].age_lost = 0
            outputs.append((boxes[d_idx], confs[d_idx], cids[d_idx], self._tracks[t_idx].track_id))

        for t_idx in rem_t2:
            self._tracks[t_idx].age_lost += 1

        # Spawn new tracks for unmatched high-confidence detections
        for local_d in rem_high:
            d_idx = high_idx[local_d]
            tid = self._next_id
            self._next_id += 1
            self._tracks.append(_Track(track_id=tid, class_id=cids[d_idx], bbox=boxes[d_idx]))
            outputs.append((boxes[d_idx], confs[d_idx], cids[d_idx], tid))

        self._tracks = [tr for tr in self._tracks if tr.age_lost <= self.max_lost]
        return outputs


def prepare_cone_video_clip(
    extra_cfg: dict[str, Any], fallback_images: list[Path]
) -> tuple[Path, str]:
    """Build or reuse a sequential driving video clip containing traffic cones."""
    trk_cfg = extra_cfg["tracking"]
    video_path = resolve_repo_path(trk_cfg["video_path"])
    if video_path.exists() and video_path.stat().st_size > 0:
        return video_path, "existing_asset"

    video_path.parent.mkdir(parents=True, exist_ok=True)
    target_frames = int(trk_cfg["target_frames"])
    fps = int(trk_cfg["fps"])

    try:
        traj_url = trk_cfg["roadwork_traj_images_url"]
        with RemoteZip(traj_url) as rz:
            names = [n for n in rz.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
            by_seq: dict[str, list[str]] = defaultdict(list)
            for n in names:
                stem = Path(n).stem
                seq_key = stem.rsplit("_", 1)[0] if "_" in stem else stem
                by_seq[seq_key].append(n)
            # Pick a continuous single-clip sequence (>= 30 frames) that visibly contains cones
            candidates = [
                (k, sorted(v))
                for k, v in sorted(by_seq.items())
                if len(v) >= min(30, target_frames)
            ]
            # Prefer boston/pittsburgh work-zone clips that match our cone-rich sequences
            candidates.sort(key=lambda kv: ("boston" not in kv[0], -len(kv[1]), kv[0]))
            detector = YOLO(str(resolve_weights_path(load_yaml("configs/train.yaml"))))
            chosen_seq: list[str] = []
            chosen_key = ""
            for seq_key, seq_members in candidates[:15]:
                mid_buf = np.frombuffer(rz.read(seq_members[len(seq_members) // 2]), dtype=np.uint8)
                mid_im = cv2.imdecode(mid_buf, cv2.IMREAD_COLOR)
                if mid_im is None:
                    continue
                pred = detector.predict(source=mid_im, imgsz=640, conf=0.35, verbose=False)[0]
                if pred.boxes is not None and any(int(c) == 0 for c in pred.boxes.cls.tolist()):
                    chosen_seq = seq_members[:target_frames]
                    chosen_key = seq_key
                    break

            if len(chosen_seq) >= 20:
                frames: list[np.ndarray] = []
                for member in chosen_seq:
                    buf = np.frombuffer(rz.read(member), dtype=np.uint8)
                    im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    if im is not None:
                        frames.append(cv2.resize(im, (960, 540)))
                if len(frames) >= 20:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (960, 540))
                    for fr in frames:
                        writer.write(fr)
                    writer.release()
                    return video_path, f"roadwork_dense_sequence:{chosen_key} ({len(frames)} frames)"
    except Exception:
        pass

    if not fallback_images:
        raise RuntimeError("No fallback cone image available to construct video clip.")
    base = cv2.imread(str(fallback_images[0]))
    if base is None:
        raise RuntimeError(f"Unable to read {fallback_images[0]}")
    base = cv2.resize(base, (960, 540))
    h, w = base.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (w, h))
    n_frames = min(45, target_frames)
    for i in range(n_frames):
        zoom = 1.0 + 0.25 * (i / max(1, n_frames - 1))
        cw, ch = int(w / zoom), int(h / zoom)
        x0 = (w - cw) // 2
        y0 = h - ch
        crop = cv2.resize(base[y0 : y0 + ch, x0 : x0 + cw], (w, h))
        writer.write(crop)
    writer.release()
    return video_path, f"synthetic_forward_approach_from_real_image ({n_frames} frames)"


def run_cone_tracking(
    extra_cfg_path: str | Path,
    distance_cfg_path: str | Path,
    train_cfg_path: str | Path,
    fallback_cone_images: list[Path],
) -> dict[str, Any]:
    """Track cones across video frames using two-stage ByteTrack-style matching + LK optical flow."""
    extra_cfg = load_yaml(extra_cfg_path)
    train_cfg = load_yaml(train_cfg_path)
    trk_cfg = extra_cfg["tracking"]

    video_path, clip_source = prepare_cone_video_clip(extra_cfg, fallback_cone_images)
    out_dir = resolve_repo_path(extra_cfg["output_dir"]) / "tracking"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_video = out_dir / "cone_tracking.mp4"

    weights = resolve_weights_path(train_cfg)
    model = YOLO(str(weights))
    est = FusedDistanceEstimator.from_yaml(distance_cfg_path)
    conf_th = float(train_cfg["inference"]["conf_threshold"])
    imgsz = int(train_cfg["imgsz"])
    tracker = TwoStageByteTracker(high_thresh=conf_th, low_thresh=0.12)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or float(trk_cfg["fps"])
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    prev_gray: np.ndarray | None = None
    prev_pts: np.ndarray | None = None
    track_history: dict[int, list[tuple[int, int]]] = defaultdict(list)
    frame_idx = 0
    unique_track_ids: set[int] = set()
    flow_displacements: list[float] = []
    keyframes: list[np.ndarray] = []

    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = model.predict(source=frame, imgsz=imgsz, conf=0.12, iou=0.5, verbose=False)[0]

        boxes: list[list[float]] = []
        confs: list[float] = []
        clss: list[int] = []
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            clss = [int(c) for c in res.boxes.cls.cpu().tolist()]

        tracked = tracker.update(boxes, confs, clss)
        dets: list[DetectionWithDistance] = []
        roi_mask = np.zeros_like(gray)
        track_labels: list[tuple[int, int, str]] = []

        for box, score, cid, tid in tracked:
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
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            if cname == "cone":
                roi_mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 255
            unique_track_ids.add(tid)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            track_history[tid].append((cx, cy))
            track_labels.append((x1, min(h - 8, y2 + 16), f"ID {tid}"))

        vis = draw_detections(frame, dets, show_header=f"ByteTrack + LK Optical Flow | F{frame_idx:03d}")

        for _tid, pts in track_history.items():
            if len(pts) >= 2:
                recent = pts[-15:]
                for k in range(1, len(recent)):
                    cv2.line(vis, recent[k - 1], recent[k], (0, 255, 255), 2)
        for tx, ty, ttxt in track_labels:
            cv2.putText(vis, ttxt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        if prev_gray is not None and prev_pts is not None and len(prev_pts) > 0:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None)
            if next_pts is not None and status is not None:
                good_new = next_pts[status == 1]
                good_old = prev_pts[status == 1]
                for new_pt, old_pt in zip(good_new, good_old, strict=True):
                    nx, ny = new_pt.ravel()
                    ox, oy = old_pt.ravel()
                    flow_displacements.append(float(np.hypot(nx - ox, ny - oy)))
                    cv2.arrowedLine(
                        vis, (int(ox), int(oy)), (int(nx), int(ny)), (255, 0, 255), 2, tipLength=0.35
                    )

        if np.any(roi_mask > 0):
            prev_pts = cv2.goodFeaturesToTrack(
                gray,
                mask=roi_mask,
                maxCorners=int(trk_cfg["lk_max_corners"]) * 5,
                qualityLevel=float(trk_cfg["lk_quality_level"]),
                minDistance=int(trk_cfg["lk_min_distance"]),
            )
        else:
            prev_pts = None
        prev_gray = gray

        writer.write(vis)
        if frame_idx in {0, 10, 20, 30}:
            keyframes.append(cv2.resize(vis, (480, 270)))
        frame_idx += 1

    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t0

    if keyframes:
        strip = np.hstack(keyframes[:4])
        cv2.imwrite(str(out_dir / "tracking_keyframes.png"), strip)

    summary = {
        "clip_source": clip_source,
        "input_video": str(video_path),
        "output_video": str(out_video),
        "frames_processed": frame_idx,
        "unique_track_ids": len(unique_track_ids),
        "mean_lk_flow_px": round(float(np.mean(flow_displacements)), 3) if flow_displacements else 0.0,
        "processing_fps": round(frame_idx / max(1e-6, elapsed), 2),
    }
    (out_dir / "tracking_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
