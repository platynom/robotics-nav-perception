# Robotics Navigation Perception: Object Detection, Geometric Distance Estimation & Edge Optimization

Author: Tanmaya Kumar

## Results at a glance

- **Test mAP50 / mAP50–95** — YOLO11s 0.7314 / 0.5347. YOLO11n 0.6328 / 0.4216. YOLO11n ran on Intel Core i7-10750H and YOLO11s on NVIDIA L4.
- **Distance error** — See the [Argoverse 2 matched-detection depth check](#distance-validation-argoverse-2).
- **Best CPU throughput** — 43.83 FPS, YOLO11n OpenVINO INT8 on Intel Core i7-10750H. This figure is for the YOLO11n CPU/edge model, not the default YOLO11s; YOLO11s CPU results are in the [YOLO11s table](#yolo11s-upgrade).
- **YOLO11s on Tesla T4** — 482.80 FPS TensorRT INT8 and 320.32 FPS TensorRT FP16. [T4 benchmark](results/benchmark/yolo11s_t4.json)
- **Best recorded GPU throughput** — 1110.10 FPS, YOLO11s TensorRT INT8 on NVIDIA L4.
- **Demo** — Place the [YOLO11s checkpoint](https://drive.google.com/file/d/1se6Ns0IblSpq_tBOYmeP0ZT5XuH0uHMl/view) at `weights/yolo11s_best.pt`, then run `make infer`. Use `make infer MODEL=yolo11n` for the bundled CPU/edge checkpoint.

## Quick start

```bash
git clone https://github.com/platynom/robotics-nav-perception.git
cd robotics-nav-perception
make setup                # install dependencies from requirements.txt
make infer MODEL=yolo11n  # bundled YOLO11n checkpoint, no download needed
make infer                # default YOLO11s; needs weights/yolo11s_best.pt from the link above
```

Annotated images and detection JSON are written to `results/infer/`. Full reproduction commands are in [section 8](#8-reproduction-commands).

![YOLO11s detects cones and barriers in a ROADWork frame](assets/demo/sample_road_yolo11s.jpg)

This ROADWork demo uses assumed intrinsics (f = 763 px at the reference resolution). Its distance estimates are illustrative.

![ROADWork cone tracking keyframes](results/extra_credit/tracking/tracking_keyframes.png)

[Watch the ROADWork tracking clip](results/extra_credit/tracking/cone_tracking.mp4).

## Design decisions

- **YOLO11** supports a single-stage detector with checkpoint sizes suited to two deployment targets. YOLO11s is the accuracy-oriented default and YOLO11n is the faster CPU/edge option.
- **Pinhole height estimation** gives a geometric distance from a monocular image and a class height. The ground-plane estimate provides a second cue for objects in contact with the road.
- **INT8 per target** uses separate calibration and evaluation for OpenVINO on CPU and TensorRT on GPU. Check validation accuracy alongside throughput before selecting a deployment format.

---

## 1. Repository Architecture

```text
robotics-nav-perception/
├── configs/                 # All paths, thresholds, camera intrinsics, and hyperparameters (YAML only)
│   ├── dataset.yaml         # Class map, data sources, filtering, stratified 80/10/10 split
│   ├── train.yaml           # Two-stage freeze/unfreeze + balanced continuation schedule, road augmentations
│   ├── distance.yaml        # BDD100K intrinsics, extrinsics, cited object heights, fusion & sensitivity
│   ├── optimize.yaml        # 640px batch=1 benchmark settings, 300-image INT8 calibration, pruning config
│   └── extra_credit.yaml    # BEV metric grid, ByteTrack+LK tracking, stereo epipolar parameters
├── src/
│   ├── config.py            # Repository-relative YAML loader
│   ├── data/                # BDD100K schema audit, ROADWork/COCO/BDD100K ETL, label verification
│   ├── models/              # Two-stage YOLO11 trainer, single-use test evaluator, `Class, X.Xm` inferencer
│   ├── distance/            # Pinhole + Ground-Plane + Inverse-Variance Fused estimator & sensitivity table
│   ├── optimize/            # ONNX/OpenVINO INT8 quantization, torch-pruning + fine-tune, 300-run benchmarker
│   └── viz/                 # Annotation renderer, BEV homography, ByteTrack+LK optical flow, epipolar plot
├── scripts/                 # CLI entrypoints wired to Makefile targets
├── tests/                   # 38 unit tests (distance, phone validation, label schema, BEV)
├── docs/epipolar_geometry.md# Stereo epipolar geometry & Z = f*B/d derivation
├── assets/                  # Sample road image & 40-frame ROADWork sequence for out-of-the-box demos
├── weights/yolo11n_best.pt  # Final trained YOLO11n weights (5.185 MiB)
└── results/                 # Reproducible outputs, audit grids, eval plots, sensitivity & benchmark tables
```

---

## 2. Dataset Rationale & BDD100K Schema Audit

See [dataset sources and frame IDs](docs/DATA_SOURCES.md) and the [local figure reproduction script](scripts/reproduce_figures.py).

### BDD100K Label Schema Gap
Programmatic auditing of `dgural/bdd100k` (`samples.json`, 10,000 validation frames — see [`results/label_check/bdd100k_schema_audit.json`](results/label_check/bdd100k_schema_audit.json)) confirmed **13 unique labels**: `car` (102,837), `traffic sign` (34,724), `traffic light` (26,884), `pedestrian` (13,425), `truck` (4,243), `bus` (1,660), `bicycle` (1,039), `rider` (658), `motorcycle` (460), `other vehicle` (85), `train` (15), `trailer` (2), and `other person` (1).

- **`cone`: 0** instances
- **`barrier`: 0** instances
- **`stop_sign`: 0** instances (regulatory signs are collapsed into generic `traffic sign`)

The audited BDD100K label schema lacks these three target classes. We selected **260 frames without a generic traffic-sign annotation** from **1,789 eligible frames** for the hard-negative split. This filter uses the published labels. [Schema audit](results/label_check/bdd100k_schema_audit.json)

### Source Comparison
| Source | Target Classes | License | Access & Format | Decision |
| --- | --- | --- | --- | --- |
| **CMU ROADWork (ICCV 2025)** | `Cone` (20,254), `Barrier` (4,137) | [Project dataset terms](https://www.cs.cmu.edu/~roadwork/) | Ungated HF + COCO JSON + sequence IDs | **Selected** (`cone`, `barrier`; native tight 2D boxes) |
| **COCO 2017** | `stop sign` (cat_id 13) | [CC BY 4.0 annotations and separate image terms](https://cocodataset.org/dataset/termsofuse.htm) | Ungated official URL + COCO JSON | **Selected** (`stop_sign`) |
| **BDD100K (`dgural/bdd100k`)** | 0 target classes | [BDD100K data license](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst) | Ungated 1280x720 dashcam frames | **Selected** for hard negatives (excluding `traffic sign`) |
| Open Images V7 | `Stop sign` only | CC-BY 4.0 | Boxable CSV lacks `cone` and `barrier` | Rejected for `cone`/`barrier` |
| Roboflow Universe | Mixed roadwork | Varies | Auth/API key required; mixed label quality | Rejected (auth barrier + inconsistent labels) |
| nuScenes | `traffic_cone`, `barrier` | Non-commercial | Account-gated; 3D-to-2D projected boxes | Rejected (auth barrier + looser projected 2D boxes) |

### Deduplication & Sequence-Grouped 80/10/10 Split
All candidate images were filtered (`bbox >= 12x12 px`, `area >= 144 px^2`), deduplicated using **SHA-256** + **64-bit perceptual dHash (Hamming <= 4)** (`10` near-duplicates removed), and split `80/10/10` grouped by ROADWork video sequence ID to keep frames from each ROADWork video sequence together. [Split audit](results/label_check/dataset_audit.json)

| Split | Total Images | Labeled Images | Hard Negatives (BDD100K) | `cone` | `barrier` | `stop_sign` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 2,440 | 2,232 | 208 | 2,996 | 971 | 1,403 |
| `val` | 305 | 279 | 26 | 378 | 156 | 176 |
| `test` | 305 | 279 | 26 | 341 | 194 | 164 |
| **Total** | **3,050** | **2,790** | **260** | **3,715** | **1,321** | **1,743** |

Zero empty label files, zero corrupt label files, and zero corrupt images. Random 25-sample visual inspection grids:

| Cones (`25` samples) | Barriers (`25` samples) |
| :---: | :---: |
| ![Cone overlays](results/label_check/grid_cone.png) | ![Barrier overlays](results/label_check/grid_barrier.png) |

Stop-sign overlay grid: the COCO train2017 frames are listed in the [frame inventory](docs/DATA_SOURCES.md#dataset-sources-and-local-figure-reproduction). Reproduce with `python scripts/reproduce_figures.py --dataset data/processed/yolo_dataset --figure results/label_check/grid_stop_sign.png`.

---

## 3. Detection Method & Results

### Two-Stage Transfer Learning (+ Class-Balanced Continuation)
Starting from COCO-pretrained **YOLO11n** (`2.59M` params, `6.4 GFLOPs`), we trained with road-appropriate augmentations (`flipud=0.0` so road objects are never inverted, `fliplr=0.5`, mild `degrees=5.0`, HSV lighting shifts, and `mosaic=0.8` closed in final epochs):
1. **Stage 1 (Frozen Backbone, 4 epochs)**: `freeze=10` (backbone layers 0–9 frozen), `AdamW`, `lr0=0.005`, cosine schedule.
2. **Stage 2 (Unfrozen Fine-Tuning, 8 epochs)**: `freeze=0`, `lr0=0.001`, early stopping (`patience=4`).
3. **Stage 3 (Class-Balanced Continuation, 6 epochs)**: Attempt 1 reached `val mAP50=0.5882` overall (`cone=0.5975`, `stop_sign=0.8815`), with `barrier=0.2856` just below the `0.30` per-class gate due to limited barrier coverage (`454/2,440` images contained barriers). Repeating barrier-containing training images 2× in `train_balanced.txt` (leaving `val` and `test` untouched) raised `barrier` past the gate.

*(Note: Training used `512px` on CPU (`Intel i7-10750H`, 6 threads, RAM cache) due to Windows Smart App Control blocking `torch==2.0.1+cu117` under NVIDIA Driver 517.00; all validation, single-use test evaluation, inference, and benchmarks were run at `640x640`.)*

### Validation & Single-Use Test Metrics (`640x640`)
| Split / Stage | Overall mAP50 | Overall mAP50-95 | Precision | Recall | `cone` AP50 | `barrier` AP50 | `stop_sign` AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Val (Stage 1+2) | 0.5882 | 0.3818 | 0.6707 | 0.5615 | 0.5975 | 0.2856 | 0.8815 |
| Val (Final +Balanced) | **0.6022** | **0.3904** | 0.7124 | 0.5704 | **0.6160** | **0.3093** | **0.8812** |
| **Test (Single-Use Eval)** | **0.6328** | **0.4216** | 0.6695 | 0.6112 | **0.6335** | **0.3418** | **0.9232** |

### Failure-Case Analysis
On the `test` split (`conf >= 0.25`, `IoU >= 0.50`), there were `176` false positives, `280` false negatives, and only `2` cross-class confusions (`barrier->cone`). [`Failure analysis`](results/eval/failure_analysis.md)

![Test Failure Grid](results/eval/failure_grid.png)

### YOLO11s upgrade

| Model | Val mAP50 / mAP50–95 | Test mAP50 / mAP50–95 | OpenVINO INT8 FPS (i7-10750H) | TRT FP16 FPS (Tesla T4) | TRT INT8 FPS (Tesla T4) | TRT INT8 FPS (NVIDIA L4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11n | 0.6022 / 0.3904 | 0.6328 / 0.4216 | 43.83 | 530.59 | 614.85 | — |
| YOLO11s | 0.6927 / 0.5131 | 0.7314 / 0.5347 | 20.07 | 320.32 | 482.80 | 1110.10 |

Accuracy columns report the original PyTorch checkpoint metrics. The INT8 benchmarks used batch 1 at 640 × 640 with 50 warm-up passes and 300 timed passes. Compare FPS within each GPU column.

#### Per-class checkpoint accuracy

| Split | Class | YOLO11n AP50 / AP50–95 | YOLO11s AP50 / AP50–95 |
| --- | --- | ---: | ---: |
| val | cone | 0.6160 / 0.3405 | 0.7288 / 0.4370 |
| val | barrier | 0.3093 / 0.1487 | 0.4376 / 0.2820 |
| val | stop sign | 0.8812 / 0.6819 | 0.9115 / 0.8205 |
| test | cone | 0.6335 / 0.3474 | 0.7825 / 0.4677 |
| test | barrier | 0.3418 / 0.1759 | 0.4724 / 0.2902 |
| test | stop sign | 0.9232 / 0.7415 | 0.9406 / 0.8484 |

The frozen YOLO11s checkpoint was evaluated on CPU for the per-class report. [CPU metrics](results/eval/yolo11s_cpu_metrics.json)

Barrier AP50 is lowest for both models, and the documented YOLO11n failures include merged or split boxes along interlocking segments, missed slender rails, and missed distant barriers under about 15 px at 640 px input. [Failure analysis](results/eval/failure_analysis.md)

YOLO11s cleared the 0.410 validation mAP50–95 threshold and ran one test evaluation. After INT8 calibration, validation mAP50 / mAP50–95 was 0.6828 / 0.4975 with TensorRT and 0.6160 / 0.4011 with OpenVINO. [L4 run summary](results/benchmark/yolo11s_l4_summary.json) · [Tesla T4 benchmark](results/benchmark/yolo11s_t4.json)

On the T4, TensorRT INT8 validation mAP50 / mAP50–95 was 0.6841 / 0.4959 after calibration. Tesla T4, driver 580.82.07, driver CUDA 13.0, PyTorch CUDA 13.0.

Set `YOLO11S_WEIGHTS` to use a checkpoint from a different local path. The [YOLO11s checkpoint](https://drive.google.com/file/d/1se6Ns0IblSpq_tBOYmeP0ZT5XuH0uHMl/view) has SHA-256 `4bde1c1645381138e41b58cb17a955f12f02dcec2e81cf8ce4d3754605db0303`.

---

## 4. Geometric Distance Estimation

### Unified Two-Model Geometry (`src/distance/estimator.py`)
1. **Pinhole Size Model**:
   $$Z_{\text{pin}} = \frac{f_y \cdot H_{\text{real}}}{h_{\text{px}}}$$
   with per-class physical heights in [`configs/distance.yaml`](configs/distance.yaml):
   - `cone`: **`0.71 m`** — 28-in standard highway cone (FHWA MUTCD 11th Ed., Section 6K.02)
   - `barrier`: **`0.81 m`** — 32-in New Jersey / F-shape barrier (AASHTO Roadside Design Guide / FHWA MUTCD)
   - `stop_sign`: **`0.762 m`** — 30-in octagonal stop sign face (FHWA MUTCD Section 2B.03 Table 2B-1; elevated ~2.13 m on a post)

2. **Ground-Plane Projection Model**:
   $$Z_{\text{gp}} = \frac{h_c}{\tan\!\left(\theta + \arctan\!\left(\frac{v_{\text{bottom}} - c_y}{f_y}\right)\right)}$$
   with nominal sedan dashcam mount $h_c = 1.25\,\text{m}$ and downward pitch $\theta = 0.035\,\text{rad}$ ($\approx 2.0^\circ$), guarded near the horizon ($\alpha \le 0.01\,\text{rad}$).

3. **Fusion & Truncation Policy**:
   - **Ground-contact classes (`cone`, `barrier`)**: When not bottom-clipped and valid, if top/left/right truncated (`margin <= 4 px`), use **ground-plane alone** (`ground_plane_truncated`). Otherwise fuse via analytical pixel-uncertainty inverse-variance weighting (`fused_inverse_variance`) where $\sigma_{\text{pin}} \propto Z_{\text{pin}}/h_{\text{px}}$ and $\sigma_{\text{gp}} \propto (Z_{\text{gp}}^2 + h_c^2)/(h_c f_y)$.
   - **Elevated signs (`stop_sign`)**: Because stop signs sit ~2.13 m above the road, `v_bottom` is not on $Y=0$; `pinhole_elevated` is used (falling back to horizontal pinhole width $f_x W_{\text{real}}/w_{\text{px}}$ if vertically clipped).

### BDD100K Camera Intrinsics Estimation
BDD100K does not publish camera intrinsics; frames are `1280x720` crowdsourced Nexar dashcam videos (~80° horizontal FOV). Solving $f_x = f_y = 1280 / (2 \tan 40^\circ) \approx 763\text{ px}$ with principal point $(640, 360)$ approximates the BDD100K camera. The ROADWork and COCO examples reuse this assumed focal length, scaled from the reference image size. Their distance and BEV annotations are illustrative because the source cameras lack matching calibration.

> **Ground-Truth Depth Note**: **No ground-truth metric depth** exists in BDD100K, ROADWork, or COCO. The projection equations were checked on synthetic boxes (`24/24` tests in [`tests/test_distance.py`](tests/test_distance.py): `< 0.5%` pinhole error, `< 0.5%` ground-plane error and `< 2%` fused error in the projection tests). The perturbation table shows sensitivity under the listed assumptions.

## Distance accuracy

No phone-check photos were available. The table perturbs one input at a time in the pinhole model `Z = fH/h`, where `h` is the bounding-box height. Percentage errors apply at any nominal distance under these assumptions.

| Input error | Relative distance error | Error at 2 m | Error at 4 m | Error at 6 m |
| --- | ---: | ---: | ---: | ---: |
| Box height −10% | +11.11% | +0.22 m | +0.44 m | +0.67 m |
| Box height −5% | +5.26% | +0.11 m | +0.21 m | +0.32 m |
| Box height +5% | -4.76% | -0.10 m | -0.19 m | -0.29 m |
| Box height +10% | -9.09% | -0.18 m | -0.36 m | -0.55 m |
| Focal length −10% | -10.00% | -0.20 m | -0.40 m | -0.60 m |
| Focal length +10% | +10.00% | +0.20 m | +0.40 m | +0.60 m |

Loose boxes bias pinhole distances low and tight or clipped boxes bias them high. Pitch errors shift the projected ground intersection, especially near the horizon. The assumed focal length (763 px at the reference resolution) scales pinhole distances directly; actual camera calibration is required for measured accuracy.

### Distance validation (Argoverse 2)

The primary cone result uses the original five-log sample and IoU ≥ 0.50. The second check uses the follow-up sample and reports IoU ≥ 0.30 because projected cuboids can be loose. Both checks used frozen YOLO11s on CPU. The CSVs retain the 0.50 comparisons.

| Cone distance check | IoU | Matches | MAE (m) | Bias (m) | Bias (%) | Median abs. error (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | 0.50 | 1,367 | 4.72 | −4.72 | −22.33 | 22.57 |
| Second check | 0.30 | 27 | 2.36 | −2.36 | −12.74 | 12.22 |

Reference depth is the camera-frame z of the LiDAR-supported cuboid center. We project cuboids with the log calibration, clip to the image and keep boxes at least 20 px tall. Pairing uses the nearest camera frame within 25 ms and interpolated ego poses. Errors are conditional on matches, and each track may contribute several observations. Bias is mean estimated minus reference depth. The fixed 0.71 m cone height prior is the likely cause of the cone distance bias. All validated classes underestimate distance (cone about −13% to −22%, stop sign −9%), which is consistent with the class height priors being too small; the priors were not tuned on validation data. [Primary results](results/distance_validation/av2_summary.json) · [Follow-up counts](results/distance_validation/av2_focus_summary.json) · [Matches at both gates](results/distance_validation/av2_focus_matches.csv) · [Argoverse 2 Sensor](https://argoverse.github.io/user-guide/datasets/sensor.html)

**Barrier.** Validation unavailable due to class mismatch (barrel ≠ barrier).

**Stop sign.** The IoU check produced zero matches because the detector boxes cover the sign face and the projected AV2 cuboid includes the pole. For the containment check, a detection qualifies when at least 80% of its area lies inside a projected GT box with yaw within ±60° toward the camera axis. If several GT boxes qualify, we choose the nearest box center. [IoU diagnostic](results/distance_validation/av2_stop_sign_diagnostic.json)

On one log, 56 matches came from one sign tracked across 56 frames; this result is indicative only. MAE was 3.15 m, median absolute percentage error was 9.52%, and signed bias was -3.13 m (-9.06%). [Containment results](results/distance_validation/av2_stop_sign_containment.json)

![Estimated versus reference depth in the primary AV2 check](results/distance_validation/av2_scatter.png)

### Phone-photo validation protocol

1. Mount the phone on level ground. Keep the same lens, zoom, orientation and resolution used for calibration. Fill in the camera matrix, the lens height in meters and the downward pitch in radians in a copy of [`configs/camera_phone_template.yaml`](configs/camera_phone_template.yaml).
2. Use a cone and a barrier of the dimensions in `configs/distance.yaml`, or update that geometry file with your objects' measured dimensions. Put one target at a time straight ahead on flat ground. Measure the horizontal distance from the point below the lens to the target base and capture each target at 2, 4 and 6 m.
3. Keep the targets fully in frame. Save the six photos as `cone_2.jpg`, `cone_4.jpg`, `cone_6.jpg`, `barrier_2.jpg`, `barrier_4.jpg`, and `barrier_6.jpg`.
4. From the repository root, run:

```bash
python scripts/validate_distance.py path/to/photos path/to/camera_phone.yaml
```

The tool uses the highest-confidence detection of the class named in each photo. It reports mean absolute error (MAE), median absolute percentage error, and the number of photos each estimator could score. Ground-plane readings require a visible ground contact point. Phone-photo error is UNAVAILABLE until the six measured images are collected.

### Sensitivity Table Excerpt (`±10%` Focal Length & `±5 px` Box Error at 1280x720)
Full 75-row table: [`results/distance/sensitivity_table.md`](results/distance/sensitivity_table.md).

| Class | True $Z$ (m) | Nominal Fused | `focal -10%` | `focal +10%` | `bbox -5 px` | `bbox +5 px` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cone` | 5.0 | 5.02 m (+0.40%) | 4.56 m (-8.86%) | 5.47 m (+9.45%) | 5.19 m (+3.85%) | 4.86 m (-2.89%) |
| `cone` | 20.0 | 20.01 m (+0.06%) | 18.67 m (-6.67%) | 21.18 m (+5.91%) | 22.93 m (+14.63%) | 17.62 m (-11.89%) |
| `barrier` | 10.0 | 10.02 m (+0.19%) | 9.16 m (-8.35%) | 10.83 m (+8.32%) | 10.70 m (+6.97%) | 9.41 m (-5.90%) |
| `stop_sign` | 10.0 | 10.00 m (+0.00%) | 9.00 m (-10.00%) | 11.00 m (+10.00%) | 10.94 m (+9.41%) | 9.21 m (-7.92%) |

### Sample Distance Annotations (`results/distance/`)
| Multi-Cone Scene | Truncated Barrier + Cone |
| :---: | :---: |
| ![Cone distances](results/distance/rw_boston_2bdb5a72602342a5991b402beb8b7ab4_000000_23160_annotated.jpg) | ![Barrier distances](results/distance/rw_boston_2d8e13b1a8304d8395dcf6479ca61814_000006_00600_annotated.jpg) |

Stop-sign distance overlay uses COCO train2017 frame `000000009091.jpg`. Reproduce with `python scripts/reproduce_figures.py --dataset data/processed/yolo_dataset --figure results/distance/coco_train2017_000000009091_annotated.jpg`.

---

## 5. Edge Optimization & Benchmarks

**Deployment recommendation.** Use **OpenVINO FP32 for CPU** (29.5 FPS on Intel Core i7-10750H). Use **TensorRT FP16 as the GPU deployment target**. The GPU column reports forward-pass throughput on the NVIDIA Tesla T4 with driver 580.82.07 and CUDA 13.0.

Protocol: **`640x640`**, **`batch=1`**, **`50` warm-up runs**, **`300` timed runs** on each device. The CPU was an Intel Core i7-10750H (6 cores, 12 threads). Static INT8 quantizations (ONNX QDQ & OpenVINO NNCF) were calibrated on **300 real validation images**.

| Variant | Status | CPU size (MiB) | mAP50-95 | mAP50 | ΔmAP50-95 | CPU Mean / p95 (ms) | Intel i7-10750H CPU FPS | NVIDIA Tesla T4 GPU FPS | Flag | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **YOLO11n PyTorch FP32** | OK | 5.185 | 0.3904 | 0.6022 | +0.0000 | 101.674 / 124.030 | 9.84 | 91.67 | OK | Baseline |
| **YOLO11n ONNX FP32** | OK | 9.930 | 0.3916 | 0.5996 | +0.0012 | 60.612 / 66.587 | 16.50 | 228.89 | OK | ONNX Runtime CPU and CUDA providers |
| **YOLO11n ONNX INT8 (Static)** | OK | 4.013 | 0.3779 | 0.5843 | -0.0125 | 77.227 / 83.402 | 12.95 | — | OK | QDQ MinMax, 300 val imgs (`Detect` head FP32) |
| **YOLO11n OpenVINO FP32** | OK | 10.252 | 0.3916 | 0.5996 | +0.0012 | 33.858 / 45.785 | 29.54 | — | OK | About 3.0× the PyTorch FP32 CPU throughput |
| **YOLO11n OpenVINO INT8** | OK | 3.262 | 0.3456 | 0.5646 | -0.0448 | 22.817 / 31.474 | 43.83 | — | **DROP > 2 mAP** | NNCF MIXED, 300 val imgs (**4.45x speedup**) |
| **YOLO11n Pruned + FT** | OK | 4.296 | 0.3509 | 0.5486 | -0.0395 | 84.760 / 100.542 | 11.80 | — | **DROP > 2 mAP** | -18.35% params (`5.35` vs `6.38` GFLOPs) |
| **YOLO11s PyTorch FP32 (Ref)** | OK | 18.419 | — | — | — | 205.857 / 240.321 | 4.86 | — | OK | Backbone speed/size ref (not fine-tuned) |
| YOLO11n PyTorch FP16 | OK | — | — | — | — | — | — | 73.66 | OK | Colab GPU |
| YOLO11n TensorRT FP16 | OK | — | — | — | — | — | — | 530.59 | OK | Colab GPU |
| YOLO11n TensorRT INT8 | OK | — | 0.3744 | 0.5907 | -0.0160 | — | — | 614.85 | OK | Calibrated on 300 validation images, scored on all 305 |

GPU measurements used **NVIDIA Tesla T4** in Google Colab with driver `580.82.07`, driver-reported CUDA `13.0`, and PyTorch CUDA `13.0`. TensorRT INT8 validation mAP50/mAP50–95 was 0.5907/0.3744 after calibration on 300 validation images. [Colab notebook](notebooks/gpu_benchmark_colab.ipynb) · [GPU benchmark JSON](results/benchmark/gpu_benchmark.json)

At batch 1, kernel launch and synchronization overhead can outweigh Tensor Core gains for this small model, which may explain the lower PyTorch FP16 throughput on the T4, and CPU NMS was outside the timed forward pass. [PyTorch profiling guide](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_profiling_torch_compile.html#launch-overhead)

OpenVINO FP32 ran at **29.54 FPS**, about **3.0×** the PyTorch FP32 CPU baseline, with validation mAP50 of 0.5996 versus 0.6022 and mAP50–95 of 0.3916 versus 0.3904. OpenVINO INT8 traded 4.48 mAP50–95 percentage points against the PyTorch FP32 baseline for higher CPU throughput. ONNX static INT8 ran at **12.95 FPS** versus **16.50 FPS** for ONNX FP32 on this CPU. Quantize/dequantize overhead at precision boundaries and the i7-10750H's lack of VNNI are plausible contributors. The benchmark measured aggregate latency. [ONNX Runtime quantization notes](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#why-am-i-not-seeing-performance-improvements) · [Intel CPU specifications](https://www.intel.com/content/www/us/en/products/sku/201837/intel-core-i710750h-processor-12m-cache-up-to-5-00-ghz/specifications.html)

### YOLO11n validation accuracy versus speed

| Backend | Val mAP50 | Val mAP50–95 | Intel i7-10750H FPS | NVIDIA Tesla T4 FPS |
| --- | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 0.602 | 0.390 | 9.84 | 91.67 |
| TensorRT INT8 | 0.5907 | 0.3744 | — | 614.85 |
| OpenVINO INT8 | 0.5646 | 0.3456 | 43.83 | — |

TensorRT INT8 on the T4 ran at **6.71×** PyTorch FP32 throughput with **-1.60 mAP50–95 points**. OpenVINO INT8 on the CPU ran at **4.45×** PyTorch FP32 throughput with **-4.48 mAP50–95 points**.

| Latency & FPS | Accuracy vs. Speed Pareto |
| :---: | :---: |
| ![Throughput comparison](results/benchmark/latency_fps_comparison.png) | ![Pareto plot](results/benchmark/pareto_map_vs_fps.png) |

### Before vs. After Optimization Samples (`results/benchmark/before_after/`)
| Roadwork Cones & Barrier |
| :---: |
| ![Before/after roadwork](results/benchmark/before_after/compare_06_rw_boston_10cb4a5e9c0740c8a6ff092bae0d4873_000000_11670.jpg) |

Optimization panels use COCO train2017 frame `000000005669.jpg`. Reproduce with `python scripts/reproduce_figures.py --dataset data/processed/yolo_dataset --figure results/benchmark/before_after/compare_00_coco_train2017_000000005669.jpg --onnx-int8 results/benchmark/models/yolo11n_int8.onnx --openvino-int8 results/benchmark/models/yolo11n_best_int8_openvino_model --pruned results/benchmark/models/yolo11n_pruned.pt`.

---

## 6. Extra Credit

1. **Bird’s-eye-view homography (`src/viz/bev.py`).** The implementation consistency check on 15 objects gave **`0.000000%` mean difference** between the homography and `GroundPlaneEstimator`, which share the same flat-ground geometry. The difference from the fused estimator was **`2.55%`**. This consistency check measures agreement between estimators that share the same ground-plane assumption. [BEV consistency check](results/extra_credit/bev/bev_crosscheck.md)
2. **Cone Tracking (`src/viz/tracking.py`)**: Two-stage ByteTrack-style Hungarian association + sparse Lucas-Kanade optical flow (`cv2.calcOpticalFlowPyrLK`) on a 40-frame continuous Boston ROADWork sequence ([`assets/cone_sequence.mp4`](assets/cone_sequence.mp4) -> [`results/extra_credit/tracking/cone_tracking.mp4`](results/extra_credit/tracking/cone_tracking.mp4)): `63` track IDs, `25.31 px` mean flow displacement, `9.52 FPS`.
3. **Epipolar Geometry Derivation ([`docs/epipolar_geometry.md`](docs/epipolar_geometry.md))**: Full LaTeX derivation of $E = [\mathbf{t}]_\times R$, $F = K_R^{-T} E K_L^{-1}$, rectification, $Z = fB/d$, and quadratic stereo depth error $\sigma_Z \approx \frac{Z^2}{fB}\sigma_d$.

| BEV Consistency Check | ByteTrack + LK Optical Flow | Stereo Epipolar Diagram |
| :---: | :---: | :---: |
| ![BEV](results/extra_credit/bev/bev_00_rw_boston_2bdb5a72602342a5991b402beb8b7ab4_000000_23160.jpg) | ![Tracking](results/extra_credit/tracking/tracking_keyframes.png) | ![Epipolar](results/extra_credit/epipolar_diagram.png) |

---

## 7. Honest Limitations
- **No ground-truth metric depth** in BDD100K, ROADWork, or COCO; synthetic tests check the geometry, and the sensitivity table shows how errors change under the listed assumptions.
- **Monocular scale & flat-ground assumptions**: Non-standard cone heights (e.g., 18-in vs 28-in cones or 42-in tubular markers), steep road grades, or vehicle pitch oscillations directly bias $Z_{\text{pin}}$ and $Z_{\text{gp}}$.
- **Mixed-source camera calibration.** ROADWork and COCO annotations reuse assumed BDD100K intrinsics (f = 763 px at the reference resolution). Their distances are illustrative.
- **Cross-dataset annotation gap**: ROADWork frames occasionally contain unannotated distant stop signs because ROADWork only labels work-zone categories.
- **GPU/TensorRT unavailable on the local host.** The GTX 1650 Ti driver exposes CUDA `11.7`, and Windows Smart App Control blocked the tested CUDA PyTorch DLLs. GPU results require the separate Colab benchmark.

---

## 8. Reproduction Commands

The demo uses the ROADWork frame shown above. These archived YOLO11n estimates use the assumed BDD100K focal length (f = 763 px at the reference resolution).

| Detection | Estimated distance |
| --- | ---: |
| Cone | 6.47 m |
| Barrier | 7.24 m |
| Barrier | 13.97 m |

[Separate generated roadwork image](assets/synthetic/sample_road.jpg) — synthetic, illustration only, distances not meaningful.

```bash
git clone https://github.com/platynom/robotics-nav-perception.git
cd robotics-nav-perception
make setup      # Install dependencies from requirements.txt
make data       # Audit BDD100K, download ROADWork + COCO + BDD100K hard negatives, split & verify
make train      # Two-stage + balanced continuation YOLO11n training
make eval       # Single-use test evaluation & failure-case analysis
make infer      # Run YOLO11s with the downloaded checkpoint -> results/infer/
make infer MODEL=yolo11n  # Run the bundled CPU/edge checkpoint
make benchmark  # Export ONNX/OpenVINO INT8, prune + fine-tune, run 300-run benchmarks & plots
make extra      # Run BEV homography, cone tracking, and epipolar figure generation
make test       # Run the pytest suite
make lint       # Run ruff check .
```

---

## Contact

- **Name:** Tanmaya Kumar
- **Phone:** 9886452827
- **Email:** tanmayk311@gmail.com
