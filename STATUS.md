Done: Phases 0-1 complete (scaffold/env + verified 3,050-image YOLO dataset across cone/barrier/stop_sign + BDD100K hard negatives).
In Progress: Starting Phase 2 two-stage transfer learning (YOLO11n on CPU).
Failed/Cut: CUDA unavailable on GTX 1650 Ti (Driver 517.00 + Windows Smart App Control blocks `torch==2.0.1+cu117`); `lap` replaced by SciPy Hungarian assignment.
Blockers: None.
Next Step: Wait for autonomous completion of Phases 2-6.

# Project Status

## Hardware Profile
| Component | Specification |
| --- | --- |
| OS | Windows 10 (AMD64) |
| CPU | Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz (6C/12T) |
| RAM | 23.91 GB |
| Disk (`C:`) | 18.29 GB free / 475.64 GB total (after dataset curation) |
| GPU (Hardware) | NVIDIA GeForce GTX 1650 Ti (4096 MiB, Driver 517.00, max CUDA 11.7) |
| PyTorch Runtime | `torch==2.11.0+cpu`, `cuda_available=False` (CPU-only execution mode) |
| Edge Runtimes | `onnxruntime==1.19.2` (`CPUExecutionProvider`), `openvino==2024.6.0` (`CPU`), `nncf==2.14.1` |

## Phase Tracker
| Phase | Status | Gate Result | Notes |
| --- | --- | --- | --- |
| Phase 0: Scaffold | DONE | PASS | `pip install`, imports, `detect_hardware.py`, `ruff`, and 37 unit tests pass |
| Phase 1: Dataset | DONE | PASS | BDD100K gap confirmed; 2,996/971/1,403 train instances; 0 corrupt/empty labels; 75 overlays visually verified |
| Phase 2: Training | IN PROGRESS | PENDING | Running YOLO11n Stage 1 (6 frozen) + Stage 2 (16 unfrozen, early stopping) on CPU |
| Phase 3: Distance | PENDING | PENDING | Synthetic unit tests passing (`<0.5%` pinhole, `<2%` fused) |
| Phase 4: Edge Optimization | PENDING | PENDING | |
| Phase 5: Extra Credit | PENDING | PENDING | |
| Phase 6: Submission | PENDING | PENDING | |

## Phase 1 Dataset Audit & Source Comparison

### BDD100K Label Schema Verification
Audited `dgural/bdd100k` (`samples.json`, 10,000 validation frames, `results/label_check/bdd100k_schema_audit.json`):
- **Observed classes (13 labels)**: `bicycle` (1,039), `bus` (1,660), `car` (102,837), `motorcycle` (460), `other person` (1), `other vehicle` (85), `pedestrian` (13,425), `rider` (658), `traffic light` (26,884), `traffic sign` (34,724), `trailer` (2), `train` (15), `truck` (4,243).
- **Target class counts in BDD100K**: `cone = 0`, `barrier = 0`, `stop_sign = 0` (stop signs are collapsed under generic `traffic sign`).
- **Hard-negative usage**: Selected `260` BDD100K frames strictly excluding `traffic sign` annotations (`1,789` eligible frames) so unannotated stop signs are not treated as negatives.

### Public Dataset Comparison
| Source | Classes Covered | License | Access / Format | Decision |
| --- | --- | --- | --- | --- |
| **CMU ROADWork (ICCV 2025)** | `Cone` (20,254), `Barrier` (4,137) | ODC-By v1.0 | Ungated HF + COCO JSON + GPS/seq IDs | **Selected** (`cone`, `barrier`; no `Barricade` fallback needed) |
| **COCO 2017** | `stop sign` (cat_id=13) | CC-BY 4.0 | Ungated official URL + COCO JSON | **Selected** (`stop_sign`) |
| **BDD100K (`dgural/bdd100k`)** | 0 target classes | BSD | Ungated HF 1280x720 driving scenes | **Selected** as hard negatives (no `traffic sign`) |
| Open Images V7 | `Stop sign` only | CC-BY 4.0 | Boxable CSV checked: no `cone`, no `barrier` | Rejected for cone/barrier |
| Roboflow Universe | Mixed roadwork | Varies | Requires API key/account; noisy crowd labels | Rejected (auth barrier + inconsistent quality) |
| nuScenes | `traffic_cone`, `barrier` | Non-commercial / Terms | Account gated; 3D-to-2D projected boxes | Rejected (auth barrier + looser 2D projections) |

### Final Split & Instance Counts (Sequence-Grouped Stratified 80/10/10, 10 Near-Dups Removed)
| Split | Total Images | Labeled Images | Hard Negatives (BDD100K) | `cone` | `barrier` | `stop_sign` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 2,440 | 2,232 | 208 | 2,996 | 971 | 1,403 |
| `val` | 305 | 279 | 26 | 378 | 156 | 176 |
| `test` | 305 | 279 | 26 | 341 | 194 | 164 |
| **Total** | **3,050** | **2,790** | **260** | **3,715** | **1,321** | **1,743** |

- **Gate checks**: All 3 classes exceed `>= 500` train instances; `val` has `305 >= 300` images for Phase 4 static INT8 calibration; `0` empty label files, `0` corrupt labels, `0` corrupt images, `0` orphan labels. Visually inspected 25 overlays per class (`grid_cone.png`, `grid_barrier.png`, `grid_stop_sign.png`): boxes align tightly with target objects.

## Gate Attempt Logs
- **Phase 0**: Attempt 1 blocked by Smart App Control on `torch==2.0.1+cu117` & `lap==0.5.14`; Attempt 2 passed cleanly with `torch==2.11.0+cpu` + SciPy tracker.
- **Phase 1**: Attempt 1 (2,200 ROADWork @ 4 workers) cancelled at 251 images to tune `configs/dataset.yaml` to 1,250 ROADWork + 1,550 COCO + 260 BDD100K @ 12 workers; Attempt 2 completed and passed all checks + visual inspection.

## Deviations
- **CPU-Only Execution Mode (Driver 517.00 + Windows Smart App Control)**: Host GTX 1650 Ti uses Driver 517.00 (CUDA 11.7 ceiling, incompatible with PyTorch CUDA 11.8/12.x wheels) while Windows Smart App Control blocks unsigned `torch==2.0.1+cu117` (`nvfuser_codegen.dll`) and `lap==0.5.14`. Per Phase 0 fallback rules, training runs on CPU (`torch==2.11.0+cpu`) with reduced epoch schedule (`6 frozen + 16 unfrozen` for YOLO11n; `yolo11s` secondary training disabled initially unless CPU budget allows) while maintaining full dataset quality gates.

## Open Issues
- Note from visual inspection: occasional distant background stop signs in ROADWork scenes are unannotated because ROADWork only annotates work-zone categories (`Cone`, `Barrier`, etc.).
