Done: Phases 0-3 complete (scaffold, 3,050-image dataset, YOLO11n val mAP50=0.6022 / test mAP50=0.6328, geometric distance tests + 16 annotated samples).
In Progress: Starting Phase 4 edge optimization (ONNX FP32/INT8, OpenVINO FP32/INT8, structured pruning, 300-run benchmarks).
Failed/Cut: CUDA unavailable on GTX 1650 Ti (Driver 517.00 + Windows Smart App Control); YOLO11s training & KITTI LiDAR check omitted due to CPU budget / class mismatch.
Blockers: None.
Next Step: Wait for autonomous completion of Phases 4-6.

# Project Status

## Hardware Profile
| Component | Specification |
| --- | --- |
| OS | Windows 10 (AMD64) |
| CPU | Intel(R) Core(TM) i7-10750H CPU @ 2.60GHz (6C/12T) |
| RAM | 23.91 GB |
| Disk (`C:`) | 18.29 GB free / 475.64 GB total |
| GPU (Hardware) | NVIDIA GeForce GTX 1650 Ti (4096 MiB, Driver 517.00, max CUDA 11.7) |
| PyTorch Runtime | `torch==2.11.0+cpu`, `cuda_available=False` (CPU-only execution mode) |
| Edge Runtimes | `onnxruntime==1.19.2` (`CPUExecutionProvider`), `openvino==2024.6.0` (`CPU`), `nncf==2.14.1` |

## Phase Tracker
| Phase | Status | Gate Result | Notes |
| --- | --- | --- | --- |
| Phase 0: Scaffold | DONE | PASS | `pip install`, imports, `detect_hardware.py`, `ruff`, and 37 unit tests pass |
| Phase 1: Dataset | DONE | PASS | BDD100K gap confirmed; 2,996/971/1,403 train instances; 0 corrupt/empty labels; 75 overlays visually verified |
| Phase 2: Training | DONE | PASS | Attempt 2 val `mAP50=0.6022` (`0.616/0.309/0.881`); single test `mAP50=0.6328` (`mAP50-95=0.4216`) |
| Phase 3: Distance | DONE | PASS | 24/24 unit tests pass (`<0.5%` pinhole, `<2%` fused); 75-row sensitivity table; 16 samples verified |
| Phase 4: Edge Optimization | IN PROGRESS | PENDING | Exporting ONNX/OpenVINO INT8 (300 val imgs), pruning + fine-tune, and benchmarking |
| Phase 5: Extra Credit | PENDING | PENDING | |
| Phase 6: Submission | PENDING | PENDING | |

## Phase 3 Distance Estimation Summary
- **Ground-Truth Depth Disclaimer**: **There is no ground-truth metric depth** in BDD100K, ROADWork, or COCO. All metric distance accuracy is validated on synthetic 3D camera projections (`tests/test_distance.py`, 24/24 passed with `<0.5%` pinhole error and `<2%` ground-plane/fused error) and bounded analytically via the `±10%` focal length & `±5 px` bounding-box sensitivity table (`results/distance/sensitivity_table.md`).
- **BDD100K Intrinsics Rationale**: BDD100K does not publish camera calibration matrices. Frames are 1280x720 dashcam videos crowdsourced via Nexar smartphones (~80° horizontal FOV), giving $f_x = f_y = 1280 / (2 \tan 40^\circ) \approx 763\text{ px}$ and principal point $(640, 360)$, scaled proportionally for other resolutions (`configs/distance.yaml`).
- **Per-Class Real Heights**: `cone = 0.71 m` (FHWA MUTCD 6K.02), `barrier = 0.81 m` (AASHTO/FHWA 32-in barrier), `stop_sign = 0.762 m` (FHWA MUTCD 2B.03; elevated pole-mounted, uses pinhole height/width rather than ground-plane contact).
- **Optional KITTI LiDAR Check**: Omitted because KITTI 3D object detection annotates `Car/Pedestrian/Cyclist` rather than `cone/barrier/stop_sign` and requires multi-GB downloads under CPU/disk constraints.

## Phase 2 Training & Evaluation Metrics (Evaluated at 640px)
| Split / Stage | Overall mAP50 | Overall mAP50-95 | Precision | Recall | `cone` AP50 | `barrier` AP50 | `stop_sign` AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Val (Attempt 1: Stage 1+2) | 0.5882 | 0.3818 | 0.6707 | 0.5615 | 0.5975 | 0.2856 | 0.8815 |
| Val (Attempt 2: +Stage 3 Balanced) | **0.6022** | **0.3904** | 0.7124 | 0.5704 | **0.6160** | **0.3093** | **0.8812** |
| **Test (Single-Use Final Eval)** | **0.6328** | **0.4216** | 0.6695 | 0.6112 | **0.6335** | **0.3418** | **0.9232** |

## Phase 1 Dataset Summary
- BDD100K (`samples.json`, 10,000 frames): 13 label classes, strictly `0` `cone`, `0` `barrier`, `0` `stop_sign`; `260` frames without `traffic sign` used as hard negatives.
- Final split (10 near-dups removed, sequence-grouped): Train `2,440` (`2,996` cone / `971` barrier / `1,403` stop_sign / `208` hard neg), Val `305` (`378`/`156`/`176`/`26`), Test `305` (`341`/`194`/`164`/`26`).

## Gate Attempt Logs
- **Phase 0**: Attempt 1 blocked by Smart App Control on `torch==2.0.1+cu117` & `lap==0.5.14`; Attempt 2 passed cleanly with `torch==2.11.0+cpu` + SciPy tracker.
- **Phase 1**: Attempt 1 cancelled at 251 ROADWork images to optimize workers (4->12) and cap; Attempt 2 passed all checks + visual inspection.
- **Phase 2**: Attempt 1 `barrier=0.2856 < 0.30` FAIL (3:1 class imbalance); Attempt 2 (`stage3_balanced` 2x barrier oversampling) PASS `val mAP50=0.6022`, single test `mAP50=0.6328`.
- **Phase 3**: Attempt 1 PASS (24/24 unit tests, 75-row sensitivity table, 16 annotated samples visually verified).

## Deviations
- **CPU-Only Execution & Adjusted Schedule**: GTX 1650 Ti Driver 517.00 + Windows Smart App Control prevented `torch==2.0.1+cu117` CUDA execution; trained on CPU (`torch==2.11.0+cpu`, 6 threads, RAM cache) at `train_imgsz=512` (`4 frozen + 8 unfrozen + 6 balanced continuation`) while keeping all validation, test evaluation, inference, and Phase 4 benchmarks at `imgsz=640`. Secondary `yolo11s` training omitted due to CPU budget.

## Open Issues
- None.
