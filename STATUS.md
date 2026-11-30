Baseline: YOLO11n val mAP50/mAP50–95 is 0.6022/0.3904. New mAP is UNAVAILABLE because the A100 allocation failed.
GPU FPS: UNAVAILABLE. T4 and L4 allocation returned HTTP 503. OpenVINO FP32 reached 29.5 FPS on the i7-10750H.
Submission: Ruff and 38 tests pass. Fresh-clone make infer produced five detections on the generated demo. No tracked file exceeds 50 MB.
Pending: Colab Drive mount, training, and benchmarks. Phone-photo error and the gated standout features are UNAVAILABLE.
Manual validation: Capture six calibrated cone/barrier photos at 2/4/6 m, then run scripts/validate_distance.py with the phone YAML.

# Project Status

Submission hygiene: replaced the tracked test-split demo JPEG with a generated roadwork scene and removed dataset export code that copied a test image into the repository.

Documentation: clarified the camera assumptions, BEV consistency result, ONNX INT8 latency and deployment recommendations. TensorRT FP16 awaits GPU accuracy and throughput measurements.

Phone validation: added the calibrated photo CLI and camera template. A synthetic regression test verifies pinhole, ground-plane and fused distance, coverage, and error aggregation.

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
| Phase 3: Distance | DONE | PASS | 24/24 distance tests pass (`<0.5%` pinhole, `<2%` fused); 75-row sensitivity table; 16 samples verified |
| Phase 4: Edge Optimization | DONE | PASS | 8 variants benchmarked/logged (`50` warmup, `300` runs @ `640`); OpenVINO INT8 reaches `43.8 FPS` CPU (`3.26 MB`); `>2 mAP` drops flagged |
| Phase 5: Extra Credit | DONE | PASS | BEV homography (`0.000000%` vs ground-plane), 40-frame ROADWork ByteTrack+LK tracking, `docs/epipolar_geometry.md` |
| Phase 6: Submission | DONE | PASS | `README.md` complete; fresh-clone `make infer` verified (3 detections: `Cone, 6.5m`, `Barrier, 7.2m`, `Barrier, 14.0m`) |

## Phase 5 Extra Credit Summary
1. **Homography Bird's-Eye View (`src/viz/bev.py`, `tests/test_bev.py`)**: 4/4 unit tests pass (`<0.01%`); 6 metric BEV panels (`results/extra_credit/bev/`); cross-check across 15 objects shows `0.000000%` mean difference vs. Phase 3 `GroundPlaneEstimator` and `2.55%` vs. `FusedDistanceEstimator`.
2. **Cone Tracking (`src/viz/tracking.py`)**: Two-stage ByteTrack-style Hungarian tracker + sparse Lucas-Kanade optical flow (`cv2.calcOpticalFlowPyrLK`) on a 40-frame Boston ROADWork trajectory clip (`assets/cone_sequence.mp4`, `3.25 MB` -> `results/extra_credit/tracking/cone_tracking.mp4`, `3.52 MB`): `63` track IDs, `25.31 px` mean optical flow displacement, `9.52 FPS`.
3. **Epipolar Geometry (`docs/epipolar_geometry.md`, `src/viz/epipolar_fig.py`)**: Complete LaTeX derivation of $E, F$, rectification, $Z = fB/d$, and $\sigma_Z \approx \frac{Z^2}{fB}\sigma_d$ with stereo baseline diagram (`results/extra_credit/epipolar_diagram.png`).

## Phase 4 Edge Benchmark Summary (`640x640`, `batch=1`, 50 warm-up + 300 timed runs)
| Variant | Status | Size (MB) | mAP50-95 | mAP50 | ΔmAP50-95 | CPU Mean/p95 (ms) | CPU FPS | Flag | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| YOLO11n PyTorch FP32 | OK | 5.18 | 0.3904 | 0.6022 | +0.0000 | 101.67 / 124.03 | 9.8 | OK | Baseline |
| YOLO11n ONNX FP32 | OK | 9.93 | 0.3916 | 0.5996 | +0.0012 | 60.61 / 66.59 | 16.5 | OK | ORT CPUExecutionProvider |
| YOLO11n ONNX INT8 (Static) | OK | 4.01 | 0.3779 | 0.5843 | -0.0125 | 77.23 / 83.40 | 12.9 | OK | QDQ MinMax, 300 val imgs |
| YOLO11n OpenVINO FP32 | OK | 10.25 | 0.3916 | 0.5996 | +0.0012 | 33.86 / 45.78 | 29.5 | OK | OpenVINO CPU (3.0x speedup, 0 loss) |
| YOLO11n OpenVINO INT8 | OK | 3.26 | 0.3456 | 0.5646 | -0.0448 | 22.82 / 31.47 | 43.8 | **DROP > 2 mAP** | NNCF MIXED, 300 val imgs (4.45x speedup) |
| YOLO11n Pruned + FT | OK | 4.30 | 0.3509 | 0.5486 | -0.0395 | 84.76 / 100.54 | 11.8 | **DROP > 2 mAP** | -18.35% params (`5.35` vs `6.38` GFLOPs) |
| YOLO11s PyTorch FP32 (Ref) | OK | 18.42 | — | — | — | 205.86 / 240.32 | 4.9 | OK | Speed/size ref (not fine-tuned) |
| YOLO11n TensorRT FP16/INT8 | UNAVAILABLE | — | — | — | — | — | — | OK | Driver 517.00 (CUDA 11.7 ceiling) incompatible with TRT 10 / CUDA 12; Smart App Control blocks `cu117` DLLs |

## Phase 3 Distance Estimation Summary
- **Ground-Truth Depth Disclaimer**: **There is no ground-truth metric depth** in BDD100K, ROADWork, or COCO. Accuracy is verified on synthetic 3D projections (`24/24` passed, `<0.5%` pinhole, `<2%` fused) and bounded via `±10% f` & `±5 px` sensitivity (`results/distance/sensitivity_table.md`).
- **BDD100K Intrinsics**: Estimated from 1280x720 Nexar dashcams (~80° HFOV -> `f_x = f_y = 763 px`, `c_x = 640`, `c_y = 360`).

## Phase 2 Training & Evaluation Metrics (Evaluated at 640px)
| Split / Stage | Overall mAP50 | Overall mAP50-95 | Precision | Recall | `cone` AP50 | `barrier` AP50 | `stop_sign` AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Val (Attempt 1: Stage 1+2) | 0.5882 | 0.3818 | 0.6707 | 0.5615 | 0.5975 | 0.2856 | 0.8815 |
| Val (Attempt 2: +Stage 3 Balanced) | **0.6022** | **0.3904** | 0.7124 | 0.5704 | **0.6160** | **0.3093** | **0.8812** |
| **Test (Single-Use Final Eval)** | **0.6328** | **0.4216** | 0.6695 | 0.6112 | **0.6335** | **0.3418** | **0.9232** |

## Gate Attempt Logs
- **Phase 0**: Attempt 1 blocked by Smart App Control on `torch==2.0.1+cu117` & `lap==0.5.14`; Attempt 2 passed cleanly with `torch==2.11.0+cpu` + SciPy tracker.
- **Phase 1**: Attempt 1 cancelled at 251 ROADWork images to optimize workers (4->12) and cap; Attempt 2 passed all checks + visual inspection.
- **Phase 2**: Attempt 1 `barrier=0.2856 < 0.30` FAIL; Attempt 2 (`stage3_balanced` 2x barrier oversampling) PASS `val mAP50=0.6022`, single test `mAP50=0.6328`.
- **Phase 3**: Attempt 1 PASS (24/24 unit tests, sensitivity table, 16 annotated samples).
- **Phase 4**: Fixed PyTorch 2.11 ONNX (`dynamo=False` opset 17 + `Softmax` calibration + metadata), `C3k2.cv1/cv2` DepGraph ignore, and `*_openvino_model` dir naming; full benchmark completed.
- **Phase 5**: Replaced multi-scene `traj_images.zip` parent-dir grouping with single-clip sequence selection from `traj_images_dense.zip`; BEV, tracking, and epipolar diagram all passed & visually inspected.

## Deviations
- **CPU-Only Execution & Adjusted Schedule**: GTX 1650 Ti Driver 517.00 + Windows Smart App Control prevented `torch==2.0.1+cu117` CUDA execution; trained on CPU (`torch==2.11.0+cpu`, 6 threads, RAM cache) at `train_imgsz=512` while evaluating/benchmarking strictly at `imgsz=640`. Secondary `yolo11s` training omitted due to CPU budget (speed/size ref benchmarked instead).

## Open Issues
- Allocating A100, T4, and L4 through the authenticated Colab CLI returned HTTP 503 after retries. The official REST fallback could not run with the available project authorization. No training or extra test evaluation started.
- Verified that the dataset ZIP and baseline weights are present in My Drive/eric_robotics/. A connected GPU runtime is still needed to mount them.
