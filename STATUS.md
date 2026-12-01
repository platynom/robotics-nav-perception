Baseline: YOLO11n val mAP50/mAP50–95 is 0.6022/0.3904. YOLO11s retraining required A100 or L4 and was skipped on the T4.
GPU: TensorRT INT8 reached 614.85 FPS on NVIDIA Tesla T4 (driver 580.82.07, CUDA 13.0). CPU OpenVINO FP32 reached 29.5 FPS on the i7-10750H.
Submission: Ruff and 38 tests pass. The real-image make infer run produced three detections. No tracked file exceeds 50 MB.
Pending: Phone-photo error remains UNAVAILABLE until calibrated photos are collected.
Manual validation: Capture six calibrated cone/barrier photos at 2/4/6 m, then run scripts/validate_distance.py with the phone YAML.

# Project Status

Final submission pass: added the author line and Contact section required by the employer, a quick-start block, the stop-sign single-track qualifier and the shared underestimation note to the README. Committed the YOLO11s L4 run summary as results/benchmark/yolo11s_l4_summary.json so the README no longer depends on a private Drive link for it. No measured number changed.

YOLO11s upgrade completed on NVIDIA L4 after 69.82 allocation minutes. Validation mAP50 / mAP50–95 was 0.6927 / 0.5131, and single-use test mAP50 / mAP50–95 was 0.7314 / 0.5347. TensorRT INT8 reached 1110.10 FPS on L4 and OpenVINO INT8 reached 20.07 FPS on the i7-10750H. Colab reported zero active assignments after completion. The balance fell by 2.71 units during the retry versus 5.82 units estimated in the run summary. The v1.0 submission remains the fallback.

YOLO11s upgrade attempt: Drive authorization succeeded and the unattended script was launched on a Colab NVIDIA L4. The runtime ended before a summary or checkpoint appeared in Drive. At the 80-minute deadline the Drive output folder contained only the start marker. The account balance changed from 186.62 to 185.75 compute units, and Colab confirmed zero active runtimes. Runtime duration, validation and test mAP, and FPS are UNAVAILABLE. The candidate was not promoted and v1.0-submission remains the submission tag.

Final polish: added a results summary and same-device FP32 throughput comparisons. The saved measurements are unchanged.

Submission gate: Ruff and 38 pytest tests passed. A fresh clone of origin/main ran make infer and generated an annotated ROADWork image plus inference JSON with three detections matching the README. The release tag is v1.0-submission.

README audit: verified GPU metadata and recorded metrics against the benchmark artifacts, aligned CPU figures and size units with the CPU JSON, and synced the sensitivity excerpt with the recorded results. Clarified that BEV checks geometric consistency and non-BDD100K distances use illustrative intrinsics. Corrected dataset-selection and licensing wording, kept the evidence-backed barrier and ONNX INT8 explanations, and qualified the OpenVINO FP32 accuracy claim.

Accuracy versus speed: added the three validation comparisons using the published CPU and T4 artifacts. The existing OpenVINO INT8 validation metrics were confirmed in the CPU benchmark results. The tradeoff uses same-device PyTorch FP32 as its reference.

FP16 audit: the recorded notebook casts the model parameters and input to FP16 and times the CUDA forward pass without NMS. The original report lacks dtype telemetry. The notebook now checks and logs both dtypes and includes them in future JSON reports. The original timings were retained.

GPU benchmark: Colab allocated the NVIDIA Tesla T4 on the first CLI request. PyTorch FP32 91.67 FPS, PyTorch FP16 73.66 FPS, ONNX Runtime CUDA FP32 228.89 FPS, TensorRT FP16 530.59 FPS, TensorRT INT8 614.85 FPS.
TensorRT INT8 validation mAP50/mAP50–95 was 0.5907/0.3744 after calibration on 300 validation images.
Drive mount required separate consent. The checkpoint was fetched through the authenticated Drive connection, verified against the baseline SHA-256 and transferred with the validation-only archive through Colab CLI. The run used validation data only.

Demo: restored the real ROADWork JPEG from 195d9d7, moved the generated image to assets/synthetic/, and recorded the fresh make infer results in the README.

Documentation: clarified the camera assumptions, BEV consistency result, ONNX INT8 latency and deployment recommendations. GPU throughput and post-quantization validation measurements are recorded above.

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

## Dataset figure release cleanup

- Removed 69 BDD100K, COCO, and mixed-source image paths from history. The dataset source inventory records recoverable frame IDs and limitations of the saved augmented contact sheets. The recovered frame IDs also confirmed 12 ROADWork-only contact sheets, which were kept. README figure references point to the local reproduction tool. Benchmark and accuracy records were preserved.

## Reviewer release

- Verified the rewritten GitHub branches and tags. GitHub still serves excluded content by an old commit SHA, so visibility remains private.
- Set YOLO11s as the demo default with the saved Drive checkpoint and kept YOLO11n as the bundled CPU/edge option. Regenerated the annotated demo using the retained ROADWork frame. Neither model was reevaluated on the test split. No phone-check photos were present, so the README reports sensitivity.
- YOLO11s T4 TensorRT FP16 / INT8 were 320.32 / 482.80 FPS. Colab balance change was 0.45 compute units, including recovery from the initial upload-path mismatch. The T4 runtime was unassigned.
- Ran a CPU-only AP audit of the frozen YOLO11s checkpoint on val and test with no tuning or selection. Test barrier AP50 / AP50–95 was 0.4724 / 0.2902, versus 0.3418 / 0.1759 for YOLO11n. See [the CPU metrics](results/eval/yolo11s_cpu_metrics.json).

## Public submission repository

- Published rewritten main and submission tags to the separately created public repository. The original repository was renamed to robotics-nav-perception-archive and verified private.

## External distance validation

- Ran frozen YOLO11s on CPU against projected LiDAR-supported cuboids from five Argoverse 2 Sensor validation logs. Added matched and eligible counts, MAE and median absolute percentage error, depth bins, and the numerical observation CSV. Construction barrels are labeled as a proxy. Removed the locally downloaded dataset.
- Ran the AV2 stop-sign and barrel follow-up on CPU at IoU 0.30 and 0.50. Recorded detection counts and signed bias, added bias to the earlier results, and removed the temporary AV2 data.
- Diagnosed stop-sign zero matches on the highest-count AV2 stop-sign log. Verified ring_front_center calibration, timestamp pairing, and reproducible detections. The size mismatch explains the overlap cap. Restored the original cone run as primary, recorded the barrel class mismatch, and deleted the diagnostic download.
- Applied 80% containment to facing stop-sign cuboids on one AV2 log using CPU. The 56 matches came from one track. Deleted the download.
