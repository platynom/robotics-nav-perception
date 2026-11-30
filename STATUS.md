Done: Phases 0-2 complete (scaffold, 3,050-image dataset, YOLO11n passed val gate mAP50=0.6022 and single test eval mAP50=0.6328).
In Progress: Running Phase 3 geometric distance estimation tests, sensitivity table, and sample visualizations.
Failed/Cut: CUDA unavailable on GTX 1650 Ti (Driver 517.00 + Windows Smart App Control); YOLO11s training omitted due to CPU budget; `lap` replaced by SciPy Hungarian tracker.
Blockers: None.
Next Step: Wait for autonomous completion of Phases 3-6.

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
| Phase 3: Distance | IN PROGRESS | PENDING | Running unit tests, ±10% f / ±5 px sensitivity table, and 16 annotated samples |
| Phase 4: Edge Optimization | PENDING | PENDING | |
| Phase 5: Extra Credit | PENDING | PENDING | |
| Phase 6: Submission | PENDING | PENDING | |

## Phase 2 Training & Evaluation Metrics (Evaluated at 640px)
| Split / Stage | Overall mAP50 | Overall mAP50-95 | Precision | Recall | `cone` AP50 | `barrier` AP50 | `stop_sign` AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Val (Attempt 1: Stage 1+2) | 0.5882 | 0.3818 | 0.6707 | 0.5615 | 0.5975 | 0.2856 | 0.8815 |
| Val (Attempt 2: +Stage 3 Balanced) | **0.6022** | **0.3904** | 0.7124 | 0.5704 | **0.6160** | **0.3093** | **0.8812** |
| **Test (Single-Use Final Eval)** | **0.6328** | **0.4216** | 0.6695 | 0.6112 | **0.6335** | **0.3418** | **0.9232** |

- Exported primary model weights: `weights/yolo11n_best.pt` (`5.44 MB`).
- Failure-case analysis (`results/eval/failure_analysis.md`, `failure_grid.png`): `176` FPs, `280` FNs, only `2` cross-class confusions (`barrier->cone`). Dominant `barrier` error mode is split/merged boxes along interlocking barrier chains (`IoU < 0.50`) and slender metallic fences vs. concrete Jersey barriers.

## Phase 1 Dataset Summary
- BDD100K (`samples.json`, 10,000 frames): 13 label classes, strictly `0` `cone`, `0` `barrier`, `0` `stop_sign`; `260` frames without `traffic sign` used as hard negatives.
- Final split (10 near-dups removed, sequence-grouped): Train `2,440` (`2,996` cone / `971` barrier / `1,403` stop_sign / `208` hard neg), Val `305` (`378`/`156`/`176`/`26`), Test `305` (`341`/`194`/`164`/`26`).

## Gate Attempt Logs
- **Phase 0**: Attempt 1 blocked by Smart App Control on `torch==2.0.1+cu117` & `lap==0.5.14`; Attempt 2 passed cleanly with `torch==2.11.0+cpu` + SciPy tracker.
- **Phase 1**: Attempt 1 cancelled at 251 ROADWork images to optimize workers (4->12) and cap (2,200->1,250 ROADWork + 1,550 COCO + 260 BDD100K); Attempt 2 passed all checks + visual inspection.
- **Phase 2**:
  - Attempt 1 (`stage1` 4 frozen + `stage2` 8 unfrozen @ 512px): overall `val mAP50 = 0.5882` PASS, `barrier = 0.2856 < 0.30` FAIL. Diagnosed 3:1 class imbalance (`454/2,440` barrier train images) and monotonically improving Epoch 8 curve.
  - Attempt 2 (`stage3_balanced` 6-epoch continuation with 2x train-only barrier oversampling): `val mAP50 = 0.6022` (`cone=0.6160`, `barrier=0.3093`, `stop_sign=0.8812`) PASS. Single-use test eval `mAP50 = 0.6328`.

## Deviations
- **CPU-Only Execution & Adjusted Schedule**: GTX 1650 Ti Driver 517.00 + Windows Smart App Control prevented `torch==2.0.1+cu117` CUDA execution; trained on CPU (`torch==2.11.0+cpu`, 6 threads, RAM cache) at `train_imgsz=512` (`4 frozen + 8 unfrozen + 6 balanced continuation`) while keeping all validation, test evaluation, inference, and Phase 4 benchmarks at `imgsz=640`. Secondary `yolo11s` training omitted due to CPU budget (will benchmark `yolo11s` speed/size reference in Phase 4).

## Open Issues
- None.
