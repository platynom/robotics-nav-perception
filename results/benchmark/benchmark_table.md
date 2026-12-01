# Edge Optimization Benchmark Results

Protocol: `imgsz=640`, `batch=1`, `50` warm-up runs, `300` timed runs.

| Variant | Status | Size (MB) | mAP50-95 | mAP50 | ΔmAP50-95 | CPU Mean/p95 (ms) | Intel i7-10750H CPU FPS | NVIDIA Tesla T4 GPU FPS | Flag | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| YOLO11n PyTorch FP32 | OK | 5.18 | 0.3904 | 0.6022 | +0.0000 | 101.67 / 124.03 | 9.8 | 91.67 | OK | Baseline |
| YOLO11n ONNX FP32 | OK | 9.93 | 0.3916 | 0.5996 | +0.0012 | 60.61 / 66.59 | 16.5 | 228.89 | OK | ONNX Runtime CPU and CUDA providers |
| YOLO11n ONNX INT8 (Static) | OK | 4.01 | 0.3779 | 0.5843 | -0.0125 | 77.23 / 83.40 | 12.9 | — | OK | QDQ MinMax, 300 val imgs |
| YOLO11n OpenVINO FP32 | OK | 10.25 | 0.3916 | 0.5996 | +0.0012 | 33.86 / 45.78 | 29.5 | — | OK | OpenVINO CPU |
| YOLO11n OpenVINO INT8 | OK | 3.26 | 0.3456 | 0.5646 | -0.0448 | 22.82 / 31.47 | 43.8 | — | DROP > 2 mAP | NNCF MIXED, 300 val imgs |
| YOLO11n Pruned + FT | OK | 4.30 | 0.3509 | 0.5486 | -0.0395 | 84.76 / 100.54 | 11.8 | — | DROP > 2 mAP | -18.35% params (5.346 vs 6.38 GFLOPs) |
| YOLO11s PyTorch FP32 (Speed/Size Ref) | OK | 18.42 | — | — | — | 205.86 / 240.32 | 4.9 | — | OK | Backbone speed/size ref; not fine-tuned due to CPU budget |
| YOLO11n PyTorch FP16 | OK | — | — | — | — | — | — | 73.66 | OK | Colab GPU |
| YOLO11n TensorRT FP16 | OK | — | — | — | — | — | — | 530.59 | OK | Colab GPU |
| YOLO11n TensorRT INT8 | OK | — | 0.3744 | 0.5907 | -0.0160 | — | — | 614.85 | OK | Calibrated on 300 validation images, scored on all 305 |

GPU measurements used **NVIDIA Tesla T4** in Google Colab with driver `580.82.07`, driver-reported CUDA `13.0`, and PyTorch CUDA `13.0`. TensorRT INT8 validation mAP50/mAP50–95 was 0.5907/0.3744 after calibration on 300 validation images. [GPU benchmark JSON](gpu_benchmark.json)

### YOLO11n validation accuracy versus speed

| Backend | Val mAP50 | Val mAP50–95 | Intel i7-10750H FPS | NVIDIA Tesla T4 FPS |
| --- | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 0.602 | 0.390 | 9.84 | 91.67 |
| TensorRT INT8 | 0.5907 | 0.3744 | — | 614.85 |
| OpenVINO INT8 | 0.5646 | 0.3456 | 43.83 | — |

Compared with PyTorch FP32 on the same hardware, the INT8 configurations cost **0.003 mAP50–95 percentage points per FPS gained** for TensorRT on the T4 and **0.132 points per FPS gained** for OpenVINO on the CPU, reflecting both the backend and precision changes.
