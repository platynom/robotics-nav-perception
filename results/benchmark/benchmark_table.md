# Edge Optimization Benchmark Results

Protocol: `imgsz=640`, `batch=1`, `50` warm-up runs, `300` timed runs.

| Variant | Status | CPU size (MiB) | mAP50-95 | mAP50 | ΔmAP50-95 | CPU Mean/p95 (ms) | Intel i7-10750H CPU FPS | NVIDIA Tesla T4 GPU FPS | Flag | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| YOLO11n PyTorch FP32 | OK | 5.185 | 0.3904 | 0.6022 | +0.0000 | 101.674 / 124.030 | 9.84 | 91.67 | OK | Baseline |
| YOLO11n ONNX FP32 | OK | 9.930 | 0.3916 | 0.5996 | +0.0012 | 60.612 / 66.587 | 16.50 | 228.89 | OK | ONNX Runtime CPU and CUDA providers |
| YOLO11n ONNX INT8 (Static) | OK | 4.013 | 0.3779 | 0.5843 | -0.0125 | 77.227 / 83.402 | 12.95 | — | OK | QDQ MinMax, 300 val imgs |
| YOLO11n OpenVINO FP32 | OK | 10.252 | 0.3916 | 0.5996 | +0.0012 | 33.858 / 45.785 | 29.54 | — | OK | About 3.0× the PyTorch FP32 CPU throughput |
| YOLO11n OpenVINO INT8 | OK | 3.262 | 0.3456 | 0.5646 | -0.0448 | 22.817 / 31.474 | 43.83 | — | DROP > 2 mAP | NNCF MIXED, 300 val imgs |
| YOLO11n Pruned + FT | OK | 4.296 | 0.3509 | 0.5486 | -0.0395 | 84.760 / 100.542 | 11.80 | — | DROP > 2 mAP | -18.35% params (5.346 vs 6.38 GFLOPs) |
| YOLO11s PyTorch FP32 (Speed/Size Ref) | OK | 18.419 | — | — | — | 205.857 / 240.321 | 4.86 | — | OK | Backbone speed/size ref; not fine-tuned due to CPU budget |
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

TensorRT INT8 on the T4 ran at **6.71×** PyTorch FP32 throughput with **-1.60 mAP50–95 points**. OpenVINO INT8 on the CPU ran at **4.45×** PyTorch FP32 throughput with **-4.48 mAP50–95 points**.

## YOLO11s TensorRT on Tesla T4

Tesla T4, driver 580.82.07, driver CUDA 13.0, PyTorch CUDA 13.0. Batch 1, 640 × 640, 50 warm-up and 300 timed GPU forward passes. INT8 calibration uses 300 validation frames.

| Backend | FPS | Mean / p95 (ms) | Val mAP50 / mAP50–95 |
| --- | ---: | ---: | ---: |
| TensorRT FP16 | 320.32 | 3.122 / 3.223 | — |
| TensorRT INT8 | 482.80 | 2.071 / 2.109 | 0.6841 / 0.4959 |

See [GPU benchmark JSON](yolo11s_t4.json) for the run record. Compare FPS within each GPU model.
