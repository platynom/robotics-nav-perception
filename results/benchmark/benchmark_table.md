# Edge Optimization Benchmark Results

Protocol: `imgsz=640`, `batch=1`, `50` warm-up runs, `300` timed runs.

| Variant | Status | Size (MB) | mAP50-95 | mAP50 | ΔmAP50-95 | CPU Mean/p95 (ms) | Intel i7-10750H CPU FPS | NVIDIA T4 FPS | NVIDIA L4 FPS | Flag | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| YOLO11n PyTorch FP32 | OK | 5.18 | 0.3904 | 0.6022 | +0.0000 | 101.67 / 124.03 | 9.8 | UNAVAILABLE | UNAVAILABLE | OK | Baseline |
| YOLO11n ONNX FP32 | OK | 9.93 | 0.3916 | 0.5996 | +0.0012 | 60.61 / 66.59 | 16.5 | UNAVAILABLE | UNAVAILABLE | OK | ORT CPUExecutionProvider |
| YOLO11n ONNX INT8 (Static) | OK | 4.01 | 0.3779 | 0.5843 | -0.0125 | 77.23 / 83.40 | 12.9 | — | — | OK | QDQ MinMax, 300 val imgs |
| YOLO11n OpenVINO FP32 | OK | 10.25 | 0.3916 | 0.5996 | +0.0012 | 33.86 / 45.78 | 29.5 | — | — | OK | OpenVINO CPU |
| YOLO11n OpenVINO INT8 | OK | 3.26 | 0.3456 | 0.5646 | -0.0448 | 22.82 / 31.47 | 43.8 | — | — | DROP > 2 mAP | NNCF MIXED, 300 val imgs |
| YOLO11n Pruned + FT | OK | 4.30 | 0.3509 | 0.5486 | -0.0395 | 84.76 / 100.54 | 11.8 | — | — | DROP > 2 mAP | -18.35% params (5.346 vs 6.38 GFLOPs) |
| YOLO11s PyTorch FP32 (Speed/Size Ref) | OK | 18.42 | — | — | — | 205.86 / 240.32 | 4.9 | — | — | OK | Backbone speed/size ref; not fine-tuned due to CPU budget |
| YOLO11n PyTorch FP16 | UNAVAILABLE | — | — | — | — | — | — | UNAVAILABLE | UNAVAILABLE | — | Colab GPU allocation returned HTTP 503 |
| YOLO11n TensorRT FP16 | UNAVAILABLE | — | — | — | — | — | — | UNAVAILABLE | UNAVAILABLE | — | Colab GPU allocation returned HTTP 503 |
| YOLO11n TensorRT INT8 | UNAVAILABLE | — | — | — | — | — | — | UNAVAILABLE | UNAVAILABLE | — | Colab GPU allocation returned HTTP 503 |

Colab returned HTTP 503 for A100, T4, and L4 allocation. GPU FPS, TensorRT INT8 validation mAP, new-model accuracy, and the new model's CPU OpenVINO benchmark are **UNAVAILABLE**. The CPU figures are the existing YOLO11n measurements.
