"""Detect host CPU, GPU/CUDA, RAM, and disk specifications."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _get_cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                timeout=10,
            ).strip()
            if out:
                return out.splitlines()[0].strip()
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def _get_ram_gb() -> float:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)",
                ],
                text=True,
                timeout=10,
            ).strip()
            return float(out)
        except Exception:
            pass
    return 0.0


def _get_gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cuda_available": False,
        "device_count": 0,
        "device_name": None,
        "vram_gb": None,
        "torch_version": None,
        "cuda_version": None,
        "driver_version": None,
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["device_count"] = torch.cuda.device_count()
            props = torch.cuda.get_device_properties(0)
            info["device_name"] = props.name
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception as exc:
        info["torch_error"] = str(exc)

    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=10,
        ).strip()
        if smi:
            parts = [p.strip() for p in smi.splitlines()[0].split(",")]
            if len(parts) >= 3:
                info["nvidia_smi_name"] = parts[0]
                info["nvidia_smi_vram"] = parts[1]
                info["driver_version"] = parts[2]
    except Exception:
        pass
    return info


def collect_hardware() -> dict[str, Any]:
    """Collect hardware and runtime metadata."""
    repo_root = Path(__file__).resolve().parent.parent
    usage = shutil.disk_usage(repo_root)
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "cpu": _get_cpu_name(),
        "ram_gb": _get_ram_gb(),
        "disk_free_gb": round(usage.free / (1024**3), 2),
        "disk_total_gb": round(usage.total / (1024**3), 2),
        "gpu": _get_gpu_info(),
    }


if __name__ == "__main__":
    print(json.dumps(collect_hardware(), indent=2))
