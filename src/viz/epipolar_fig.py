"""Generate stereo epipolar geometry & depth uncertainty diagram."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.config import load_yaml, resolve_repo_path


def generate_epipolar_diagram(extra_cfg_path: str | Path) -> Path:
    """Render two-panel stereo epipolar geometry + disparity-depth sensitivity diagram."""
    cfg = load_yaml(extra_cfg_path)
    epi = cfg["epipolar"]
    out_dir = resolve_repo_path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "epipolar_diagram.png"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left panel: Top-down stereo triangle illustrating Z = f * B / d
    b_vis = 2.0
    z_vis = 6.0
    x_pt = 0.6
    f_vis = 1.4

    # Optical centers
    ax1.scatter([0.0, b_vis], [0.0, 0.0], c=["#1f77b4", "#d62728"], s=70, zorder=5)
    ax1.text(0.0, -0.45, "$O_L$ (0, 0)", ha="center", fontsize=10, fontweight="bold")
    ax1.text(b_vis, -0.45, "$O_R$ ($B$, 0)", ha="center", fontsize=10, fontweight="bold")
    ax1.annotate("", xy=(b_vis, -0.15), xytext=(0.0, -0.15), arrowprops={"arrowstyle": "<->", "lw": 1.5})
    ax1.text(b_vis / 2, -0.4, "Baseline $B$", ha="center", fontsize=9)

    # 3D point P and optical rays
    ax1.scatter([x_pt], [z_vis], c="#2ca02c", s=90, zorder=6)
    ax1.text(x_pt + 0.12, z_vis + 0.1, "$P(X, Z)$", fontsize=10, fontweight="bold")
    ax1.plot([0.0, x_pt], [0.0, z_vis], "#1f77b4", lw=1.8)
    ax1.plot([b_vis, x_pt], [0.0, z_vis], "#d62728", lw=1.8)

    # Image planes at Z = f_vis
    ax1.plot([-0.7, 0.9], [f_vis, f_vis], "k-", lw=2)
    ax1.plot([b_vis - 0.9, b_vis + 0.7], [f_vis, f_vis], "k-", lw=2)
    u_l = f_vis * (x_pt / z_vis)
    u_r = f_vis * ((x_pt - b_vis) / z_vis)
    ax1.scatter([u_l, b_vis + u_r], [f_vis, f_vis], c=["#1f77b4", "#d62728"], s=45, zorder=5)
    ax1.text(u_l + 0.08, f_vis + 0.18, "$x_L$", fontsize=9, color="#1f77b4")
    ax1.text(b_vis + u_r - 0.25, f_vis + 0.18, "$x_R$", fontsize=9, color="#d62728")

    # Optical axes
    ax1.plot([0.0, 0.0], [0.0, z_vis + 0.3], "k--", alpha=0.35)
    ax1.plot([b_vis, b_vis], [0.0, z_vis + 0.3], "k--", alpha=0.35)
    ax1.set_title("Rectified Stereo Geometry ($Z = f B / (u_L - u_R)$)")
    ax1.set_xlabel("Horizontal Axis $X$")
    ax1.set_ylabel("Depth $Z$")
    ax1.set_xlim(-0.9, b_vis + 0.9)
    ax1.set_ylim(-0.8, z_vis + 0.6)
    ax1.grid(True, linestyle=":", alpha=0.4)

    # Right panel: Quadratic stereo depth error sigma_Z = Z^2 * sigma_d / (f * B)
    f_px = float(epi["focal_length_px"])
    sigma_d = float(epi["disparity_sigma_px"])
    z_grid = np.linspace(1.5, 35.0, 200)
    for label, b_m in epi["baselines_m"].items():
        sigma_z = (z_grid**2) * sigma_d / (f_px * float(b_m))
        ax2.plot(z_grid, sigma_z, lw=2, label=f"{label} ($B={b_m}$ m)")
    ax2.set_title(f"Stereo Depth Uncertainty ($f={f_px:.0f}$ px, $\\sigma_d={sigma_d}$ px)")
    ax2.set_xlabel("Range $Z$ (m)")
    ax2.set_ylabel("Depth Uncertainty $\\sigma_Z$ (m)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
