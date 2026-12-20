#!/usr/bin/env python3
"""Reproducible converged 2D laminar incompressible flow simulation over NACA 0012 (Re=100, alpha=4 deg)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from airfoil_cfd.converged_laminar import solve_laminar_naca0012


def main() -> None:
    out_dir = REPO_ROOT / "results"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9.0, "savefig.dpi": 300})

    sol = solve_laminar_naca0012(reynolds=100.0, alpha_deg=4.0, nx=81, ny=41, n_steps=350)
    speed = np.hypot(sol["u"], sol["v"])
    speed_plot = np.ma.masked_where(sol["is_solid"], speed)
    cp_plot = np.ma.masked_where(sol["is_solid"], sol["cp"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    im1 = ax1.contourf(sol["x"], sol["y"], speed_plot.T, levels=28, cmap="viridis")
    ax1.contour(sol["x"], sol["y"], sol["is_solid"].T.astype(float), levels=[0.5], colors="black", linewidths=1.2)
    ax1.set_aspect("equal")
    ax1.set_xlim(-0.5, 2.0)
    ax1.set_ylim(-0.75, 0.75)
    ax1.set_xlabel("x/c")
    ax1.set_ylabel("y/c")
    ax1.set_title("(a) Velocity Magnitude |V|/U_inf (Re=100, alpha=4 deg)", fontweight="bold")
    fig.colorbar(im1, ax=ax1, fraction=0.036)

    im2 = ax2.contourf(sol["x"], sol["y"], cp_plot.T, levels=28, cmap="RdBu_r")
    ax2.contour(sol["x"], sol["y"], sol["is_solid"].T.astype(float), levels=[0.5], colors="black", linewidths=1.2)
    ax2.set_aspect("equal")
    ax2.set_xlim(-0.5, 2.0)
    ax2.set_ylim(-0.75, 0.75)
    ax2.set_xlabel("x/c")
    ax2.set_ylabel("y/c")
    ax2.set_title("(b) Pressure Coefficient Cp Field", fontweight="bold")
    fig.colorbar(im2, ax=ax2, fraction=0.036)
    fig.tight_layout()
    fig.savefig(fig_dir / "naca0012_laminar_re100_fields.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.semilogy(range(1, len(sol["du_hist"]) + 1), sol["du_hist"], color="#004488", lw=1.8, label="Velocity Step Change ||du||_2 / U_inf")
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Relative L2 Change")
    ax.set_title("Upwind + Sparse-LU Projection Convergence (Re=100, alpha=4 deg)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0)
    fig.tight_layout()
    fig.savefig(fig_dir / "naca0012_laminar_convergence.png")
    plt.close(fig)

    summary = {
        "reynolds": sol["reynolds"],
        "alpha_deg": sol["alpha_deg"],
        "grid": [81, 41],
        "n_steps": 350,
        "dt": sol["dt"],
        "final_du_l2": sol["final_du_l2"],
        "final_div_l2": sol["final_div_l2"],
        "max_speed": float(np.max(speed)),
        "finite": bool(np.all(np.isfinite(speed)) and np.all(np.isfinite(sol["cp"]))),
    }
    json_path = out_dir / "laminar_re100_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Converged Re=100: final_du_l2={sol['final_du_l2']:.4e}, max|V|={summary['max_speed']:.3f}, finite={summary['finite']}")


if __name__ == "__main__":
    main()
