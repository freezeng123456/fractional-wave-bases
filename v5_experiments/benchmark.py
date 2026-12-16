"""
02_fractional-wave-bases (v5.1) reproducible benchmark & red-team suite.
"""

from __future__ import annotations

import json
import math
import time
from typing import Tuple

import numpy as np
import scipy.sparse as sp
from scipy.fft import dstn, idstn

from improved_algo import compute_nyquist_substeps, solve_fractional_wave_v51


def build_2d_laplacian(nx: int) -> Tuple[sp.csc_matrix, np.ndarray]:
    h = 1.0 / (nx + 1)
    inv_h2 = 1.0 / (h * h)
    e = np.ones(nx)
    L1 = sp.diags([-e, 2.0 * e, -e], [-1, 0, 1], shape=(nx, nx), format="csc") * inv_h2
    I1 = sp.eye(nx, format="csc")
    A = (sp.kron(I1, L1) + sp.kron(L1, I1)).tocsc()
    k = np.arange(1, nx + 1, dtype=np.float64)
    lam1 = (4.0 * inv_h2) * (np.sin(0.5 * math.pi * k / (nx + 1)) ** 2)
    lam2d = lam1[:, None] + lam1[None, :]
    return A, lam2d


def exact_wave_dst(u0: np.ndarray, v0: np.ndarray, lam2d: np.ndarray, alpha: float, times: np.ndarray):
    nx = lam2d.shape[0]
    u0_h = dstn(u0.reshape(nx, nx), type=1, norm="ortho")
    v0_h = dstn(v0.reshape(nx, nx), type=1, norm="ortho")
    om = lam2d ** (0.5 * alpha)
    us, vs = [], []
    for t in times:
        c = np.cos(om * t)
        s = np.sin(om * t)
        uh = c * u0_h + (s / om) * v0_h
        vh = -om * s * u0_h + c * v0_h
        us.append(idstn(uh, type=1, norm="ortho").ravel())
        vs.append(idstn(vh, type=1, norm="ortho").ravel())
    return np.array(us), np.array(vs)


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(202605)
    results = {"red_team_v5": {}, "benchmarks": []}

    # Red-Team 1: White-noise broadband T=0.50 on 48x48 and 80x80 with M=20 timepoints
    times_20 = np.linspace(0.025, 0.50, 20)
    for nx in (48, 80):
        A, lam2d = build_2d_laplacian(nx)
        lmax = float(lam2d.max())
        u0 = rng.standard_normal(nx * nx)
        u0 /= np.linalg.norm(u0)
        v0 = np.zeros_like(u0)
        alpha = 1.0

        u_ex, v_ex = exact_wave_dst(u0, v0, lam2d, alpha, times_20)
        res = solve_fractional_wave_v51(A, u0, v0, alpha, times_20, tol=1e-6, max_cols=220, lmax_bound=lmax)
        rel_err = float(np.max(np.linalg.norm(res.u - u_ex, axis=1) / np.maximum(np.linalg.norm(u_ex, axis=1), 1e-12)))
        assert rel_err < 1e-4, f"White-noise Nyquist failure at {nx}x{nx}: {rel_err}"
        results["red_team_v5"][f"white_noise_{nx}x{nx}_T050"] = {
            "rel_err": rel_err,
            "n_substeps": res.n_substeps,
            "total_cols": res.total_cols,
            "max_energy_drift": res.max_energy_drift,
            "time_ms": round(res.time_ms, 2),
        }

    # Standard smooth benchmark: 48x48 and 80x80, alpha=1.4, M=20
    for nx in (48, 80):
        A, lam2d = build_2d_laplacian(nx)
        lmax = float(lam2d.max())
        xs = np.linspace(1.0 / (nx + 1), 1.0 - 1.0 / (nx + 1), nx)
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        u0 = (np.sin(math.pi * X) * np.sin(math.pi * Y) + 0.3 * np.sin(3 * math.pi * X) * np.sin(2 * math.pi * Y)).ravel()
        v0 = np.zeros_like(u0)
        alpha = 1.4
        u_ex, _ = exact_wave_dst(u0, v0, lam2d, alpha, times_20)
        res = solve_fractional_wave_v51(A, u0, v0, alpha, times_20, tol=1e-6, max_cols=220, lmax_bound=lmax)
        rel_err = float(np.max(np.linalg.norm(res.u - u_ex, axis=1) / np.maximum(np.linalg.norm(u_ex, axis=1), 1e-12)))
        results["benchmarks"].append({
            "case": f"smooth_{nx}x{nx}_alpha1.4_M20",
            "rel_err": rel_err,
            "n_substeps": res.n_substeps,
            "total_cols": res.total_cols,
            "time_ms": round(res.time_ms, 2),
            "mode_used": res.mode_used,
        })

    results["elapsed_s"] = round(time.perf_counter() - t0, 3)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
