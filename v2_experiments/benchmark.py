"""
02_fractional-wave-bases (v2) benchmark runner.
Enforces single-threaded BLAS, runs P0 unit tests, evaluates all 4 Block
(Rational) Arnoldi methods against exact eigh ground truth on:
  - Case A1: Smooth Dirichlet-compatible local Gaussian (24x24)
  - Case A2: Smooth Dirichlet-compatible local Gaussian (48x48)
  - Case B1: Full-spectrum spatial white noise (24x24, curve up to k=110 & hit search to 180)
  - Case B2: Full-spectrum spatial white noise diagnostic (48x48, Nyquist scaling)

Outputs structured metrics to results.json.
"""

from __future__ import annotations

import json
import os
import platform
import time
from typing import Dict, List, Optional

# Enforce single-threaded BLAS before importing numpy/scipy if invoked directly
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import scipy

from improved_algo import (
    build_laplacian_2d,
    build_rational_krylov_basis,
    make_smooth_gaussian_source,
    make_white_noise_source,
    prefix_energy_error,
    prefix_l2_error,
    run_unit_tests,
    solve_exact_eigh,
    solve_reduced_wave,
)

METHODS = ["polynomial", "real_shift", "conjugate_pair", "aaa_rational"]
TARGET_TOL = 1e-6


def run_case(
    case_name: str,
    n_grid: int,
    source_type: str,
    alpha: float,
    t_final: float,
    n_times: int,
    curve_ks: List[int],
    search_k_max: int,
    search_step: int = 2,
    n_shifts: int = 6,
    ref_cache: Optional[Dict] = None,
) -> Dict:
    """Run one complete benchmark case against exact eigh ground truth."""
    A = build_laplacian_2d(n_grid)
    times = np.linspace(t_final / n_times, t_final, n_times)
    if source_type == "smooth_gaussian":
        u0, v0 = make_smooth_gaussian_source(n_grid)
    elif source_type == "white_noise":
        u0, v0 = make_white_noise_source(n_grid, seed=42)
    else:
        raise ValueError(f"Unknown source_type: {source_type}")

    if ref_cache is not None and n_grid in ref_cache:
        evals, evecs, eigh_time = ref_cache[n_grid]
        t1 = time.perf_counter()
        omega = evals ** (0.5 * alpha)
        cu0, cv0 = evecs.T @ u0, evecs.T @ v0
        wt = omega[:, None] * times[None, :]
        c, s = np.cos(wt), np.sin(wt)
        U_ex = evecs @ (c * cu0[:, None] + (s / omega[:, None]) * cv0[:, None])
        V_ex = evecs @ (-(omega[:, None] * s) * cu0[:, None] + c * cv0[:, None])
        eval_time = time.perf_counter() - t1
    else:
        ref = solve_exact_eigh(A, u0, v0, times, alpha)
        evals, evecs = ref["evals"], ref["evecs"]
        eigh_time, eval_time = ref["eigh_time"], ref["eval_time"]
        U_ex, V_ex = ref["U"], ref["V"]
        if ref_cache is not None:
            ref_cache[n_grid] = (evals, evecs, eigh_time)

    lmin, lmax = float(evals[0]), float(evals[-1])
    dphi = float(t_final * (lmax ** (0.5 * alpha) - lmin ** (0.5 * alpha)))
    nyquist_half_cycles = float(dphi / np.pi)
    B = np.column_stack([u0, v0])

    print(
        f"\n=== {case_name} (N={n_grid}x{n_grid}, n={n_grid*n_grid}, "
        f"eigh={eigh_time:.3f}s, dphi={dphi:.1f} rad, dphi/pi={nyquist_half_cycles:.1f}) ==="
    )

    method_results: Dict[str, Dict] = {}
    for method in METHODS:
        full_k = max(search_k_max, max(curve_ks))
        basis_full = build_rational_krylov_basis(
            A=A,
            B=B,
            method=method,
            k_max=full_k,
            lmin=lmin,
            lmax=lmax,
            alpha=alpha,
            t_ref=t_final,
            n_shifts=n_shifts,
        )
        Q_full = basis_full["Q"]
        assert basis_full["orth_err"] < 1e-11, (
            f"Orthogonality violation in {case_name}/{method}: {basis_full['orth_err']}"
        )

        # Evaluate convergence curve at requested ks
        curve = []
        for k in curve_ks:
            k_eff = min(k, Q_full.shape[1])
            red = solve_reduced_wave(A, Q_full[:, :k_eff], u0, v0, times, alpha)
            e_eng = prefix_energy_error(red["U"], red["V"], U_ex, V_ex, evals, evecs, alpha)
            e_l2 = prefix_l2_error(red["U"], red["V"], U_ex, V_ex)
            curve.append(
                {
                    "k": int(k_eff),
                    "energy_err": e_eng,
                    "l2_err": e_l2,
                }
            )

        # Find minimum k <= search_k_max reaching TARGET_TOL (1e-6)
        k_hit: Optional[int] = None
        for k in range(2, min(search_k_max, Q_full.shape[1]) + 1, search_step):
            red = solve_reduced_wave(A, Q_full[:, :k], u0, v0, times, alpha)
            e_eng = prefix_energy_error(red["U"], red["V"], U_ex, V_ex, evals, evecs, alpha)
            if e_eng <= TARGET_TOL:
                k_hit = int(k)
                break

        # Fresh timing at k_hit (or at max(curve_ks) if target not reached within search_k_max)
        k_bench = k_hit if k_hit is not None else int(max(curve_ks))
        timed_basis = build_rational_krylov_basis(
            A=A,
            B=B,
            method=method,
            k_max=k_bench,
            lmin=lmin,
            lmax=lmax,
            alpha=alpha,
            t_ref=t_final,
            n_shifts=n_shifts,
        )
        timed_red = solve_reduced_wave(A, timed_basis["Q"], u0, v0, times, alpha)
        bench_energy_err = prefix_energy_error(
            timed_red["U"], timed_red["V"], U_ex, V_ex, evals, evecs, alpha
        )
        bench_l2_err = prefix_l2_error(timed_red["U"], timed_red["V"], U_ex, V_ex)

        setup_plus_proj = timed_basis["setup_time"] + timed_red["proj_time"]
        total_time = setup_plus_proj + timed_red["query_time"]

        entry = {
            "reached_1e6": k_hit is not None,
            "k_hit_1e6": k_hit,
            "k_bench": k_bench,
            "lu_count": int(timed_basis["lu_count"]),
            "orth_err": float(timed_basis["orth_err"]),
            "orth_err_full": float(basis_full["orth_err"]),
            "setup_time_s": float(timed_basis["setup_time"]),
            "proj_time_s": float(timed_red["proj_time"]),
            "query_time_s": float(timed_red["query_time"]),
            "setup_plus_query_s": float(total_time),
            "energy_err_at_bench": float(bench_energy_err),
            "l2_err_at_bench": float(bench_l2_err),
            "curve": curve,
        }
        if timed_basis["aaa_meta"] is not None:
            meta = timed_basis["aaa_meta"]
            entry["aaa_meta"] = {
                "aaa_fit_err": meta["aaa_fit_err"],
                "aaa_time_s": meta["aaa_time"],
                "n_raw_poles": meta["n_raw_poles"],
                "n_real_selected": meta["n_real_selected"],
                "n_cplx_pairs_selected": meta["n_cplx_pairs_selected"],
                "real_poles": meta["real_poles"],
                "cplx_poles": meta["cplx_poles"],
            }
        method_results[method] = entry

        hit_str = f"k_hit={k_hit:3d}" if k_hit is not None else f"NO HIT (k<={search_k_max})"
        print(
            f"  {method:15s} | {hit_str:20s} | LUs={timed_basis['lu_count']:2d} | "
            f"setup+query={total_time*1e3:7.2f} ms | "
            f"E_err={bench_energy_err:.2e} | L2_err={bench_l2_err:.2e} | "
            f"orth={timed_basis['orth_err']:.1e}"
        )

    return {
        "case_name": case_name,
        "n_grid": n_grid,
        "n_dof": n_grid * n_grid,
        "source_type": source_type,
        "alpha": alpha,
        "t_final": t_final,
        "n_times": n_times,
        "lmin": lmin,
        "lmax": lmax,
        "condition_number": float(lmax / lmin),
        "phase_span_rad": dphi,
        "nyquist_half_cycles_per_vec": nyquist_half_cycles,
        "exact_eigh_time_s": float(eigh_time),
        "exact_eval_time_s": float(eval_time),
        "methods": method_results,
    }


def main() -> None:
    print("Running mandatory P0 unit tests...")
    unit_tests = run_unit_tests()
    print("Unit tests PASSED:", json.dumps(unit_tests, indent=2))

    alpha = 1.5
    t_final = 0.10
    n_times = 20
    ref_cache: Dict = {}

    cases = {}
    cases["case_A_smooth_24x24"] = run_case(
        case_name="Case A1: Smooth Dirichlet-Compatible Gaussian (24x24)",
        n_grid=24,
        source_type="smooth_gaussian",
        alpha=alpha,
        t_final=t_final,
        n_times=n_times,
        curve_ks=[12, 20, 28, 36, 44, 52, 60, 72],
        search_k_max=96,
        search_step=2,
        n_shifts=6,
        ref_cache=ref_cache,
    )

    cases["case_A_smooth_48x48"] = run_case(
        case_name="Case A2: Smooth Dirichlet-Compatible Gaussian (48x48)",
        n_grid=48,
        source_type="smooth_gaussian",
        alpha=alpha,
        t_final=t_final,
        n_times=n_times,
        curve_ks=[16, 24, 32, 44, 56, 72, 88, 108, 128],
        search_k_max=160,
        search_step=2,
        n_shifts=6,
        ref_cache=ref_cache,
    )

    cases["case_B_noise_24x24"] = run_case(
        case_name="Case B1: Full-Spectrum Spatial White Noise (24x24)",
        n_grid=24,
        source_type="white_noise",
        alpha=alpha,
        t_final=t_final,
        n_times=n_times,
        curve_ks=[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110],
        search_k_max=180,
        search_step=2,
        n_shifts=6,
        ref_cache=ref_cache,
    )

    cases["case_B_noise_48x48"] = run_case(
        case_name="Case B2: Full-Spectrum Spatial White Noise Diagnostic (48x48)",
        n_grid=48,
        source_type="white_noise",
        alpha=alpha,
        t_final=t_final,
        n_times=n_times,
        curve_ks=[40, 80, 120, 160, 200],
        search_k_max=220,
        search_step=4,
        n_shifts=6,
        ref_cache=ref_cache,
    )

    output = {
        "metadata": {
            "date": "2026-12-14",
            "version": "v2",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "env_threads": {
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            },
            "target_energy_tol": TARGET_TOL,
            "alpha": alpha,
            "t_final": t_final,
            "n_times": n_times,
        },
        "unit_tests": unit_tests,
        "cases": cases,
    }

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print("\nSaved benchmark results to results.json")


if __name__ == "__main__":
    main()
