"""
02_fractional-wave-bases (v3) benchmark runner.
Enforces single-threaded BLAS, runs mandatory v3 unit tests (||Q^T Q - I||_F < 1e-13),
and systematically maps the real wall-clock crossover regime across:
  - Grids: 24x24 (kappa=253), 48x48 (kappa=973), 80x80 (kappa=2658)
  - Times: T in {0.10, 0.50}
  - Initial states: smooth_gaussian, white_noise, local_singular
  - Methods: polynomial, real_shift, conjugate_pair, aaa_rational,
             v3_hybrid_reused, v3_auto

Outputs structured metrics to results.json.
"""

from __future__ import annotations

import json
import os
import platform
import time
from typing import Dict, List, Optional

# Enforce single-threaded BLAS before importing numpy/scipy
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import scipy

from improved_algo import (
    build_laplacian_2d,
    build_rational_krylov_basis,
    make_local_singular_source,
    make_smooth_gaussian_source,
    make_white_noise_source,
    prefix_energy_error_dst,
    prefix_l2_error,
    run_unit_tests,
    solve_exact_dst,
    solve_reduced_wave,
)

METHODS = [
    "polynomial",
    "real_shift",
    "conjugate_pair",
    "aaa_rational",
    "v3_hybrid_reused",
    "v3_auto",
]
TARGET_TOL = 1e-6
ORTH_TOL = 1e-13


def find_k_hit_coarse_to_fine(
    A,
    Q_full: np.ndarray,
    u0: np.ndarray,
    v0: np.ndarray,
    times: np.ndarray,
    alpha: float,
    U_ex: np.ndarray,
    V_ex: np.ndarray,
    evals_dst: np.ndarray,
    cU_ex: np.ndarray,
    n_grid: int,
    search_k_max: int,
    search_step: int = 2,
) -> Optional[int]:
    """
    Find the smallest k <= search_k_max (in multiples of search_step) where
    exact physical Hamiltonian energy error <= TARGET_TOL, using coarse-to-fine
    bracketing for speed without losing step-2 precision.
    """
    max_k = min(search_k_max, Q_full.shape[1])
    coarse_step = max(search_step, 16)

    def eval_err(k: int) -> float:
        red = solve_reduced_wave(A, Q_full[:, :k], u0, v0, times, alpha)
        return prefix_energy_error_dst(
            red["U"], red["V"], U_ex, V_ex, evals_dst, n_grid, alpha, cU_exact=cU_ex
        )

    # Coarse scan
    coarse_ks = list(range(coarse_step, max_k + 1, coarse_step))
    if not coarse_ks or coarse_ks[-1] != max_k:
        coarse_ks.append(max_k)

    bracket_lo = search_step
    bracket_hi: Optional[int] = None
    for kc in coarse_ks:
        if eval_err(kc) <= TARGET_TOL:
            bracket_hi = kc
            break
        bracket_lo = kc + search_step

    if bracket_hi is None:
        return None

    # Fine scan inside [bracket_lo, bracket_hi]
    for kf in range(bracket_lo, bracket_hi + 1, search_step):
        if eval_err(kf) <= TARGET_TOL:
            return int(kf)
    return int(bracket_hi)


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
) -> Dict:
    """Run one complete benchmark case against exact DST-I ground truth."""
    A = build_laplacian_2d(n_grid)
    times = np.linspace(t_final / n_times, t_final, n_times)
    if source_type == "smooth_gaussian":
        u0, v0 = make_smooth_gaussian_source(n_grid)
    elif source_type == "white_noise":
        u0, v0 = make_white_noise_source(n_grid, seed=42)
    elif source_type == "local_singular":
        u0, v0 = make_local_singular_source(n_grid)
    else:
        raise ValueError(f"Unknown source_type: {source_type}")

    ref = solve_exact_dst(n_grid, u0, v0, times, alpha)
    evals_dst = ref["evals"]
    U_ex, V_ex, cU_ex = ref["U"], ref["V"], ref["cU"]
    lmin, lmax = float(evals_dst.min()), float(evals_dst.max())
    kappa = float(lmax / lmin)
    dphi = float(t_final * (lmax ** (0.5 * alpha) - lmin ** (0.5 * alpha)))
    nyquist_half_cycles = float(dphi / np.pi)
    B = np.column_stack([u0, v0])

    print(
        f"\n=== {case_name} (N={n_grid}x{n_grid}, n={n_grid*n_grid}, "
        f"kappa={kappa:.1f}, T={t_final:.2f}, dphi={dphi:.1f} rad) ==="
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
        assert basis_full["orth_err"] < ORTH_TOL, (
            f"Orthogonality violation in {case_name}/{method}: {basis_full['orth_err']}"
        )

        # Evaluate convergence curve at requested ks
        curve = []
        for k in curve_ks:
            k_eff = min(k, Q_full.shape[1])
            red = solve_reduced_wave(A, Q_full[:, :k_eff], u0, v0, times, alpha)
            e_eng = prefix_energy_error_dst(
                red["U"], red["V"], U_ex, V_ex, evals_dst, n_grid, alpha, cU_exact=cU_ex
            )
            e_l2 = prefix_l2_error(red["U"], red["V"], U_ex, V_ex)
            curve.append({"k": int(k_eff), "energy_err": e_eng, "l2_err": e_l2})

        # Find minimum k <= search_k_max reaching TARGET_TOL (1e-6)
        k_hit = find_k_hit_coarse_to_fine(
            A=A,
            Q_full=Q_full,
            u0=u0,
            v0=v0,
            times=times,
            alpha=alpha,
            U_ex=U_ex,
            V_ex=V_ex,
            evals_dst=evals_dst,
            cU_ex=cU_ex,
            n_grid=n_grid,
            search_k_max=search_k_max,
            search_step=search_step,
        )

        # Fresh timing at k_bench (median of 3 runs across all grid sizes)
        k_bench = k_hit if k_hit is not None else int(search_k_max)
        n_reps = 3
        runs = []
        for _ in range(n_reps):
            tb = build_rational_krylov_basis(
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
            assert tb["orth_err"] < ORTH_TOL, (
                f"Bench orthogonality violation in {case_name}/{method}: {tb['orth_err']}"
            )
            tr = solve_reduced_wave(A, tb["Q"], u0, v0, times, alpha)
            tot = tb["setup_time"] + tr["proj_time"] + tr["query_time"]
            runs.append((tot, tb, tr))

        runs.sort(key=lambda x: x[0])
        median_total = float(np.median([r[0] for r in runs]))
        _, timed_basis, timed_red = runs[len(runs) // 2]
        bench_energy_err = prefix_energy_error_dst(
            timed_red["U"],
            timed_red["V"],
            U_ex,
            V_ex,
            evals_dst,
            n_grid,
            alpha,
            cU_exact=cU_ex,
        )
        bench_l2_err = prefix_l2_error(timed_red["U"], timed_red["V"], U_ex, V_ex)

        entry: Dict = {
            "reached_1e6": k_hit is not None,
            "k_hit_1e6": k_hit,
            "k_bench": k_bench,
            "lu_count": int(timed_basis["lu_count"]),
            "orth_err": float(timed_basis["orth_err"]),
            "orth_err_full": float(basis_full["orth_err"]),
            "setup_time_s": float(timed_basis["setup_time"]),
            "proj_time_s": float(timed_red["proj_time"]),
            "query_time_s": float(timed_red["query_time"]),
            "setup_plus_query_s": float(median_total),
            "energy_err_at_bench": float(bench_energy_err),
            "l2_err_at_bench": float(bench_l2_err),
            "curve": curve,
        }
        if timed_basis.get("aaa_meta") is not None:
            meta = timed_basis["aaa_meta"]
            entry["aaa_meta"] = {
                "aaa_fit_err": meta["aaa_fit_err"],
                "aaa_time_s": meta["aaa_time"],
                "n_raw_poles": meta["n_raw_poles"],
                "n_real_selected": meta["n_real_selected"],
                "n_cplx_pairs_selected": meta["n_cplx_pairs_selected"],
            }
        if timed_basis.get("v3_meta") is not None:
            entry["v3_meta"] = timed_basis["v3_meta"]

        method_results[method] = entry

        hit_str = f"k_hit={k_hit:3d}" if k_hit is not None else f"NO HIT (k<={search_k_max})"
        extra = ""
        if method == "v3_auto" and timed_basis.get("v3_meta"):
            vm = timed_basis["v3_meta"]
            extra = f" | pick={vm['selected_strategy']} (rho_hi={vm['high_freq_energy_ratio']:.3f})"
        print(
            f"  {method:17s} | {hit_str:20s} | LUs={timed_basis['lu_count']:2d} | "
            f"total={median_total*1e3:7.2f} ms | E_err={bench_energy_err:.2e} | "
            f"orth={timed_basis['orth_err']:.1e}{extra}"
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
        "condition_number": kappa,
        "phase_span_rad": dphi,
        "nyquist_half_cycles_per_vec": nyquist_half_cycles,
        "exact_dst_time_s": float(ref["dst_time"]),
        "methods": method_results,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("Running mandatory v3 unit tests (||Q^T Q - I||_F < 1e-13)...")
    unit_tests = run_unit_tests()
    print("Unit tests PASSED:", json.dumps(unit_tests, indent=2))

    alpha = 1.5
    n_times = 20

    cases = {}

    # --- Smooth Gaussian across (24x24, 48x48, 80x80) x (T=0.10, T=0.50) ---
    cases["smooth_24x24_T010"] = run_case(
        case_name="Smooth Gaussian (24x24, T=0.10)",
        n_grid=24,
        source_type="smooth_gaussian",
        alpha=alpha,
        t_final=0.10,
        n_times=n_times,
        curve_ks=[16, 32, 48, 64, 80],
        search_k_max=96,
        search_step=2,
    )

    cases["smooth_24x24_T050"] = run_case(
        case_name="Smooth Gaussian (24x24, T=0.50)",
        n_grid=24,
        source_type="smooth_gaussian",
        alpha=alpha,
        t_final=0.50,
        n_times=n_times,
        curve_ks=[40, 80, 120, 160, 200],
        search_k_max=220,
        search_step=2,
    )

    cases["smooth_48x48_T010"] = run_case(
        case_name="Smooth Gaussian (48x48, T=0.10)",
        n_grid=48,
        source_type="smooth_gaussian",
        alpha=alpha,
        t_final=0.10,
        n_times=n_times,
        curve_ks=[32, 64, 96, 128, 150],
        search_k_max=160,
        search_step=2,
    )

    cases["smooth_48x48_T050"] = run_case(
        case_name="Smooth Gaussian (48x48, T=0.50)",
        n_grid=48,
        source_type="smooth_gaussian",
        alpha=alpha,
        t_final=0.50,
        n_times=n_times,
        curve_ks=[80, 140, 200, 260, 320],
        search_k_max=340,
        search_step=2,
    )

    cases["smooth_80x80_T010"] = run_case(
        case_name="Smooth Gaussian (80x80, T=0.10)",
        n_grid=80,
        source_type="smooth_gaussian",
        alpha=alpha,
        t_final=0.10,
        n_times=n_times,
        curve_ks=[40, 80, 120, 160, 200, 240],
        search_k_max=260,
        search_step=2,
    )

    cases["smooth_80x80_T050"] = run_case(
        case_name="Smooth Gaussian (80x80, T=0.50)",
        n_grid=80,
        source_type="smooth_gaussian",
        alpha=alpha,
        t_final=0.50,
        n_times=n_times,
        curve_ks=[80, 160, 240, 300, 360],
        search_k_max=360,
        search_step=4,
    )

    # --- Rough: Spatial White Noise (24x24, 48x48, T=0.10) ---
    cases["white_noise_24x24_T010"] = run_case(
        case_name="White Noise (24x24, T=0.10)",
        n_grid=24,
        source_type="white_noise",
        alpha=alpha,
        t_final=0.10,
        n_times=n_times,
        curve_ks=[20, 40, 60, 80, 100, 120],
        search_k_max=160,
        search_step=2,
    )

    cases["white_noise_48x48_T010"] = run_case(
        case_name="White Noise (48x48, T=0.10)",
        n_grid=48,
        source_type="white_noise",
        alpha=alpha,
        t_final=0.10,
        n_times=n_times,
        curve_ks=[40, 80, 120, 160, 200],
        search_k_max=220,
        search_step=4,
    )

    # --- Rough: Localized Singular (Discontinuous Disk + Cusp, 48x48 & 80x80, T=0.10) ---
    cases["local_singular_48x48_T010"] = run_case(
        case_name="Localized Singular (48x48, T=0.10)",
        n_grid=48,
        source_type="local_singular",
        alpha=alpha,
        t_final=0.10,
        n_times=n_times,
        curve_ks=[40, 80, 120, 160, 200],
        search_k_max=220,
        search_step=4,
    )

    cases["local_singular_80x80_T010"] = run_case(
        case_name="Localized Singular (80x80, T=0.10)",
        n_grid=80,
        source_type="local_singular",
        alpha=alpha,
        t_final=0.10,
        n_times=n_times,
        curve_ks=[80, 160, 240, 320],
        search_k_max=340,
        search_step=4,
    )

    total_wall = time.perf_counter() - t_start
    output = {
        "metadata": {
            "date": "2026-12-15",
            "version": "v3",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "env_threads": {
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            },
            "target_energy_tol": TARGET_TOL,
            "orthogonality_tol": ORTH_TOL,
            "timing_reps": 3,
            "timing_aggregation": "median",
            "alpha": alpha,
            "n_times": n_times,
            "total_benchmark_wall_s": float(total_wall),
        },
        "unit_tests": unit_tests,
        "cases": cases,
    }

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved v3 benchmark results to results.json (total wall time: {total_wall:.1f}s)")


if __name__ == "__main__":
    main()
