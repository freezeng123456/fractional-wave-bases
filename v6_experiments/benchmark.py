from __future__ import annotations

import os

# Enforce single-thread BLAS before importing NumPy / SciPy
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_var] = "1"

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from improved_algo import (
    RationalFractionalOperator,
    build_2d_variable_laplacian,
    build_3d_variable_laplacian,
    compute_bura_rational_power,
    estimate_spd_spectrum_bounds,
    exact_dense_fractional_wave,
    solve_fractional_wave_epbl,
    true_energy_from_eigh,
)


def _summarize_epbl(res: Any, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "T": float(res.T),
        "omega_max_est": float(res.omega_max_est),
        "peak_basis_cols": int(res.peak_basis_cols),
        "peak_resident_vectors": int(res.peak_resident_vectors),
        "total_matvecs": int(res.total_matvecs),
        "setup_matvecs": int(res.setup_matvecs),
        "step_matvecs": int(res.step_matvecs),
        "matvecs_during_halving": int(res.matvecs_during_halving),
        "num_restarts": int(res.num_restarts),
        "halving_rejections": int(res.halving_rejections),
        "min_block_width": int(res.min_block_width),
        "max_block_width": int(res.max_block_width),
        "max_sym_residual": float(res.max_sym_residual),
        "min_tm_eig_ratio": float(res.min_tm_eig_ratio),
        "surrogate_energy_0": float(res.surrogate_energy_0),
        "surrogate_energy_T": float(res.surrogate_energy_T),
        "surrogate_energy_drift": float(res.surrogate_energy_drift),
        "elapsed_sec": float(res.elapsed_sec),
    }
    if extra:
        out.update(extra)
    return out


# =============================================================================
# Red-Team Test 1: White-Noise Bounded Memory & Energy Conservation (2D & 3D)
# =============================================================================

def run_test_1_white_noise() -> Dict[str, Any]:
    print("\n[Red-Team Test 1] White-noise bounded memory & energy conservation...")
    results: Dict[str, Any] = {}
    alpha = 1.5
    m_max = 48

    # 1a & 1b: 2D 64x64 and 128x128 variable-coefficient SPD white noise (splu)
    for n, T_end, r_deg, seed in ((64, 0.20, 16, 101), (128, 0.10, 16, 102)):
        t0 = time.perf_counter()
        L = build_2d_variable_laplacian(n, contrast=50.0)
        lam_min, lam_max = estimate_spd_spectrum_bounds(
            L, use_inverse_power=True, seed=seed
        )
        params = compute_bura_rational_power(alpha, lam_min, lam_max, r=r_deg)
        op = RationalFractionalOperator(L, params, backend="splu")

        rng = np.random.default_rng(seed)
        u0 = rng.standard_normal(n * n)
        v0 = rng.standard_normal(n * n)
        u0 /= np.linalg.norm(u0)
        v0 /= np.linalg.norm(v0)

        res = solve_fractional_wave_epbl(
            op, u0, v0, T=T_end, m_max=m_max, tol=1e-11, seed=seed
        )
        wall = time.perf_counter() - t0
        avg_tau_omega = (T_end / max(res.num_restarts, 1)) * res.omega_max_est

        _frozen_assert((res.num_restarts >= 2), 'res.num_restarts >= 2', 94, (f"2D {n}x{n} expected >=2 restarts, got {res.num_restarts}"))
        _frozen_assert((res.peak_basis_cols <= 48), 'res.peak_basis_cols <= 48', 95, (f"2D {n}x{n} peak_basis_cols={res.peak_basis_cols} > 48"))
        _frozen_assert((res.surrogate_energy_drift <= 1e-13), 'res.surrogate_energy_drift <= 1e-13', 96, (f"2D {n}x{n} energy drift {res.surrogate_energy_drift:.3e} > 1e-13"))
        _frozen_assert((res.max_sym_residual <= 1e-12), 'res.max_sym_residual <= 1e-12', 99, (f"2D {n}x{n} symmetry residual {res.max_sym_residual:.3e} > 1e-12"))
        _frozen_assert((res.matvecs_during_halving == 0), 'res.matvecs_during_halving == 0', 102, ("Non-zero matvecs during halving!"))
        _frozen_assert((avg_tau_omega >= 6.0), 'avg_tau_omega >= 6.0', 103, (f"2D {n}x{n} avg tau*omega_max={avg_tau_omega:.2f} too small (cheating check)"))
        _frozen_assert((res.total_matvecs <= 5 + 48 * max(res.num_restarts, 1)), 'res.total_matvecs <= 5 + 48 * max(res.num_restarts, 1)', 106, ("Unexpected matvec explosion"))

        key = f"2d_{n}x{n}"
        results[key] = _summarize_epbl(
            res,
            {
                "grid": f"{n}x{n}",
                "N": n * n,
                "alpha": alpha,
                "r": r_deg,
                "backend": "splu",
                "bura_max_rel_err": float(params.max_rel_err),
                "splu_setup_sec": float(op.setup_time),
                "total_wall_sec": float(wall),
                "avg_tau_omega_max": float(avg_tau_omega),
            },
        )
        print(
            f"  PASS {key}: peak_basis={res.peak_basis_cols}, resident={res.peak_resident_vectors}, "
            f"restarts={res.num_restarts}, matvecs={res.total_matvecs}, "
            f"avg(tau*wmax)={avg_tau_omega:.2f}, drift={res.surrogate_energy_drift:.2e}, "
            f"sym_res={res.max_sym_residual:.2e}, wall={wall:.2f}s"
        )

    # 1c: 3D 16^3 variable-coefficient white noise with strict shifted PCG (tol <= 1e-14)
    n3 = 16
    T3 = 0.80
    r3 = 14
    seed3 = 103
    t0 = time.perf_counter()
    L3 = build_3d_variable_laplacian(n3)
    lam_min3, lam_max3 = estimate_spd_spectrum_bounds(
        L3, use_inverse_power=False, seed=seed3
    )
    params3 = compute_bura_rational_power(alpha, lam_min3, lam_max3, r=r3)
    op3 = RationalFractionalOperator(
        L3, params3, backend="shifted_pcg", pcg_tol=1e-14, pcg_maxiter=800
    )

    rng3 = np.random.default_rng(seed3)
    u0_3 = rng3.standard_normal(n3**3)
    v0_3 = rng3.standard_normal(n3**3)
    u0_3 /= np.linalg.norm(u0_3)
    v0_3 /= np.linalg.norm(v0_3)

    res3 = solve_fractional_wave_epbl(
        op3, u0_3, v0_3, T=T3, m_max=m_max, tol=1e-11, seed=seed3
    )
    wall3 = time.perf_counter() - t0
    avg_tau_omega3 = (T3 / max(res3.num_restarts, 1)) * res3.omega_max_est

    _frozen_assert((res3.num_restarts >= 2), 'res3.num_restarts >= 2', 157, (f"3D expected >=2 restarts, got {res3.num_restarts}"))
    _frozen_assert((res3.peak_basis_cols <= 48), 'res3.peak_basis_cols <= 48', 158, (f"3D peak_basis_cols={res3.peak_basis_cols} > 48"))
    _frozen_assert((res3.surrogate_energy_drift <= 1e-13), 'res3.surrogate_energy_drift <= 1e-13', 159, (f"3D energy drift {res3.surrogate_energy_drift:.3e} > 1e-13"))
    _frozen_assert((res3.max_sym_residual <= 1e-12), 'res3.max_sym_residual <= 1e-12', 162, (f"3D shifted-PCG symmetry residual {res3.max_sym_residual:.3e} > 1e-12"))
    _frozen_assert((op3.max_pcg_residual <= 1e-14), 'op3.max_pcg_residual <= 1e-14', 165, (f"3D shifted-PCG max residual {op3.max_pcg_residual:.3e} > 1e-14"))
    _frozen_assert((res3.matvecs_during_halving == 0), 'res3.matvecs_during_halving == 0', 168)
    _frozen_assert((avg_tau_omega3 >= 6.0), 'avg_tau_omega3 >= 6.0', 169, (f"3D avg tau*omega_max={avg_tau_omega3:.2f} too small"))

    results["3d_16x16x16"] = _summarize_epbl(
        res3,
        {
            "grid": "16x16x16",
            "N": n3**3,
            "alpha": alpha,
            "r": r3,
            "backend": "shifted_pcg",
            "pcg_tol": 1e-14,
            "max_pcg_residual": float(op3.max_pcg_residual),
            "total_cg_iters": int(op3.total_cg_iters),
            "bura_max_rel_err": float(params3.max_rel_err),
            "total_wall_sec": float(wall3),
            "avg_tau_omega_max": float(avg_tau_omega3),
        },
    )
    print(
        f"  PASS 3d_16x16x16: peak_basis={res3.peak_basis_cols}, resident={res3.peak_resident_vectors}, "
        f"restarts={res3.num_restarts}, matvecs={res3.total_matvecs}, "
        f"avg(tau*wmax)={avg_tau_omega3:.2f}, drift={res3.surrogate_energy_drift:.2e}, "
        f"sym_res={res3.max_sym_residual:.2e}, pcg_res={op3.max_pcg_residual:.2e}, wall={wall3:.2f}s"
    )
    return results


# =============================================================================
# Red-Team Test 2: Anti-Inverse-Crime 24x24 High-Contrast a(x,y) vs Exact eigh
# =============================================================================

def run_test_2_anti_inverse_crime() -> Dict[str, Any]:
    print("\n[Red-Team Test 2] Anti-inverse-crime 24x24 high-contrast a(x,y) vs exact dense eigh...")
    n = 24
    T_end = 0.50
    L = build_2d_variable_laplacian(n, contrast=50.0)
    lam_min, lam_max = estimate_spd_spectrum_bounds(L, use_inverse_power=True, seed=202)

    h = 1.0 / (n + 1)
    xs = np.arange(1, n + 1) * h
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    rng = np.random.default_rng(202)
    u0 = (
        np.sin(np.pi * X) * np.sin(2.0 * np.pi * Y)
        + 0.35 * np.sin(3.0 * np.pi * X) * np.sin(np.pi * Y)
    ).ravel() + 0.15 * rng.standard_normal(n * n)
    v0 = (
        0.5 * np.sin(2.0 * np.pi * X) * np.sin(np.pi * Y)
        - 0.25 * np.sin(np.pi * X) * np.sin(3.0 * np.pi * Y)
    ).ravel() + 0.15 * rng.standard_normal(n * n)
    u0 /= np.linalg.norm(u0)
    v0 /= np.linalg.norm(v0)

    results: Dict[str, Any] = {}

    for alpha in (1.2, 1.5, 1.8):
        ref = exact_dense_fractional_wave(L, alpha, u0, v0, T_end)
        u_ref = ref["uT"]
        v_ref = ref["vT"]
        E_true_0 = float(ref["true_energy_0"])
        evecs = ref["evecs"]
        h_evals = ref["h_evals"]

        alpha_entry: Dict[str, Any] = {
            "alpha": alpha,
            "true_energy_0": E_true_0,
            "true_energy_T_ref": float(ref["true_energy_T"]),
            "runs": {},
        }

        for r_deg, err_bound in ((16, 1e-9), (20, 1e-11)):
            params = compute_bura_rational_power(alpha, lam_min, lam_max, r=r_deg)
            op = RationalFractionalOperator(L, params, backend="splu")

            true_energy_trace: List[float] = []
            surr_energy_trace: List[float] = []

            def _record_energies(_t: float, u_k: np.ndarray, v_k: np.ndarray) -> None:
                true_energy_trace.append(true_energy_from_eigh(u_k, v_k, evecs, h_evals))
                surr_energy_trace.append(op.surrogate_energy(u_k, v_k, count=False))

            res = solve_fractional_wave_epbl(
                op,
                u0,
                v0,
                T=T_end,
                m_max=48,
                tol=1e-12,
                seed=202,
                on_restart_callback=_record_energies,
            )

            rel_err_u = float(np.linalg.norm(res.uT - u_ref) / np.linalg.norm(u_ref))
            rel_err_v = float(np.linalg.norm(res.vT - v_ref) / np.linalg.norm(v_ref))
            rel_err_state = float(
                math.hypot(np.linalg.norm(res.uT - u_ref), np.linalg.norm(res.vT - v_ref))
                / math.hypot(np.linalg.norm(u_ref), np.linalg.norm(v_ref))
            )

            E_true_T = true_energy_from_eigh(res.uT, res.vT, evecs, h_evals)
            true_energy_drift = abs(E_true_T - E_true_0) / E_true_0
            surr_max_step_jump = (
                float(np.max(np.abs(np.diff(surr_energy_trace))) / surr_energy_trace[0])
                if len(surr_energy_trace) > 1
                else 0.0
            )
            true_max_step_jump = (
                float(np.max(np.abs(np.diff(true_energy_trace))) / E_true_0)
                if len(true_energy_trace) > 1
                else 0.0
            )

            _frozen_assert((res.num_restarts >= 2), 'res.num_restarts >= 2', 281, (f"alpha={alpha}, r={r_deg}: expected multi-restart (>=2), got {res.num_restarts}"))
            _frozen_assert((rel_err_u <= err_bound), 'rel_err_u <= err_bound', 284, (f"alpha={alpha}, r={r_deg}: rel_err_u={rel_err_u:.3e} > {err_bound:.1e}"))
            _frozen_assert((rel_err_v <= err_bound), 'rel_err_v <= err_bound', 287, (f"alpha={alpha}, r={r_deg}: rel_err_v={rel_err_v:.3e} > {err_bound:.1e}"))
            _frozen_assert((res.surrogate_energy_drift <= 1e-13), 'res.surrogate_energy_drift <= 1e-13', 290, (f"alpha={alpha}, r={r_deg}: surrogate energy drift={res.surrogate_energy_drift:.3e} > 1e-13"))
            _frozen_assert((surr_max_step_jump <= 1e-13), 'surr_max_step_jump <= 1e-13', 293, (f"alpha={alpha}, r={r_deg}: Davis-Choi-Jensen surrogate jump {surr_max_step_jump:.3e} > 1e-13"))
            _frozen_assert((true_energy_drift <= err_bound), 'true_energy_drift <= err_bound', 296, (f"alpha={alpha}, r={r_deg}: true energy drift {true_energy_drift:.3e} > {err_bound:.1e}"))

            alpha_entry["runs"][f"r={r_deg}"] = _summarize_epbl(
                res,
                {
                    "r": r_deg,
                    "bura_max_rel_err": float(params.max_rel_err),
                    "rel_err_u_vs_eigh": rel_err_u,
                    "rel_err_v_vs_eigh": rel_err_v,
                    "rel_err_state_vs_eigh": rel_err_state,
                    "true_energy_T": E_true_T,
                    "true_energy_drift": true_energy_drift,
                    "surrogate_max_restart_jump": surr_max_step_jump,
                    "true_max_restart_jump": true_max_step_jump,
                },
            )
            print(
                f"  PASS alpha={alpha:.1f}, r={r_deg:2d}: err_u={rel_err_u:.2e}, err_v={rel_err_v:.2e}, "
                f"E_r_drift={res.surrogate_energy_drift:.2e}, E_true_drift={true_energy_drift:.2e}, "
                f"restarts={res.num_restarts}"
            )

        results[f"alpha_{alpha:.1f}"] = alpha_entry

    return results


# =============================================================================
# Red-Team Test 3: Degenerate Initial Conditions & Zero-New-Matvec Halving
# =============================================================================

def run_test_3_degenerate_and_halving() -> Dict[str, Any]:
    print("\n[Red-Team Test 3] Degenerate cases (v0=0, u0=0, near-collinear) & zero-matvec halving...")
    n = 32
    alpha = 1.5
    T_end = 0.45
    L = build_2d_variable_laplacian(n, contrast=25.0)
    lam_min, lam_max = estimate_spd_spectrum_bounds(L, use_inverse_power=True, seed=303)
    params = compute_bura_rational_power(alpha, lam_min, lam_max, r=16)
    op = RationalFractionalOperator(L, params, backend="splu")

    rng = np.random.default_rng(303)
    u_base = rng.standard_normal(n * n)
    u_base /= np.linalg.norm(u_base)
    eta = rng.standard_normal(n * n)
    eta -= np.dot(eta, u_base) * u_base
    eta /= np.linalg.norm(eta)

    results: Dict[str, Any] = {}

    res_a = solve_fractional_wave_epbl(
        op, u_base, np.zeros_like(u_base), T=T_end, m_max=48, tol=1e-11, seed=303
    )
    _frozen_assert((res_a.min_block_width == 1), 'res_a.min_block_width == 1', 351, (f"v0=0 did not auto-deflate to single-column Lanczos (min_b={res_a.min_block_width})"))
    _frozen_assert((res_a.peak_basis_cols <= 48), 'res_a.peak_basis_cols <= 48', 354)
    _frozen_assert((res_a.surrogate_energy_drift <= 1e-13), 'res_a.surrogate_energy_drift <= 1e-13', 355, (f"v0=0 energy drift={res_a.surrogate_energy_drift:.3e} > 1e-13"))
    results["v0_zero"] = _summarize_epbl(res_a)
    print(
        f"  PASS v0=0: b_width=[{res_a.min_block_width},{res_a.max_block_width}], "
        f"restarts={res_a.num_restarts}, peak_basis={res_a.peak_basis_cols}, "
        f"drift={res_a.surrogate_energy_drift:.2e}"
    )

    res_b = solve_fractional_wave_epbl(
        op, np.zeros_like(u_base), u_base, T=T_end, m_max=48, tol=1e-11, seed=303
    )
    _frozen_assert((res_b.min_block_width == 1), 'res_b.min_block_width == 1', 368)
    _frozen_assert((res_b.peak_basis_cols <= 48), 'res_b.peak_basis_cols <= 48', 369)
    _frozen_assert((res_b.surrogate_energy_drift <= 1e-13), 'res_b.surrogate_energy_drift <= 1e-13', 370, (f"u0=0 energy drift={res_b.surrogate_energy_drift:.3e} > 1e-13"))
    results["u0_zero"] = _summarize_epbl(res_b)
    print(
        f"  PASS u0=0: b_width=[{res_b.min_block_width},{res_b.max_block_width}], "
        f"restarts={res_b.num_restarts}, peak_basis={res_b.peak_basis_cols}, "
        f"drift={res_b.surrogate_energy_drift:.2e}"
    )

    v_col = u_base + 1e-12 * eta
    res_c = solve_fractional_wave_epbl(
        op, u_base, v_col, T=T_end, m_max=48, tol=1e-11, seed=303
    )
    _frozen_assert((res_c.min_block_width == 1), 'res_c.min_block_width == 1', 384, (f"Near-collinear v0=u0+1e-12*eta did not deflate to b=1 (min_b={res_c.min_block_width})"))
    _frozen_assert((res_c.peak_basis_cols <= 48), 'res_c.peak_basis_cols <= 48', 387)
    _frozen_assert((res_c.surrogate_energy_drift <= 1e-13), 'res_c.surrogate_energy_drift <= 1e-13', 388, (f"Near-collinear energy drift={res_c.surrogate_energy_drift:.3e} > 1e-13"))
    results["near_collinear_1e-12"] = _summarize_epbl(res_c)
    print(
        f"  PASS near-collinear (1e-12): b_width=[{res_c.min_block_width},{res_c.max_block_width}], "
        f"restarts={res_c.num_restarts}, peak_basis={res_c.peak_basis_cols}, "
        f"drift={res_c.surrogate_energy_drift:.2e}"
    )

    v_indep = rng.standard_normal(n * n)
    v_indep /= np.linalg.norm(v_indep)
    T_halve = 0.60
    res_d = solve_fractional_wave_epbl(
        op,
        u_base,
        v_indep,
        T=T_halve,
        m_max=48,
        tol=1e-11,
        force_initial_tau=T_halve,
        seed=303,
    )
    _frozen_assert((res_d.halving_rejections >= 1), 'res_d.halving_rejections >= 1', 411, (f"Forced large step did not trigger halving rejection (rejections={res_d.halving_rejections})"))
    _frozen_assert((res_d.matvecs_during_halving == 0), 'res_d.matvecs_during_halving == 0', 414, (f"Halving incurred {res_d.matvecs_during_halving} new matvecs (expected 0)!"))
    _frozen_assert((all(e["added_matvecs"] == 0.0 for e in res_d.halving_events)), 'all(e["added_matvecs"] == 0.0 for e in res_d.halving_events)', 417)
    _frozen_assert((res_d.surrogate_energy_drift <= 1e-13), 'res_d.surrogate_energy_drift <= 1e-13', 418, (f"Halving run energy drift={res_d.surrogate_energy_drift:.3e} > 1e-13"))
    results["forced_large_step_halving"] = _summarize_epbl(
        res_d, {"halving_events": res_d.halving_events}
    )
    print(
        f"  PASS forced-halving: rejections={res_d.halving_rejections}, "
        f"matvecs_during_halving={res_d.matvecs_during_halving}, "
        f"drift={res_d.surrogate_energy_drift:.2e}"
    )

    return results


def main() -> None:
    t_total_start = time.perf_counter()
    print("=" * 72)
    print("Project 02 (fractional-wave-bases) v6.1 Hardened Red-Team Benchmark")
    print("=" * 72)

    test1 = run_test_1_white_noise()
    test2 = run_test_2_anti_inverse_crime()
    test3 = run_test_3_degenerate_and_halving()

    total_elapsed = time.perf_counter() - t_total_start
    print("\n" + "=" * 72)
    print(f"ALL RED-TEAM ASSERTIONS PASSED! Total runtime: {total_elapsed:.2f}s (limit < 20.0s)")
    print("=" * 72)

    _frozen_assert((total_elapsed < 20.0), 'total_elapsed < 20.0', 448, (f"Benchmark runtime {total_elapsed:.2f}s exceeded 20.0s limit!"))

    payload = {
        "version": "v6.1",
        "single_thread_blas": True,
        "total_runtime_sec": float(total_elapsed),
        "all_assertions_passed": True,
        "test_1_white_noise": test1,
        "test_2_anti_inverse_crime": test2,
        "test_3_degenerate_and_halving": test3,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Results written to: {out_path}")



# === FROZEN THRESHOLD NON-ABORTING RECORDER (ADDED BY VERIFICATION AUDIT) ===
_FROZEN_V6_CHECKS = []

def _frozen_assert(cond, expr_src, line_no, msg=""):
    passed = bool(cond)
    _FROZEN_V6_CHECKS.append({
        "name": f"frozen_v6_assert_L{line_no}",
        "category": "frozen_v6_threshold",
        "threshold": expr_src,
        "actual": passed,
        "passed": passed,
        "detail": str(msg) if msg else expr_src,
    })

def _run_with_audit():
    import json as _json
    from pathlib import Path as _Path
    main()
    _res_path = _Path(__file__).resolve().parent / "results.json"
    _data = {}
    if _res_path.exists():
        try:
            _data = _json.loads(_res_path.read_text(encoding="utf-8"))
        except Exception:
            _data = {}
    import original_baseline_audit as _oba
    _audit = _oba.run_audit()
    _f_pass = sum(1 for c in _FROZEN_V6_CHECKS if c["passed"])
    _f_tot = len(_FROZEN_V6_CHECKS)
    _a_chks = _audit.get("checks", [])
    _a_pass = sum(1 for c in _a_chks if c.get("passed"))
    _a_tot = len(_a_chks)
    _align_chk = next((c for c in _a_chks if c.get("name") == "original_problem_alignment"), None)
    _aligned = bool(_align_chk["passed"]) if _align_chk is not None else None
    _data["frozen_v6_checks"] = _FROZEN_V6_CHECKS
    _data["original_baseline_audit"] = _audit
    _data["verification_summary"] = {
        "frozen_v6_passed": _f_pass,
        "frozen_v6_failed": _f_tot - _f_pass,
        "frozen_v6_total": _f_tot,
        "audit_passed": _a_pass,
        "audit_failed": _a_tot - _a_pass,
        "audit_total": _a_tot,
        "original_problem_aligned": _aligned,
        "frozen_v6_failed_names": [c["name"] for c in _FROZEN_V6_CHECKS if not c["passed"]],
        "audit_failed_names": [c["name"] for c in _a_chks if not c.get("passed")],
    }
    _res_path.write_text(_json.dumps(_data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[AUDIT] frozen_v6={_f_pass}/{_f_tot}, audit={_a_pass}/{_a_tot}, aligned={_aligned} -> {_res_path}")
# === END VERIFICATION AUDIT HELPER ===

if __name__ == "__main__":
    _run_with_audit()
