"""Benchmark suite and Red-Team counterexample verification for v4.1 vs v3 baselines.

Run with single-threaded BLAS:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python3 benchmark.py
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from typing import Dict, List, Tuple

import numpy as np
import scipy
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.fft import dstn, idstn

from improved_algo import (
    CostModel,
    SolveResult,
    _cgs2_append,
    _compute_projection_residual,
    calibrate_cost_model,
    solve_fractional_wave_v41,
)


def build_laplacian_2d(N: int) -> Tuple[sp.csc_matrix, np.ndarray]:
    """2D 5-point Dirichlet Laplacian A = -Delta_h on (0,1)^2 with h = 1/(N+1)."""
    h = 1.0 / (N + 1)
    main = 2.0 * np.ones(N, dtype=np.float64)
    off = -1.0 * np.ones(N - 1, dtype=np.float64)
    T1d = sp.diags([off, main, off], [-1, 0, 1], format="csc") / (h * h)
    I_N = sp.eye(N, format="csc")
    A = (sp.kron(I_N, T1d, format="csc") + sp.kron(T1d, I_N, format="csc")).tocsc()
    k = np.arange(1, N + 1, dtype=np.float64)
    mu = (4.0 / (h * h)) * np.sin(k * np.pi / (2.0 * (N + 1))) ** 2
    lam = mu[:, None] + mu[None, :]
    return A, lam


def exact_wave_dst(
    u0: np.ndarray,
    v0: np.ndarray,
    lam: np.ndarray,
    alpha: float,
    times: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact solution of u_tt + A^alpha u = 0 via 2D DST-I."""
    N = lam.shape[0]
    u0_hat = dstn(u0.reshape(N, N), type=1, norm="ortho")
    v0_hat = dstn(v0.reshape(N, N), type=1, norm="ortho")
    omega = lam ** (alpha / 2.0)
    u_ex = np.empty((len(times), N * N), dtype=np.float64)
    v_ex = np.empty((len(times), N * N), dtype=np.float64)
    for i, t in enumerate(times):
        c = np.cos(t * omega)
        s = np.sin(t * omega)
        u_hat = c * u0_hat + (s / omega) * v0_hat
        v_hat = -omega * s * u0_hat + c * v0_hat
        u_ex[i] = idstn(u_hat, type=1, norm="ortho").ravel()
        v_ex[i] = idstn(v_hat, type=1, norm="ortho").ravel()
    return u_ex, v_ex


def physical_energy_error(
    u_app: np.ndarray,
    v_app: np.ndarray,
    u_ex: np.ndarray,
    v_ex: np.ndarray,
    u0: np.ndarray,
    v0: np.ndarray,
    lam: np.ndarray,
    alpha: float,
) -> float:
    """Max relative physical energy error across all M time points."""
    N = lam.shape[0]
    omega = lam ** (alpha / 2.0)
    u0_hat = dstn(u0.reshape(N, N), type=1, norm="ortho")
    v0_hat = dstn(v0.reshape(N, N), type=1, norm="ortho")
    e0 = math.sqrt(float(np.sum((omega * u0_hat) ** 2 + v0_hat ** 2)))
    max_err = 0.0
    for i in range(u_app.shape[0]):
        du_hat = dstn((u_app[i] - u_ex[i]).reshape(N, N), type=1, norm="ortho")
        dv_hat = dstn((v_app[i] - v_ex[i]).reshape(N, N), type=1, norm="ortho")
        err = math.sqrt(float(np.sum((omega * du_hat) ** 2 + dv_hat ** 2))) / e0
        if err > max_err:
            max_err = err
    return max_err


# --- Initial condition generators ---

def make_smooth_ic(N: int, lam: np.ndarray, seed: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth Dirichlet-compatible wave packet with rapid spectral decay."""
    rng = np.random.default_rng(seed)
    decay = np.exp(-lam / 110.0)
    u_hat = decay * (1.0 + 0.35 * rng.standard_normal((N, N)))
    v_hat = decay * (0.6 + 0.35 * rng.standard_normal((N, N))) * (lam ** 0.25)
    u0 = idstn(u_hat, type=1, norm="ortho").ravel()
    v0 = idstn(v_hat, type=1, norm="ortho").ravel()
    u0 = u0 / la.norm(u0)
    v0 = v0 / la.norm(v0) * 2.0
    return u0, v0


def make_rough_ic(N: int, seed: int = 23) -> Tuple[np.ndarray, np.ndarray]:
    """White-noise rough initial data with energy spread across full spectrum."""
    rng = np.random.default_rng(seed)
    u0 = rng.standard_normal(N * N)
    v0 = rng.standard_normal(N * N)
    u0 = u0 / la.norm(u0)
    v0 = v0 / la.norm(v0) * 10.0
    return u0, v0


def make_redteam1_hidden_tail_ic(
    N: int, lam: np.ndarray, tail_l2: float = 1e-8, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Red-Team 1: Smooth low-freq IC + hidden 1e-8 L2 high-frequency tail near lmax.

    Returns (u0, v0, tail_energy_ratio) where tail_energy_ratio > 1e-6 due to A^{alpha/2}.
    """
    u0, v0 = make_smooth_ic(N, lam, seed=11)
    v0 = v0 * 0.2
    lmax = float(lam.max())
    rng = np.random.default_rng(seed)
    mask = lam >= 0.96 * lmax
    tail_hat = np.zeros_like(lam)
    tail_hat[mask] = rng.standard_normal(int(np.sum(mask)))
    tail = idstn(tail_hat, type=1, norm="ortho").ravel()
    tail = tail / la.norm(tail) * tail_l2
    u0_rt = u0 + tail

    omega = lam ** 0.75
    u_hat = dstn(u0_rt.reshape(N, N), type=1, norm="ortho")
    v_hat = dstn(v0.reshape(N, N), type=1, norm="ortho")
    e_tot = math.sqrt(float(np.sum((omega * u_hat) ** 2 + v_hat ** 2)))
    e_tail = math.sqrt(float(np.sum((omega[mask] * u_hat[mask]) ** 2)))
    return u0_rt, v0, e_tail / e_tot


def make_redteam2_bimodal_ic(
    N: int, lam: np.ndarray, seed: int = 123
) -> Tuple[np.ndarray, np.ndarray]:
    """Red-Team 2: Bimodal separated spectrum at 0.15*lmax and 0.65*lmax."""
    lmax = float(lam.max())
    rng = np.random.default_rng(seed)
    m1 = (lam >= 0.13 * lmax) & (lam <= 0.17 * lmax)
    m2 = (lam >= 0.63 * lmax) & (lam <= 0.67 * lmax)
    u_hat = np.zeros_like(lam)
    v_hat = np.zeros_like(lam)
    u_hat[m1] = rng.standard_normal(int(np.sum(m1)))
    u_hat[m2] = 0.55 * rng.standard_normal(int(np.sum(m2)))
    v_hat[m1] = rng.standard_normal(int(np.sum(m1))) * ((0.15 * lmax) ** 0.75) * 0.4
    v_hat[m2] = rng.standard_normal(int(np.sum(m2))) * ((0.65 * lmax) ** 0.75) * 0.3
    u0 = idstn(u_hat, type=1, norm="ortho").ravel()
    v0 = idstn(v_hat, type=1, norm="ortho").ravel()
    return u0, v0


def make_narrowband_ic(N: int, lam: np.ndarray, seed: int = 77) -> Tuple[np.ndarray, np.ndarray]:
    """Single mid-frequency narrowband (0.30*lmax to 0.36*lmax) to test complex-pole gate."""
    lmax = float(lam.max())
    rng = np.random.default_rng(seed)
    mask = (lam >= 0.30 * lmax) & (lam <= 0.36 * lmax)
    u_hat = np.zeros_like(lam)
    v_hat = np.zeros_like(lam)
    u_hat[mask] = rng.standard_normal(int(np.sum(mask)))
    v_hat[mask] = rng.standard_normal(int(np.sum(mask))) * ((0.33 * lmax) ** 0.75) * 0.4
    u0 = idstn(u_hat, type=1, norm="ortho").ravel()
    v0 = idstn(v_hat, type=1, norm="ortho").ravel()
    return u0, v0


# --- Baseline solvers for apples-to-apples comparison ---

def solve_baseline_polynomial(
    A: sp.csc_matrix,
    u0: np.ndarray,
    v0: np.ndarray,
    alpha: float,
    times: np.ndarray,
    tol: float = 1e-6,
    max_cols: int = 440,
    lmax_bound: float = 50000.0,
) -> Dict:
    """Pure block polynomial Krylov baseline (b=2, CGS2, projection residual)."""
    t0 = time.perf_counter()
    n = A.shape[0]
    T = float(times[-1])
    t_chk = np.array([0.5 * T, T], dtype=np.float64)

    Q_T = np.zeros((max_cols, n), dtype=np.float64)
    W_T = np.zeros((max_cols, n), dtype=np.float64)
    H = np.zeros((max_cols, max_cols), dtype=np.float64)

    V, _ = la.qr(np.column_stack([u0, v0]), mode="economic")
    m = V.shape[1]
    Q_T[:m, :] = V.T
    AV = A @ V
    W_T[:m, :] = AV.T
    H[:m, :m] = V.T @ AV

    last_v = V
    n_eigh = 0
    est = 1.0
    converged = False

    while m + 2 <= max_cols:
        m_new, V_new = _cgs2_append(A @ last_v, A, Q_T, W_T, H, m)
        if V_new.shape[1] == 0:
            break
        m = m_new
        last_v = V_new
        stride = 20 if est > 1e-3 else 10
        if m % stride < 2 or m + 2 > max_cols:
            n_eigh += 1
            Hm = 0.5 * (H[:m, :m] + H[:m, :m].T)
            evals, evecs = la.eigh(Hm)
            evals = np.maximum(evals, 1e-12)
            uh0 = evecs.T @ (Q_T[:m, :] @ u0)
            vh0 = evecs.T @ (Q_T[:m, :] @ v0)
            est, _, _, _ = _compute_projection_residual(
                Q_T, W_T, Hm, evals, evecs, uh0, vh0, alpha, t_chk, lmax_bound
            )
            if est < tol:
                converged = True
                break

    Hm = 0.5 * (H[:m, :m] + H[:m, :m].T)
    evals, evecs = la.eigh(Hm)
    evals = np.maximum(evals, 1e-12)
    omega = evals ** (alpha / 2.0)
    uh0 = evecs.T @ (Q_T[:m, :] @ u0)
    vh0 = evecs.T @ (Q_T[:m, :] @ v0)
    cos_all = np.cos(np.outer(omega, times))
    sin_all = np.sin(np.outer(omega, times))
    u_app = (evecs @ (cos_all * uh0[:, None] + (sin_all / omega[:, None]) * vh0[:, None])).T @ Q_T[:m, :]
    v_app = (evecs @ (-omega[:, None] * sin_all * uh0[:, None] + cos_all * vh0[:, None])).T @ Q_T[:m, :]
    dt = (time.perf_counter() - t0) * 1000.0
    ortho = float(la.norm(Q_T[:m, :] @ Q_T[:m, :].T - np.eye(m), "fro"))
    return {
        "u": u_app, "v": v_app, "cols": m, "n_lu": 0, "n_eigh": n_eigh,
        "res_est": est, "ortho_err": ortho, "time_ms": dt, "converged": converged,
    }


def solve_baseline_real_shift_6lu(
    A: sp.csc_matrix,
    u0: np.ndarray,
    v0: np.ndarray,
    alpha: float,
    times: np.ndarray,
    lmin: float,
    lmax: float,
    tol: float = 1e-6,
    max_cols: int = 440,
) -> Dict:
    """Standard 6-pole negative real SPD rational Krylov baseline."""
    t0 = time.perf_counter()
    n = A.shape[0]
    T = float(times[-1])
    t_chk = np.array([0.5 * T, T], dtype=np.float64)
    I_n = sp.eye(n, format="csc")
    shifts = np.geomspace(lmin, lmax, 6)
    lus = [
        spla.splu((A + s * I_n).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
        for s in shifts
    ]

    Q_T = np.zeros((max_cols, n), dtype=np.float64)
    W_T = np.zeros((max_cols, n), dtype=np.float64)
    H = np.zeros((max_cols, max_cols), dtype=np.float64)

    V, _ = la.qr(np.column_stack([u0, v0]), mode="economic")
    m = V.shape[1]
    Q_T[:m, :] = V.T
    AV = A @ V
    W_T[:m, :] = AV.T
    H[:m, :m] = V.T @ AV

    last_v = V
    step = 0
    n_eigh = 0
    est = 1.0
    converged = False

    while m + 2 <= max_cols:
        lu = lus[step % len(lus)]
        step += 1
        Z = lu.solve(last_v)
        m_new, V_new = _cgs2_append(Z, A, Q_T, W_T, H, m)
        if V_new.shape[1] == 0:
            break
        m = m_new
        last_v = V_new
        stride = 20 if est > 1e-3 else 10
        if m % stride < 2 or m + 2 > max_cols:
            n_eigh += 1
            Hm = 0.5 * (H[:m, :m] + H[:m, :m].T)
            evals, evecs = la.eigh(Hm)
            evals = np.maximum(evals, 1e-12)
            uh0 = evecs.T @ (Q_T[:m, :] @ u0)
            vh0 = evecs.T @ (Q_T[:m, :] @ v0)
            est, _, _, _ = _compute_projection_residual(
                Q_T, W_T, Hm, evals, evecs, uh0, vh0, alpha, t_chk, lmax
            )
            if est < tol:
                converged = True
                break

    Hm = 0.5 * (H[:m, :m] + H[:m, :m].T)
    evals, evecs = la.eigh(Hm)
    evals = np.maximum(evals, 1e-12)
    omega = evals ** (alpha / 2.0)
    uh0 = evecs.T @ (Q_T[:m, :] @ u0)
    vh0 = evecs.T @ (Q_T[:m, :] @ v0)
    cos_all = np.cos(np.outer(omega, times))
    sin_all = np.sin(np.outer(omega, times))
    u_app = (evecs @ (cos_all * uh0[:, None] + (sin_all / omega[:, None]) * vh0[:, None])).T @ Q_T[:m, :]
    v_app = (evecs @ (-omega[:, None] * sin_all * uh0[:, None] + cos_all * vh0[:, None])).T @ Q_T[:m, :]
    dt = (time.perf_counter() - t0) * 1000.0
    ortho = float(la.norm(Q_T[:m, :] @ Q_T[:m, :].T - np.eye(m), "fro"))
    return {
        "u": u_app, "v": v_app, "cols": m, "n_lu": 6, "n_eigh": n_eigh,
        "res_est": est, "ortho_err": ortho, "time_ms": dt, "converged": converged,
    }


def solve_baseline_v3_hybrid_reused(
    A: sp.csc_matrix,
    u0: np.ndarray,
    v0: np.ndarray,
    alpha: float,
    times: np.ndarray,
    lmin: float,
    lmax: float,
    tol: float = 1e-6,
    max_cols: int = 440,
) -> Dict:
    """Faithful v3_hybrid_reused baseline (for direct same-machine comparison):

    - 2 reused complex-shifted LU factorizations (indefinite complex splu)
    - 8:1 rational-to-polynomial step ratio
    - Delta-E_m checkpoint difference stopping criterion (known deadlock / false-convergence flaw)
    - Frequent dense H_m eigh checks (every 10 columns)
    """
    t0 = time.perf_counter()
    n = A.shape[0]
    T = float(times[-1])
    I_c = sp.eye(n, format="csc", dtype=np.complex128)
    A_c = A.astype(np.complex128)

    p1 = complex(0.04 * lmax, 0.04 * lmax)
    p2 = complex(0.18 * lmax, 0.12 * lmax)
    lus_c = [spla.splu((A_c - p1 * I_c).tocsc()), spla.splu((A_c - p2 * I_c).tocsc())]

    Q_T = np.zeros((max_cols, n), dtype=np.float64)
    W_T = np.zeros((max_cols, n), dtype=np.float64)
    H = np.zeros((max_cols, max_cols), dtype=np.float64)

    V, _ = la.qr(np.column_stack([u0, v0]), mode="economic")
    m = V.shape[1]
    Q_T[:m, :] = V.T
    AV = A @ V
    W_T[:m, :] = AV.T
    H[:m, :m] = V.T @ AV

    last_rat = V
    last_poly = V
    step = 0
    n_eigh = 0
    prev_uT = None
    prev_vT = None
    delta_e = 1.0
    converged = False

    while m + 2 <= max_cols:
        step += 1
        if step % 9 == 0:
            Z = A @ last_poly
            is_poly = True
        else:
            lu = lus_c[(step - 1) % 2]
            z_c = lu.solve(last_rat[:, 0].astype(np.complex128))
            Z = np.column_stack([z_c.real, z_c.imag])
            is_poly = False

        m_new, V_new = _cgs2_append(Z, A, Q_T, W_T, H, m)
        if V_new.shape[1] == 0:
            break
        m = m_new
        if is_poly:
            last_poly = V_new
        else:
            last_rat = V_new

        if m % 10 == 0 or m + 2 > max_cols:
            n_eigh += 1
            Hm = 0.5 * (H[:m, :m] + H[:m, :m].T)
            evals, evecs = la.eigh(Hm)
            evals = np.maximum(evals, 1e-12)
            omega = evals ** (alpha / 2.0)
            uh0 = evecs.T @ (Q_T[:m, :] @ u0)
            vh0 = evecs.T @ (Q_T[:m, :] @ v0)
            e0_m = math.sqrt(float(np.sum((omega * uh0) ** 2 + vh0 ** 2))) + 1e-30

            cT = np.cos(T * omega)
            sT = np.sin(T * omega)
            uhT = cT * uh0 + (sT / omega) * vh0
            vhT = -omega * sT * uh0 + cT * vh0
            uT = (evecs @ (omega * uhT)) @ Q_T[:m, :]
            vT = (evecs @ vhT) @ Q_T[:m, :]
            if prev_uT is not None:
                delta_e = math.sqrt(float(np.sum((uT - prev_uT) ** 2) + np.sum((vT - prev_vT) ** 2))) / e0_m
                if delta_e < tol:
                    converged = True
                    break
            prev_uT = uT
            prev_vT = vT

    Hm = 0.5 * (H[:m, :m] + H[:m, :m].T)
    evals, evecs = la.eigh(Hm)
    evals = np.maximum(evals, 1e-12)
    omega = evals ** (alpha / 2.0)
    uh0 = evecs.T @ (Q_T[:m, :] @ u0)
    vh0 = evecs.T @ (Q_T[:m, :] @ v0)
    cos_all = np.cos(np.outer(omega, times))
    sin_all = np.sin(np.outer(omega, times))
    u_app = (evecs @ (cos_all * uh0[:, None] + (sin_all / omega[:, None]) * vh0[:, None])).T @ Q_T[:m, :]
    v_app = (evecs @ (-omega[:, None] * sin_all * uh0[:, None] + cos_all * vh0[:, None])).T @ Q_T[:m, :]
    dt = (time.perf_counter() - t0) * 1000.0
    ortho = float(la.norm(Q_T[:m, :] @ Q_T[:m, :].T - np.eye(m), "fro"))
    return {
        "u": u_app, "v": v_app, "cols": m, "n_lu": 2, "n_eigh": n_eigh,
        "res_est": delta_e, "ortho_err": ortho, "time_ms": dt, "converged": converged,
    }


def main() -> None:
    t_global = time.perf_counter()
    alpha = 1.5
    M = 20
    tol = 1e-6

    results: Dict = {
        "meta": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cpu": platform.processor() or platform.machine(),
            "blas_env": {
                k: os.environ.get(k, "")
                for k in [
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                ]
            },
            "alpha": alpha,
            "M": M,
            "b": 2,
            "tol": tol,
        },
        "calibration": {},
        "red_team": {},
        "benchmarks": [],
    }

    grids = {}
    cost_models: Dict[int, CostModel] = {}
    for N in [48, 80]:
        A, lam = build_laplacian_2d(N)
        lmin, lmax = float(lam.min()), float(lam.max())
        cm = calibrate_cost_model(A, b=2, lmin=lmin, lmax=lmax, force=True)
        grids[N] = (A, lam, lmin, lmax)
        cost_models[N] = cm
        results["calibration"][f"{N}x{N}"] = {
            "n": N * N,
            "lmin": round(lmin, 3),
            "lmax": round(lmax, 3),
            "kappa": round(lmax / lmin, 2),
            "t_matvec_ms": round(cm.t_matvec * 1e3, 4),
            "t_lu_real_ms": round(cm.t_lu_real * 1e3, 3),
            "t_solve_real_ms": round(cm.t_solve_real * 1e3, 4),
            "c_ortho_oob_us_per_col": round(cm.c_ortho * 1e6, 3),
            "c_ortho_m16_us_per_col": round(cm.c_ortho_m16_cache * 1e6, 3),
            "oob_to_cache_ratio": round(cm.oob_to_cache_ratio, 2),
        }
        print(
            f"[Calibration {N}x{N}] kappa={lmax/lmin:.1f}, real_SPD_LU={cm.t_lu_real*1e3:.2f}ms, "
            f"ortho_oob/m16_ratio={cm.oob_to_cache_ratio:.2f}x"
        )

    print("\n=== RED-TEAM COUNTEREXAMPLE TESTS ===")

    N_rt1 = 80
    T_rt1 = 0.25
    A80, lam80, lmin80, lmax80 = grids[N_rt1]
    times_rt1 = np.linspace(T_rt1 / M, T_rt1, M)
    u0_rt1, v0_rt1, tail_e_ratio = make_redteam1_hidden_tail_ic(N_rt1, lam80, tail_l2=1e-8)
    u_ex_rt1, v_ex_rt1 = exact_wave_dst(u0_rt1, v0_rt1, lam80, alpha, times_rt1)

    res_v41_rt1 = solve_fractional_wave_v41(
        A80, u0_rt1, v0_rt1, alpha, times_rt1, tol=tol, max_cols=460,
        lmin_bound=lmin80, lmax_bound=lmax80, cost_model=cost_models[N_rt1],
    )
    err_v41_rt1 = physical_energy_error(
        res_v41_rt1.u, res_v41_rt1.v, u_ex_rt1, v_ex_rt1, u0_rt1, v0_rt1, lam80, alpha
    )
    res_v3_rt1 = solve_baseline_v3_hybrid_reused(
        A80, u0_rt1, v0_rt1, alpha, times_rt1, lmin80, lmax80, tol=tol, max_cols=460
    )
    err_v3_rt1 = physical_energy_error(
        res_v3_rt1["u"], res_v3_rt1["v"], u_ex_rt1, v_ex_rt1, u0_rt1, v0_rt1, lam80, alpha
    )
    print(
        f"[Red-Team 1: 1e-8 L2 HF tail -> energy={tail_e_ratio:.2e}]\n"
        f"  v3_hybrid_reused: cols={res_v3_rt1['cols']:3d}, err={err_v3_rt1:.2e}, "
        f"delta_E={res_v3_rt1['res_est']:.2e}, time={res_v3_rt1['time_ms']:.1f}ms\n"
        f"  v4_1            : cols={res_v41_rt1.cols:3d}, LU={res_v41_rt1.n_lu}, err={err_v41_rt1:.2e}, "
        f"res_est={res_v41_rt1.res_est:.2e}, ortho={res_v41_rt1.ortho_err:.1e}, time={res_v41_rt1.time_ms:.1f}ms"
    )
    assert tail_e_ratio > 1e-6, f"Red-Team 1 tail must exceed 1e-6 in energy norm, got {tail_e_ratio}"
    assert err_v41_rt1 <= tol, f"Red-Team 1 FAILED: v4.1 err={err_v41_rt1:.2e} > {tol}"
    assert res_v41_rt1.ortho_err < 1e-13, f"Red-Team 1 ortho FAILED: {res_v41_rt1.ortho_err:.2e}"
    results["red_team"]["rt1_hidden_hf_tail"] = {
        "grid": "80x80",
        "T": T_rt1,
        "tail_l2_norm": 1e-8,
        "tail_energy_ratio": tail_e_ratio,
        "v3_hybrid_reused": {
            "cols": res_v3_rt1["cols"],
            "energy_err": err_v3_rt1,
            "delta_e_stop": res_v3_rt1["res_est"],
            "time_ms": round(res_v3_rt1["time_ms"], 2),
            "false_convergence": bool(res_v3_rt1["converged"] and err_v3_rt1 > tol),
        },
        "v4_1": {
            "cols": res_v41_rt1.cols,
            "n_lu": res_v41_rt1.n_lu,
            "n_eigh": res_v41_rt1.n_eigh,
            "energy_err": err_v41_rt1,
            "res_est": res_v41_rt1.res_est,
            "ortho_err": res_v41_rt1.ortho_err,
            "time_ms": round(res_v41_rt1.time_ms, 2),
            "regime": res_v41_rt1.regime,
            "poles": res_v41_rt1.poles_used,
            "passed": True,
        },
    }

    T_rt2 = 0.10
    times_rt2 = np.linspace(T_rt2 / M, T_rt2, M)
    u0_rt2, v0_rt2 = make_redteam2_bimodal_ic(80, lam80)
    u_ex_rt2, v_ex_rt2 = exact_wave_dst(u0_rt2, v0_rt2, lam80, alpha, times_rt2)
    res_v41_rt2 = solve_fractional_wave_v41(
        A80, u0_rt2, v0_rt2, alpha, times_rt2, tol=tol, max_cols=460,
        lmin_bound=lmin80, lmax_bound=lmax80, cost_model=cost_models[80],
    )
    err_v41_rt2 = physical_energy_error(
        res_v41_rt2.u, res_v41_rt2.v, u_ex_rt2, v_ex_rt2, u0_rt2, v0_rt2, lam80, alpha
    )
    print(
        f"[Red-Team 2: Bimodal 0.15 & 0.65 lmax]\n"
        f"  v4_1: regime={res_v41_rt2.regime}, clusters={len(res_v41_rt2.clusters)}, "
        f"cols={res_v41_rt2.cols:3d}, LU={res_v41_rt2.n_lu}, err={err_v41_rt2:.2e}, "
        f"ortho={res_v41_rt2.ortho_err:.1e}, time={res_v41_rt2.time_ms:.1f}ms"
    )
    assert res_v41_rt2.regime == "two_cluster", f"Red-Team 2 FAILED regime detection: {res_v41_rt2.regime}"
    assert len(res_v41_rt2.clusters) == 2
    assert err_v41_rt2 <= tol, f"Red-Team 2 FAILED: err={err_v41_rt2:.2e} > {tol}"
    assert res_v41_rt2.ortho_err < 1e-13, f"Red-Team 2 ortho FAILED: {res_v41_rt2.ortho_err:.2e}"
    results["red_team"]["rt2_bimodal_spectrum"] = {
        "grid": "80x80",
        "T": T_rt2,
        "regime": res_v41_rt2.regime,
        "clusters": [[round(c[0], 1), round(c[1], 1)] for c in res_v41_rt2.clusters],
        "cols": res_v41_rt2.cols,
        "n_lu": res_v41_rt2.n_lu,
        "n_eigh": res_v41_rt2.n_eigh,
        "energy_err": err_v41_rt2,
        "res_est": res_v41_rt2.res_est,
        "ortho_err": res_v41_rt2.ortho_err,
        "time_ms": round(res_v41_rt2.time_ms, 2),
        "poles": res_v41_rt2.poles_used,
        "passed": True,
    }

    u0_nb, v0_nb = make_narrowband_ic(48, grids[48][1])
    A48, lam48, lmin48, lmax48 = grids[48]
    times_nb = np.linspace(0.10 / M, 0.10, M)
    u_ex_nb, v_ex_nb = exact_wave_dst(u0_nb, v0_nb, lam48, alpha, times_nb)
    res_nb = solve_fractional_wave_v41(
        A48, u0_nb, v0_nb, alpha, times_nb, tol=tol, max_cols=360,
        lmin_bound=lmin48, lmax_bound=lmax48, cost_model=cost_models[48],
    )
    err_nb = physical_energy_error(res_nb.u, res_nb.v, u_ex_nb, v_ex_nb, u0_nb, v0_nb, lam48, alpha)
    print(
        f"[Gate Check: Single Mid-Freq Narrowband]\n"
        f"  v4_1: regime={res_nb.regime}, poles={res_nb.poles_used}, cols={res_nb.cols:3d}, "
        f"err={err_nb:.2e}, ortho={res_nb.ortho_err:.1e}, time={res_nb.time_ms:.1f}ms"
    )
    assert res_nb.regime == "mid_narrowband", f"Narrowband gate FAILED: {res_nb.regime}"
    assert err_nb <= tol, f"Narrowband err FAILED: {err_nb:.2e}"
    assert res_nb.ortho_err < 1e-13
    results["red_team"]["rt3_narrowband_complex_gate"] = {
        "grid": "48x48",
        "T": 0.10,
        "regime": res_nb.regime,
        "poles": res_nb.poles_used,
        "cols": res_nb.cols,
        "n_lu": res_nb.n_lu,
        "energy_err": err_nb,
        "ortho_err": res_nb.ortho_err,
        "time_ms": round(res_nb.time_ms, 2),
        "passed": True,
    }

    print("\n=== BENCHMARK SUITE (SINGLE-THREADED BLAS) ===")
    cases = [
        (48, 0.10, "smooth"),
        (48, 0.50, "smooth"),
        (48, 0.10, "rough"),
        (48, 0.50, "rough"),
        (80, 0.10, "smooth"),
        (80, 0.50, "smooth"),
        (80, 0.10, "rough"),
        (80, 0.50, "rough"),
    ]

    for N, T, ic_kind in cases:
        A, lam, lmin, lmax = grids[N]
        times = np.linspace(T / M, T, M)
        if ic_kind == "smooth":
            u0, v0 = make_smooth_ic(N, lam)
            max_cols = 420
        else:
            u0, v0 = make_rough_ic(N)
            max_cols = 380 if (N == 80 and T == 0.50) else 420

        u_ex, v_ex = exact_wave_dst(u0, v0, lam, alpha, times)

        r_poly = solve_baseline_polynomial(A, u0, v0, alpha, times, tol=tol, max_cols=max_cols, lmax_bound=lmax)
        r_r6 = solve_baseline_real_shift_6lu(A, u0, v0, alpha, times, lmin, lmax, tol=tol, max_cols=max_cols)
        r_v3 = solve_baseline_v3_hybrid_reused(A, u0, v0, alpha, times, lmin, lmax, tol=tol, max_cols=max_cols)
        r_v41 = solve_fractional_wave_v41(
            A, u0, v0, alpha, times, tol=tol, max_cols=max_cols,
            lmin_bound=lmin, lmax_bound=lmax, cost_model=cost_models[N],
        )

        assert r_v41.ortho_err < 1e-13, f"Ortho assert failed on {N}x{N} T={T} {ic_kind}: {r_v41.ortho_err:.2e}"

        row = {"grid": f"{N}x{N}", "T": T, "ic": ic_kind, "max_cols": max_cols, "methods": {}}
        print(f"\n--- {N}x{N} | T={T:.2f} | {ic_kind} ---")
        for mname, res_obj in [
            ("polynomial", r_poly),
            ("real_shift_6lu", r_r6),
            ("v3_hybrid_reused", r_v3),
            ("v4_1", r_v41),
        ]:
            if isinstance(res_obj, SolveResult):
                err = physical_energy_error(res_obj.u, res_obj.v, u_ex, v_ex, u0, v0, lam, alpha)
                entry = {
                    "cols": res_obj.cols,
                    "n_lu": res_obj.n_lu,
                    "n_eigh": res_obj.n_eigh,
                    "energy_err": err,
                    "res_est": res_obj.res_est,
                    "ortho_err": res_obj.ortho_err,
                    "time_ms": round(res_obj.time_ms, 2),
                    "converged": res_obj.converged,
                    "regime": res_obj.regime,
                    "poles": res_obj.poles_used,
                    "trace": res_obj.strategy_trace,
                }
            else:
                err = physical_energy_error(res_obj["u"], res_obj["v"], u_ex, v_ex, u0, v0, lam, alpha)
                entry = {
                    "cols": res_obj["cols"],
                    "n_lu": res_obj["n_lu"],
                    "n_eigh": res_obj["n_eigh"],
                    "energy_err": err,
                    "res_est": res_obj["res_est"],
                    "ortho_err": res_obj["ortho_err"],
                    "time_ms": round(res_obj["time_ms"], 2),
                    "converged": res_obj["converged"],
                }
            row["methods"][mname] = entry
            print(
                f"  {mname:17s}: cols={entry['cols']:3d} LU={entry['n_lu']} eigh={entry['n_eigh']:2d} "
                f"err={entry['energy_err']:.2e} ortho={entry['ortho_err']:.1e} t={entry['time_ms']:7.2f}ms"
            )
        if ic_kind == "smooth":
            assert row["methods"]["v4_1"]["energy_err"] <= tol, (
                f"Smooth {N}x{N} T={T} v4.1 err={row['methods']['v4_1']['energy_err']:.2e} > {tol}"
            )
        results["benchmarks"].append(row)

    total_sec = time.perf_counter() - t_global
    results["meta"]["total_runtime_sec"] = round(total_sec, 2)
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nALL ASSERTIONS PASSED! Total runtime: {total_sec:.2f}s. Saved results.json.")


if __name__ == "__main__":
    main()
