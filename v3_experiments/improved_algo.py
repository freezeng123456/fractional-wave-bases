"""
02_fractional-wave-bases (v3):
Hybrid Poly-Rational Krylov with Reused Sparse SPD Factorizations and
Spectral-Energy-Aware Strategy Selection for 2D space-fractional wave equations:
    u_tt + A^alpha u = 0,   u(0) = u0,   u_t(0) = v0,
where A = -Delta_h is the 2D 5-point Dirichlet discrete Laplacian on (0, 1)^2.

v3 Upgrades over v2:
1. Column-major preallocated CGS2 + local MGS2 (`mgs2_append_inplace`), shared
   fairly across all methods, guaranteeing ||Q^T Q - I||_F < 1e-13 while
   eliminating repeated np.hstack copies.
2. `v3_hybrid_reused`: Hybrid Poly-Rational Krylov combining:
   - A cheap 5-step polynomial Lanczos probe (retained as the initial columns
     of Q with zero wasted work) to estimate the active spectral energy band
     [lmin, leff] (low-frequency truncation).
   - Only 2 real positive shifts (s1, s2) targeted to [lmin, leff], factored
     once via symmetric minimum-degree SPD sparse LU (`permc_spec='MMD_AT_PLUS_A'`,
     `diag_pivot_thresh=0.0`) and reused across all rational steps.
   - Interleaved low-cost polynomial enrichment (4 rational : 1 polynomial).
3. `v3_auto`: Spectral-Energy-Aware Automatic Selector that uses the 5-step
   Lanczos probe's physical energy distribution (high-frequency energy ratio
   rho_high, bandwidth compression lmax/leff) and phase-stiffness parameter
   dphi = T * (lmax^(alpha/2) - lmin^(alpha/2)) to seamlessly continue with
   either `v3_hybrid_reused` or `polynomial` directly from the probe basis.
4. Machine-precision exact 2D DST-I eigendecomposition reference solver
   (`solve_exact_dst` & `prefix_energy_error_dst`) cross-verified against dense
   `eigh` to < 1e-13, enabling exact physical Hamiltonian energy norm evaluation
   on 80x80 grids (n=6400, kappa=2658).
"""

from __future__ import annotations

import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.fft import dstn
from scipy.interpolate import AAA
from scipy.linalg import eigh
from scipy.sparse import csc_matrix, diags, eye, kron
from scipy.sparse.linalg import splu


def build_laplacian_2d(n_grid: int) -> csc_matrix:
    """Build 2D 5-point Dirichlet discrete Laplacian A = -Delta_h on (0, 1)^2."""
    h = 1.0 / (n_grid + 1)
    d1 = diags(
        [-1.0, 2.0, -1.0],
        [-1, 0, 1],
        shape=(n_grid, n_grid),
        format="csc",
    ) / (h * h)
    ident = eye(n_grid, format="csc")
    return kron(ident, d1, format="csc") + kron(d1, ident, format="csc")


def make_smooth_gaussian_source(n_grid: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Smooth, Dirichlet-compatible local Gaussian wavepackets.
    Uses a sin^4(pi*x)*sin^4(pi*y) envelope so u0, v0 and their Laplacians
    vanish smoothly on the boundary.
    """
    xs = np.linspace(0.0, 1.0, n_grid + 2)[1:-1]
    xx, yy = np.meshgrid(xs, xs, indexing="ij")
    env = (np.sin(np.pi * xx) * np.sin(np.pi * yy)) ** 4
    u0 = env * np.exp(-((xx - 0.45) ** 2 + (yy - 0.55) ** 2) / (2.0 * 0.16**2))
    v0 = env * np.exp(-((xx - 0.55) ** 2 + (yy - 0.45) ** 2) / (2.0 * 0.17**2))
    u0 = u0.ravel().astype(np.float64)
    v0 = v0.ravel().astype(np.float64)
    u0 /= np.linalg.norm(u0)
    v0 /= np.linalg.norm(v0)
    return u0, v0


def make_local_singular_source(n_grid: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Localized rough / singular initial state: discontinuous indicator disk plus
    a sharp exponential cusp (broad high-frequency spectral tail).
    """
    xs = np.linspace(0.0, 1.0, n_grid + 2)[1:-1]
    xx, yy = np.meshgrid(xs, xs, indexing="ij")
    r1 = np.sqrt((xx - 0.45) ** 2 + (yy - 0.55) ** 2)
    r2 = np.sqrt((xx - 0.55) ** 2 + (yy - 0.45) ** 2)
    u0 = (r1 < 0.18).astype(np.float64) + 0.5 * np.exp(-r1 / 0.06)
    v0 = (r2 < 0.16).astype(np.float64) + 0.5 * np.exp(-r2 / 0.06)
    u0 = u0.ravel().astype(np.float64)
    v0 = v0.ravel().astype(np.float64)
    u0 /= np.linalg.norm(u0)
    v0 /= np.linalg.norm(v0)
    return u0, v0


def make_white_noise_source(
    n_grid: int, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Full-spectrum spatial white noise initial state (u0, v0)."""
    rng = np.random.default_rng(seed)
    n_dof = n_grid * n_grid
    u0 = rng.standard_normal(n_dof)
    v0 = rng.standard_normal(n_dof)
    u0 /= np.linalg.norm(u0)
    v0 /= np.linalg.norm(v0)
    return u0, v0


def mgs2_append_inplace(
    Q_buf: np.ndarray,
    ncols: int,
    W: np.ndarray,
    tol: float = 1e-13,
) -> Tuple[int, np.ndarray]:
    """
    Orthonormalize block W against existing orthonormal columns Q_buf[:, :ncols]
    using double Classical Gram-Schmidt (CGS2) + local MGS2 with rank-deficiency
    deflation and selective 3rd-pass safety re-orthogonalization.

    Q_buf must be Fortran-contiguous (column-major) so Q_buf[:, :ncols] is
    zero-copy contiguous for BLAS DGEMM.
    """
    W_arr = np.array(W, dtype=np.float64, order="F", copy=True)
    if W_arr.ndim == 1:
        W_arr = W_arr[:, None]
    orig_norms = np.linalg.norm(W_arr, axis=0)

    Q_view = Q_buf[:, :ncols]
    if ncols > 0:
        W_arr -= Q_view @ (Q_view.T @ W_arr)
        W_arr -= Q_view @ (Q_view.T @ W_arr)

    added = 0
    for j in range(W_arr.shape[1]):
        if orig_norms[j] == 0.0:
            continue
        v = W_arr[:, j]
        for _ in range(2):
            for c_idx in range(added):
                c = Q_buf[:, ncols + c_idx]
                v -= np.dot(c, v) * c
        nrm = float(np.linalg.norm(v))
        if nrm <= tol * max(1.0, float(orig_norms[j])):
            continue
        v /= nrm
        # Selective 3rd pass if severe cancellation occurred
        if nrm < 0.1 * float(orig_norms[j]):
            if ncols > 0:
                v -= Q_view @ (Q_view.T @ v)
            for c_idx in range(added):
                c = Q_buf[:, ncols + c_idx]
                v -= np.dot(c, v) * c
            nrm2 = float(np.linalg.norm(v))
            if nrm2 <= tol:
                continue
            v /= nrm2
        Q_buf[:, ncols + added] = v
        added += 1

    V_new = Q_buf[:, ncols : ncols + added]
    return ncols + added, V_new


def mgs2_append(
    Q: Optional[np.ndarray],
    W: np.ndarray,
    tol: float = 1e-13,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper around mgs2_append_inplace for standalone calls/tests."""
    W_arr = np.asarray(W, dtype=np.float64)
    if W_arr.ndim == 1:
        W_arr = W_arr[:, None]
    n_dof = W_arr.shape[0]
    ncols = 0 if Q is None else Q.shape[1]
    Q_buf = np.empty((n_dof, ncols + W_arr.shape[1]), dtype=np.float64, order="F")
    if ncols > 0:
        Q_buf[:, :ncols] = Q
    new_ncols, V_new = mgs2_append_inplace(Q_buf, ncols, W_arr, tol=tol)
    return Q_buf[:, :new_ncols].copy(), V_new.copy()


def _spread_order(items: List) -> List:
    """Order sorted items alternating low/high extremes for balanced coverage."""
    if not items:
        return []
    out = []
    lo, hi = 0, len(items) - 1
    while lo <= hi:
        out.append(items[lo])
        if hi != lo:
            out.append(items[hi])
        lo += 1
        hi -= 1
    return out


def compute_aaa_wave_poles(
    lmin: float,
    lmax: float,
    alpha: float,
    t_ref: float,
    max_cplx: int = 6,
    max_real: int = 2,
) -> Dict:
    """
    Compute AAA rational approximation directly for the fractional wave kernel
    f(lambda) = cos(t_ref * lambda^(alpha/2)) on [lmin, lmax], extracting
    cleaned negative-real (branch-cut) and complex-conjugate (oscillatory) poles.
    """
    t0 = time.perf_counter()
    z_log = np.geomspace(lmin, lmax, 300)
    z_lin = np.linspace(lmin, lmax, 600)
    z = np.unique(np.concatenate([z_log, z_lin]))
    f_wave = np.cos(t_ref * (z ** (0.5 * alpha)))

    dphi = t_ref * (lmax ** (0.5 * alpha) - lmin ** (0.5 * alpha))
    max_terms = min(90, max(24, int(1.6 * dphi / np.pi) + 14))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rat = AAA(z, f_wave, max_terms=max_terms, rtol=1e-8)

    fit_err = float(np.max(np.abs(rat(z) - f_wave)))
    poles = rat.poles()
    residues = np.abs(rat.residues())

    real_candidates: List[Tuple[float, float]] = []
    cplx_candidates: List[Tuple[float, complex]] = []
    for p, res in zip(poles, residues):
        if not np.isfinite(p) or res < 1e-10:
            continue
        if abs(p.imag) < 1e-7:
            if p.real < 0.0:
                real_candidates.append((float(res), float(p.real)))
        elif p.imag > 1e-7:
            if p.imag > 1e-2 * max(lmin, abs(p.real)):
                cplx_candidates.append((float(res), complex(p)))

    real_candidates.sort(key=lambda x: x[1])
    cplx_candidates.sort(key=lambda x: x[1].real)

    sel_real = (
        [
            real_candidates[i][1]
            for i in np.linspace(
                0,
                len(real_candidates) - 1,
                min(max_real, len(real_candidates)),
                dtype=int,
            )
        ]
        if real_candidates
        else []
    )
    sel_cplx = (
        [
            cplx_candidates[i][1]
            for i in np.linspace(
                0,
                len(cplx_candidates) - 1,
                min(max_cplx, len(cplx_candidates)),
                dtype=int,
            )
        ]
        if cplx_candidates
        else []
    )
    sel_cplx = _spread_order(sel_cplx)

    schedule: List[Tuple[str, complex]] = []
    i_r, i_c = 0, 0
    while i_r < len(sel_real) or i_c < len(sel_cplx):
        if i_c < len(sel_cplx):
            schedule.append(("cplx", sel_cplx[i_c]))
            i_c += 1
        if i_r < len(sel_real):
            schedule.append(("real", sel_real[i_r]))
            i_r += 1

    if not schedule:
        fallback = -np.geomspace(lmin, lmax, max_cplx)
        schedule = [("real", float(s)) for s in _spread_order(list(fallback))]

    aaa_time = time.perf_counter() - t0
    return {
        "schedule": schedule,
        "aaa_fit_err": fit_err,
        "aaa_time": aaa_time,
        "n_raw_poles": int(len(poles)),
        "n_real_selected": len(sel_real),
        "n_cplx_pairs_selected": len(sel_cplx),
        "real_poles": sel_real,
        "cplx_poles": [[float(p.real), float(p.imag)] for p in sel_cplx],
    }


def _run_spectral_probe_inplace(
    A: csc_matrix,
    B: np.ndarray,
    Q_buf: np.ndarray,
    k_max: int,
    lmin: float,
    lmax: float,
    alpha: float,
    t_ref: float,
    m_probe: int = 5,
) -> Tuple[int, np.ndarray, Dict]:
    """
    Execute a cheap m_probe-step Block Lanczos probe directly into Q_buf so the
    generated polynomial Krylov vectors are retained with zero wasted work.
    Estimates physical spectral energy distribution of (u0, v0).
    """
    t0 = time.perf_counter()
    ncols, V_curr = mgs2_append_inplace(Q_buf, 0, B)
    for _ in range(m_probe):
        if ncols >= k_max or V_curr.shape[1] == 0:
            break
        ncols, V_curr = mgs2_append_inplace(Q_buf, ncols, A @ V_curr)

    Qp = Q_buf[:, :ncols]
    Hp = Qp.T @ (A @ Qp)
    Hp = 0.5 * (Hp + Hp.T)
    theta, W = eigh(Hp)
    theta = np.maximum(theta, 1e-12)

    cu = W.T @ (Qp.T @ B[:, 0])
    cv = W.T @ (Qp.T @ B[:, 1])
    w = (theta ** alpha) * (cu ** 2) + (cv ** 2)
    w_sum = float(np.sum(w))
    if w_sum > 0.0:
        w /= w_sum

    high_ratio = float(np.sum(w[theta > 0.15 * lmax]))
    cum_w = np.cumsum(w)
    idx_99 = int(np.searchsorted(cum_w, 0.99))
    leff = float(theta[min(idx_99, len(theta) - 1)])
    bw_compression = float(lmax / max(leff, lmin))
    dphi = float(t_ref * (lmax ** (0.5 * alpha) - lmin ** (0.5 * alpha)))

    # Low-frequency truncated 2-shift SPD parameters
    s1 = float(np.clip(0.8 * leff, 2.0 * lmin, 0.15 * lmax))
    s2 = float(np.clip(4.0 * leff, max(4.0 * s1, 10.0 * lmin), 0.50 * lmax))

    probe_time = time.perf_counter() - t0
    meta = {
        "m_probe": m_probe,
        "probe_cols": int(ncols),
        "probe_time_s": probe_time,
        "high_freq_energy_ratio": high_ratio,
        "leff": leff,
        "bandwidth_compression": bw_compression,
        "condition_number": float(lmax / max(lmin, 1e-30)),
        "phase_span_rad": dphi,
        "shifts": [s1, s2],
    }
    return ncols, V_curr, meta


def select_strategy_from_probe(
    probe_meta: Dict,
    high_ratio_thresh: float = 1e-4,
    bw_comp_thresh: float = 5.0,
    kappa_thresh: float = 500.0,
    dphi_thresh: float = 200.0,
) -> str:
    """
    Physics-based Spectral-Energy-Aware Selector:
      - Selects 'v3_hybrid_reused' iff the initial state is spectrally smooth /
        band-limited (high_freq_energy_ratio <= 1e-4, i.e., high-frequency
        energy-norm amplitude <= 1%, and lmax/leff >= 5.0) AND the operator is
        sufficiently ill-conditioned (kappa >= 500) with stiffness-time phase
        span dphi >= 200 rad so that 2 reused SPD LUs pay off against 0-LU
        polynomial orthogonalization.
      - Otherwise selects 'polynomial' (continuing seamlessly from Q_probe).
    """
    is_smooth = (
        probe_meta["high_freq_energy_ratio"] <= high_ratio_thresh
        and probe_meta["bandwidth_compression"] >= bw_comp_thresh
    )
    is_stiff_regime = (
        probe_meta["condition_number"] >= kappa_thresh
        and probe_meta["phase_span_rad"] >= dphi_thresh
    )
    if is_smooth and is_stiff_regime:
        return "v3_hybrid_reused"
    return "polynomial"


def build_rational_krylov_basis(
    A: csc_matrix,
    B: np.ndarray,
    method: str,
    k_max: int,
    lmin: float,
    lmax: float,
    alpha: float = 1.5,
    t_ref: float = 0.10,
    n_shifts: int = 6,
) -> Dict:
    """
    Build an orthonormal real Block (Rational/Hybrid) Arnoldi basis Q of at most
    k_max columns using strict column-major CGS2 + local MGS2 at every step.

    Methods:
      - 'polynomial': Block Arnoldi with A * V_curr (0 LU factorizations).
      - 'real_shift': v2 baseline Block Rational Arnoldi with 6 cyclic log-spaced
        negative real shifts on [-lmax, -lmin], sharing the same SPD splu options
        (MMD_AT_PLUS_A + diag_pivot_thresh=0.0) as v3_hybrid_reused for fairness.
      - 'conjugate_pair': v2 baseline Real-preserving Block Rational Arnoldi with
        6 complex conjugate shift pairs arching over [lmin, lmax].
      - 'aaa_rational': v2 baseline Mixed real + complex-conjugate poles from AAA
        of cos(t_ref * lambda^(alpha/2)).
      - 'v3_hybrid_reused': v3 Hybrid Poly-Rational Krylov with 5-step Lanczos
        probe, low-frequency truncated 2-shift SPD factorization reuse (only 2
        LUs using MMD_AT_PLUS_A + diag_pivot_thresh=0.0), and interleaved 4:1
        rational-to-polynomial steps.
      - 'v3_auto': v3 Spectral-Energy-Aware Selector that probes initial spectral
        energy in 5 Lanczos steps (retained in Q) and dispatches seamlessly to
        'v3_hybrid_reused' or 'polynomial'.
    """
    t0 = time.perf_counter()
    n_dof = A.shape[0]
    b_size = B.shape[1]
    Q_buf = np.empty((n_dof, k_max + 4 * b_size), dtype=np.float64, order="F")

    ident_real = eye(n_dof, format="csc")
    ident_cplx = None
    A_cplx = None

    lu_cache: Dict = {}
    lu_count = 0
    aaa_meta: Optional[Dict] = None
    v3_meta: Optional[Dict] = None

    if method in ("v3_hybrid_reused", "v3_auto"):
        ncols, V_curr, probe_meta = _run_spectral_probe_inplace(
            A=A,
            B=B,
            Q_buf=Q_buf,
            k_max=k_max,
            lmin=lmin,
            lmax=lmax,
            alpha=alpha,
            t_ref=t_ref,
            m_probe=5,
        )
        if method == "v3_auto":
            selected = select_strategy_from_probe(probe_meta)
        else:
            selected = "v3_hybrid_reused"

        v3_meta = dict(probe_meta)
        v3_meta["selected_strategy"] = selected

        if selected == "polynomial":
            while ncols < k_max and V_curr.shape[1] > 0:
                ncols, V_curr = mgs2_append_inplace(Q_buf, ncols, A @ V_curr)
        else:
            s1, s2 = probe_meta["shifts"]
            lus = [
                splu(
                    A + float(s1) * ident_real,
                    permc_spec="MMD_AT_PLUS_A",
                    diag_pivot_thresh=0.0,
                ),
                splu(
                    A + float(s2) * ident_real,
                    permc_spec="MMD_AT_PLUS_A",
                    diag_pivot_thresh=0.0,
                ),
            ]
            lu_count = 2
            step = 0
            while ncols < k_max and V_curr.shape[1] > 0:
                mod = step % 5
                if mod == 4:
                    W = A @ V_curr
                else:
                    W = lus[mod % 2].solve(V_curr)
                ncols, V_curr = mgs2_append_inplace(Q_buf, ncols, W)
                step += 1

        Q = Q_buf[:, : min(ncols, k_max)].copy()
        setup_time = time.perf_counter() - t0
        orth_err = float(np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), ord="fro"))
        return {
            "Q": Q,
            "lu_count": lu_count,
            "setup_time": setup_time,
            "orth_err": orth_err,
            "n_cols": int(Q.shape[1]),
            "aaa_meta": None,
            "v3_meta": v3_meta,
        }

    # v2 baseline methods (sharing the exact same fast column-major MGS2)
    ncols, V_curr = mgs2_append_inplace(Q_buf, 0, B)

    if method == "polynomial":
        schedule: List[Tuple[str, complex]] = []
    elif method == "real_shift":
        raw = list(-np.geomspace(lmin, lmax, n_shifts))
        schedule = [("real", float(s)) for s in _spread_order(raw)]
    elif method == "conjugate_pair":
        mus = np.geomspace(lmin, lmax, n_shifts)
        nus = 0.55 * mus + 0.35 * np.sqrt(mus * lmax)
        raw_c = [complex(mu, nu) for mu, nu in zip(mus, nus)]
        schedule = [("cplx", s) for s in _spread_order(raw_c)]
    elif method == "aaa_rational":
        aaa_meta = compute_aaa_wave_poles(
            lmin=lmin,
            lmax=lmax,
            alpha=alpha,
            t_ref=t_ref,
            max_cplx=n_shifts,
            max_real=2,
        )
        schedule = aaa_meta["schedule"]
    else:
        raise ValueError(f"Unknown method: {method}")

    if method in ("conjugate_pair", "aaa_rational"):
        A_cplx = A.astype(np.complex128)
        ident_cplx = eye(n_dof, format="csc", dtype=np.complex128)

    step = 0
    while ncols < k_max and V_curr.shape[1] > 0:
        if method == "polynomial":
            ncols, V_curr = mgs2_append_inplace(Q_buf, ncols, A @ V_curr)
        else:
            kind, shift = schedule[step % len(schedule)]
            cache_key = (kind, shift)
            if cache_key not in lu_cache:
                if kind == "real":
                    if float(shift) <= 0.0:
                        lu_cache[cache_key] = splu(
                            A - float(shift) * ident_real,
                            permc_spec="MMD_AT_PLUS_A",
                            diag_pivot_thresh=0.0,
                        )
                    else:
                        lu_cache[cache_key] = splu(A - float(shift) * ident_real)
                else:
                    lu_cache[cache_key] = splu(A_cplx - complex(shift) * ident_cplx)
                lu_count += 1

            if kind == "real":
                W = lu_cache[cache_key].solve(V_curr)
                ncols, V_curr = mgs2_append_inplace(Q_buf, ncols, W)
            else:
                Z = lu_cache[cache_key].solve(V_curr.astype(np.complex128))
                ncols, V_re = mgs2_append_inplace(Q_buf, ncols, Z.real)
                if ncols >= k_max:
                    break
                ncols, V_im = mgs2_append_inplace(Q_buf, ncols, Z.imag)
                V_curr = V_im if V_im.shape[1] > 0 else V_re
        step += 1

    Q = Q_buf[:, : min(ncols, k_max)].copy()
    setup_time = time.perf_counter() - t0
    orth_err = float(np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), ord="fro"))
    return {
        "Q": Q,
        "lu_count": lu_count,
        "setup_time": setup_time,
        "orth_err": orth_err,
        "n_cols": int(Q.shape[1]),
        "aaa_meta": aaa_meta,
        "v3_meta": v3_meta,
    }


def solve_exact_eigh(
    A: csc_matrix,
    u0: np.ndarray,
    v0: np.ndarray,
    times: np.ndarray,
    alpha: float,
) -> Dict:
    """Compute exact reference solution via full dense eigh of A."""
    t0 = time.perf_counter()
    evals, evecs = eigh(A.toarray())
    eigh_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    omega = evals ** (0.5 * alpha)
    cu0 = evecs.T @ u0
    cv0 = evecs.T @ v0
    wt = omega[:, None] * times[None, :]
    c = np.cos(wt)
    s = np.sin(wt)
    U_ex = evecs @ (c * cu0[:, None] + (s / omega[:, None]) * cv0[:, None])
    V_ex = evecs @ (-(omega[:, None] * s) * cu0[:, None] + c * cv0[:, None])
    eval_time = time.perf_counter() - t1

    return {
        "U": U_ex,
        "V": V_ex,
        "evals": evals,
        "evecs": evecs,
        "eigh_time": eigh_time,
        "eval_time": eval_time,
    }


def solve_exact_dst(
    n_grid: int,
    u0: np.ndarray,
    v0: np.ndarray,
    times: np.ndarray,
    alpha: float,
) -> Dict:
    """
    Compute machine-precision exact reference solution of A = -Delta_h on (0,1)^2
    using the exact analytical Kronecker/2D-DST-I eigendecomposition.
    Identical to dense eigh up to floating-point roundoff (~1e-14).
    """
    t0 = time.perf_counter()
    h = 1.0 / (n_grid + 1)
    idx = np.arange(1, n_grid + 1, dtype=np.float64)
    lam1d = (4.0 / (h * h)) * (np.sin(idx * np.pi / (2.0 * (n_grid + 1))) ** 2)
    evals = (lam1d[:, None] + lam1d[None, :]).ravel()

    cu0 = dstn(u0.reshape(n_grid, n_grid), type=1, norm="ortho").ravel()
    cv0 = dstn(v0.reshape(n_grid, n_grid), type=1, norm="ortho").ravel()
    omega = evals ** (0.5 * alpha)
    wt = omega[:, None] * times[None, :]
    c = np.cos(wt)
    s = np.sin(wt)
    cU = c * cu0[:, None] + (s / omega[:, None]) * cv0[:, None]
    cV = -(omega[:, None] * s) * cu0[:, None] + c * cv0[:, None]

    n_times = len(times)
    U_ex = np.empty((n_grid * n_grid, n_times), dtype=np.float64)
    V_ex = np.empty((n_grid * n_grid, n_times), dtype=np.float64)
    for j in range(n_times):
        U_ex[:, j] = dstn(cU[:, j].reshape(n_grid, n_grid), type=1, norm="ortho").ravel()
        V_ex[:, j] = dstn(cV[:, j].reshape(n_grid, n_grid), type=1, norm="ortho").ravel()

    dst_time = time.perf_counter() - t0
    return {
        "U": U_ex,
        "V": V_ex,
        "evals": evals,
        "cU": cU,
        "dst_time": dst_time,
    }


def solve_reduced_wave(
    A: csc_matrix,
    Q: np.ndarray,
    u0: np.ndarray,
    v0: np.ndarray,
    times: np.ndarray,
    alpha: float,
) -> Dict:
    """Project A onto Q, eigendecompose H = Q^T A Q, and evaluate at all times."""
    t0 = time.perf_counter()
    AQ = A @ Q
    H = Q.T @ AQ
    H = 0.5 * (H + H.T)
    theta, W = eigh(H)
    theta = np.maximum(theta, 1e-14)
    proj_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    omega = theta ** (0.5 * alpha)
    cu0 = W.T @ (Q.T @ u0)
    cv0 = W.T @ (Q.T @ v0)
    wt = omega[:, None] * times[None, :]
    c = np.cos(wt)
    s = np.sin(wt)
    U_app = Q @ (W @ (c * cu0[:, None] + (s / omega[:, None]) * cv0[:, None]))
    V_app = Q @ (W @ (-(omega[:, None] * s) * cu0[:, None] + c * cv0[:, None]))
    query_time = time.perf_counter() - t1

    return {
        "U": U_app,
        "V": V_app,
        "proj_time": proj_time,
        "query_time": query_time,
    }


def prefix_energy_error(
    U_approx: np.ndarray,
    V_approx: np.ndarray,
    U_exact: np.ndarray,
    V_exact: np.ndarray,
    evals: np.ndarray,
    evecs: np.ndarray,
    alpha: float,
) -> float:
    """
    Strictly compute the physical Hamiltonian energy prefix error using dense
    eigenpairs (evals, evecs) of A:
        max_m sqrt( sum_{k<=m} (||A^(alpha/2) du_k||^2 + ||dv_k||^2)
                  / sum_{k<=m} (||A^(alpha/2)  u_k||^2 + || v_k||^2) )
    """
    dU = U_approx - U_exact
    dV = V_approx - V_exact
    lam_alpha = evals ** alpha

    c_dU = evecs.T @ dU
    c_U = evecs.T @ U_exact

    num_k = np.sum(lam_alpha[:, None] * (c_dU ** 2), axis=0) + np.sum(dV ** 2, axis=0)
    den_k = np.sum(lam_alpha[:, None] * (c_U ** 2), axis=0) + np.sum(V_exact ** 2, axis=0)

    return float(np.max(np.sqrt(np.cumsum(num_k) / np.cumsum(den_k))))


def prefix_energy_error_dst(
    U_approx: np.ndarray,
    V_approx: np.ndarray,
    U_exact: np.ndarray,
    V_exact: np.ndarray,
    evals_dst: np.ndarray,
    n_grid: int,
    alpha: float,
    cU_exact: Optional[np.ndarray] = None,
) -> float:
    """
    Exact physical Hamiltonian energy prefix error using the exact 2D DST-I
    eigenbasis of A = -Delta_h. Mathematically identical to prefix_energy_error
    with dense eigh, scaling to 80x80+ grids in milliseconds.
    """
    dU = U_approx - U_exact
    dV = V_approx - V_exact
    lam_alpha = evals_dst ** alpha
    n_times = U_exact.shape[1]

    num_k = np.empty(n_times, dtype=np.float64)
    den_k = np.empty(n_times, dtype=np.float64)
    for j in range(n_times):
        c_dU = dstn(dU[:, j].reshape(n_grid, n_grid), type=1, norm="ortho").ravel()
        if cU_exact is not None:
            c_U = cU_exact[:, j]
        else:
            c_U = dstn(U_exact[:, j].reshape(n_grid, n_grid), type=1, norm="ortho").ravel()
        num_k[j] = float(np.sum(lam_alpha * (c_dU ** 2)) + np.sum(dV[:, j] ** 2))
        den_k[j] = float(np.sum(lam_alpha * (c_U ** 2)) + np.sum(V_exact[:, j] ** 2))

    return float(np.max(np.sqrt(np.cumsum(num_k) / np.cumsum(den_k))))


def prefix_l2_error(
    U_approx: np.ndarray,
    V_approx: np.ndarray,
    U_exact: np.ndarray,
    V_exact: np.ndarray,
) -> float:
    """Compute Euclidean L2 prefix error (diagnostic only)."""
    dU = U_approx - U_exact
    dV = V_approx - V_exact
    num_k = np.sum(dU ** 2, axis=0) + np.sum(dV ** 2, axis=0)
    den_k = np.sum(U_exact ** 2, axis=0) + np.sum(V_exact ** 2, axis=0)
    return float(np.max(np.sqrt(np.cumsum(num_k) / np.cumsum(den_k))))


def run_unit_tests() -> Dict:
    """
    Run mandatory v3 invariant unit tests:
      1. ||Q^T Q - I||_F < 1e-13 for all 6 methods.
      2. Real-preserving conjugate_pair subspace invariance < 1e-13.
      3. Exact DST-I reference & energy norm match dense eigh to < 1e-12.
      4. prefix_energy_error strictly scales as (lmax/lmin)^(alpha/2).
      5. Exact Hamiltonian energy conservation drift < 1e-12.
      6. v3_auto selector dispatches correctly on smooth-stiff vs rough/low-stiff.
    """
    n_grid = 16
    alpha = 1.5
    t_ref = 0.10
    times = np.linspace(t_ref / 10, t_ref, 10)
    A = build_laplacian_2d(n_grid)
    u0, v0 = make_smooth_gaussian_source(n_grid)
    B = np.column_stack([u0, v0])

    ref_eigh = solve_exact_eigh(A, u0, v0, times, alpha)
    ref_dst = solve_exact_dst(n_grid, u0, v0, times, alpha)
    evals, evecs = ref_eigh["evals"], ref_eigh["evecs"]
    lmin, lmax = float(evals[0]), float(evals[-1])

    # Test 1: Strict orthogonality ||Q^T Q - I||_F < 1e-13 for all 6 methods
    all_methods = [
        "polynomial",
        "real_shift",
        "conjugate_pair",
        "aaa_rational",
        "v3_hybrid_reused",
        "v3_auto",
    ]
    orth_results = {}
    for method in all_methods:
        res = build_rational_krylov_basis(
            A, B, method, k_max=48, lmin=lmin, lmax=lmax, alpha=alpha, t_ref=t_ref
        )
        assert res["orth_err"] < 1e-13, (
            f"Orthogonality failed for {method}: {res['orth_err']:.2e}"
        )
        assert res["Q"].dtype == np.float64, f"Basis must be real float64 for {method}"
        orth_results[method] = res["orth_err"]

    # Test 2: Exact conjugate-pair Krylov subspace invariance
    sigma = 250.0 + 180.0j
    ident_c = eye(A.shape[0], format="csc", dtype=np.complex128)
    A_c = A.astype(np.complex128)
    Z1 = splu(A_c - sigma * ident_c).solve(B.astype(np.complex128))
    Z2 = splu(A_c - np.conj(sigma) * ident_c).solve(B.astype(np.complex128))
    Q_real, _ = mgs2_append(None, B)
    Q_real, _ = mgs2_append(Q_real, Z1.real)
    Q_real, _ = mgs2_append(Q_real, Z1.imag)
    C_span = np.hstack([B.astype(np.complex128), Z1, Z2])
    proj_residual = float(
        np.linalg.norm(C_span - Q_real @ (Q_real.T @ C_span), ord="fro")
        / np.linalg.norm(C_span, ord="fro")
    )
    assert proj_residual < 1e-13, (
        f"Conjugate-pair invariance failed: residual={proj_residual:.2e}"
    )

    # Test 3: DST-I exact reference & energy norm match dense eigh to < 1e-12
    dst_u_diff = float(
        np.linalg.norm(ref_dst["U"] - ref_eigh["U"]) / np.linalg.norm(ref_eigh["U"])
    )
    dst_v_diff = float(
        np.linalg.norm(ref_dst["V"] - ref_eigh["V"]) / np.linalg.norm(ref_eigh["V"])
    )
    assert dst_u_diff < 1e-12 and dst_v_diff < 1e-12, (
        f"DST vs eigh mismatch: U={dst_u_diff:.2e}, V={dst_v_diff:.2e}"
    )

    red_test = solve_reduced_wave(
        A,
        build_rational_krylov_basis(
            A, B, "v3_hybrid_reused", 24, lmin, lmax, alpha, t_ref
        )["Q"],
        u0,
        v0,
        times,
        alpha,
    )
    e_eigh = prefix_energy_error(
        red_test["U"], red_test["V"], ref_eigh["U"], ref_eigh["V"], evals, evecs, alpha
    )
    e_dst = prefix_energy_error_dst(
        red_test["U"],
        red_test["V"],
        ref_dst["U"],
        ref_dst["V"],
        ref_dst["evals"],
        n_grid,
        alpha,
        cU_exact=ref_dst["cU"],
    )
    energy_norm_rel_diff = abs(e_eigh - e_dst) / max(e_eigh, 1e-30)
    assert energy_norm_rel_diff < 1e-12, (
        f"Energy norm DST vs eigh mismatch: {energy_norm_rel_diff:.2e}"
    )

    # Test 4: prefix_energy_error strictly scales as (lmax/lmin)^(alpha/2)
    phi_low = evecs[:, 0:1]
    phi_high = evecs[:, -1:]
    eps = 1e-3
    U_base = np.repeat(phi_low, len(times), axis=1)
    V_base = np.zeros_like(U_base)
    U_pert = U_base + eps * np.repeat(phi_high, len(times), axis=1)
    e_energy = prefix_energy_error(U_pert, V_base, U_base, V_base, evals, evecs, alpha)
    e_l2 = prefix_l2_error(U_pert, V_base, U_base, V_base)
    expected_ratio = float((evals[-1] / evals[0]) ** (0.5 * alpha))
    observed_ratio = float(e_energy / e_l2)
    assert abs(observed_ratio - expected_ratio) / expected_ratio < 1e-12

    # Test 5: Exact Hamiltonian energy conservation
    lam_a = evals ** alpha
    cU = evecs.T @ ref_eigh["U"]
    energies = np.sum(lam_a[:, None] * (cU ** 2), axis=0) + np.sum(
        ref_eigh["V"] ** 2, axis=0
    )
    e0 = float(np.sum(lam_a * ((evecs.T @ u0) ** 2)) + np.sum(v0 ** 2))
    energy_drift = float(np.max(np.abs(energies - e0)) / e0)
    assert energy_drift < 1e-12, f"Exact energy conservation failed: {energy_drift:.2e}"

    # Test 6: v3_auto selector behavior on 48x48 smooth (T=0.50) vs white noise (T=0.10)
    A48 = build_laplacian_2d(48)
    u48_s, v48_s = make_smooth_gaussian_source(48)
    u48_n, v48_n = make_white_noise_source(48, seed=42)
    ref48_evals = solve_exact_dst(48, u48_s, v48_s, np.array([0.10]), alpha)["evals"]
    lmin48, lmax48 = float(ref48_evals.min()), float(ref48_evals.max())
    sel_smooth = build_rational_krylov_basis(
        A48, np.column_stack([u48_s, v48_s]), "v3_auto", 24, lmin48, lmax48, alpha, 0.50
    )["v3_meta"]["selected_strategy"]
    sel_noise = build_rational_krylov_basis(
        A48, np.column_stack([u48_n, v48_n]), "v3_auto", 24, lmin48, lmax48, alpha, 0.10
    )["v3_meta"]["selected_strategy"]
    # Smooth + 0.5% physical energy high-frequency perturbation should fall back to polynomial
    cu48_s = dstn(u48_s.reshape(48, 48), type=1, norm="ortho").ravel()
    cu48_n = dstn(u48_n.reshape(48, 48), type=1, norm="ortho").ravel()
    e48_s = float(np.sqrt(np.sum((ref48_evals ** alpha) * (cu48_s ** 2)) + np.sum(v48_s ** 2)))
    e48_n = float(np.sqrt(np.sum((ref48_evals ** alpha) * (cu48_n ** 2)) + np.sum(v48_n ** 2)))
    eps_hf = float(np.sqrt(0.005) * (e48_s / e48_n))
    u48_hf = u48_s + eps_hf * u48_n
    v48_hf = v48_s + eps_hf * v48_n
    sel_hf = build_rational_krylov_basis(
        A48, np.column_stack([u48_hf, v48_hf]), "v3_auto", 24, lmin48, lmax48, alpha, 0.50
    )["v3_meta"]["selected_strategy"]
    assert sel_smooth == "v3_hybrid_reused", f"Expected hybrid on smooth stiff, got {sel_smooth}"
    assert sel_noise == "polynomial", f"Expected polynomial on white noise, got {sel_noise}"
    assert sel_hf == "polynomial", f"Expected polynomial on smooth+0.5%HF, got {sel_hf}"

    return {
        "passed": True,
        "orthogonality_fro_errors": orth_results,
        "conjugate_pair_invariance_residual": proj_residual,
        "dst_vs_eigh_rel_diff": {"U": dst_u_diff, "V": dst_v_diff, "energy_norm": energy_norm_rel_diff},
        "energy_vs_l2_ratio_check": {"expected": expected_ratio, "observed": observed_ratio},
        "exact_energy_conservation_drift": energy_drift,
        "v3_auto_dispatch_check": {
            "smooth_48_T05": sel_smooth,
            "noise_48_T01": sel_noise,
            "smooth_plus_0p5pct_hf_48_T05": sel_hf,
        },
    }


if __name__ == "__main__":
    summary = run_unit_tests()
    print("All v3 unit tests PASSED:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
