"""
02_fractional-wave-bases (v2):
Rigorous Block Rational Arnoldi methods for 2D space-fractional wave equations:
    u_tt + A^alpha u = 0,   u(0) = u0,   u_t(0) = v0,
where A = -Delta_h is the 2D 5-point Dirichlet discrete Laplacian on (0, 1)^2.

P0 fixes implemented in v2:
1. Global double Modified Gram-Schmidt (MGS2) + local rank-checked QR at every
   step for all 4 methods (polynomial, real_shift, conjugate_pair, aaa_rational),
   guaranteeing ||Q^T Q - I||_F < 1e-11 (typically ~1e-15).
2. Real-preserving conjugate_pair update: solves (A - sigma I)^{-1} V once, then
   sequentially orthogonalizes Re(Z) and Im(Z) into real Q via MGS2 without
   splitting QR and recombining complex vectors.
3. Wave-kernel AAA pole selection: runs AAA directly on cos(T * lambda^(alpha/2))
   over [lmin, lmax] to extract mixed negative-real (branch-cut) and
   complex-conjugate (oscillatory) poles with Froissart doublet filtering.
4. Exact physical Hamiltonian energy norm prefix_energy_error using exact eigh
   spectral decomposition of A (||A^(alpha/2) w||^2 = sum lambda_i^alpha c_i^2).
5. Honest source generators: Case A (smooth Dirichlet-compatible local Gaussian)
   and Case B (full-spectrum spatial white noise).
"""

from __future__ import annotations

import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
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
    Case A: Smooth, Dirichlet-compatible local Gaussian wavepackets.
    Uses a sin^4(pi*x)*sin^4(pi*y) envelope so u0, v0 and their Laplacians
    vanish smoothly on the boundary (eliminating Gibbs spectral tails).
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


def make_white_noise_source(
    n_grid: int, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Case B: Full-spectrum spatial white noise initial state (u0, v0)."""
    rng = np.random.default_rng(seed)
    n_dof = n_grid * n_grid
    u0 = rng.standard_normal(n_dof)
    v0 = rng.standard_normal(n_dof)
    u0 /= np.linalg.norm(u0)
    v0 /= np.linalg.norm(v0)
    return u0, v0


def mgs2_append(
    Q: Optional[np.ndarray],
    W: np.ndarray,
    tol: float = 1e-13,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Orthonormalize block W against existing global orthonormal basis Q using
    double Modified Gram-Schmidt (MGS2) followed by local MGS2/QR with
    rank-deficiency deflation.
    """
    W_arr = np.asarray(W, dtype=np.float64).copy()
    if W_arr.ndim == 1:
        W_arr = W_arr[:, None]
    orig_norms = np.linalg.norm(W_arr, axis=0)

    # Two global orthogonalization passes against Q (CGS2/MGS2 against orthonormal Q)
    if Q is not None and Q.shape[1] > 0:
        W_arr -= Q @ (Q.T @ W_arr)
        W_arr -= Q @ (Q.T @ W_arr)

    # Local MGS2 + final re-orthogonalization pass per column
    new_cols: List[np.ndarray] = []
    for j in range(W_arr.shape[1]):
        if orig_norms[j] == 0.0:
            continue
        v = W_arr[:, j].copy()
        for _ in range(2):
            for c in new_cols:
                v -= np.dot(c, v) * c
        nrm = np.linalg.norm(v)
        if nrm <= tol * max(1.0, orig_norms[j]):
            continue
        v /= nrm
        # Final safety re-orthogonalization against global Q and local columns
        if Q is not None and Q.shape[1] > 0:
            v -= Q @ (Q.T @ v)
        for c in new_cols:
            v -= np.dot(c, v) * c
        nrm2 = np.linalg.norm(v)
        if nrm2 > tol:
            new_cols.append(v / nrm2)

    if not new_cols:
        empty = np.zeros((W_arr.shape[0], 0), dtype=np.float64)
        if Q is None:
            return empty, empty
        return Q, empty

    V_new = np.column_stack(new_cols)
    if Q is None or Q.shape[1] == 0:
        return V_new, V_new
    return np.hstack([Q, V_new]), V_new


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

    # Set max_terms above the Nyquist half-cycle count so AAA converges cleanly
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
                0, len(real_candidates) - 1, min(max_real, len(real_candidates)), dtype=int
            )
        ]
        if real_candidates
        else []
    )
    sel_cplx = (
        [
            cplx_candidates[i][1]
            for i in np.linspace(
                0, len(cplx_candidates) - 1, min(max_cplx, len(cplx_candidates)), dtype=int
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
    Build an orthonormal real Block (Rational) Arnoldi basis Q of at most k_max
    columns using strict global MGS2 + local QR at every step.

    Methods:
      - 'polynomial': Block Arnoldi with A * V_curr (0 LU factorizations).
      - 'real_shift': Block Rational Arnoldi with cyclic log-spaced negative
        real shifts on [-lmax, -lmin].
      - 'conjugate_pair': Real-preserving Block Rational Arnoldi with complex
        conjugate shift pairs arching over [lmin, lmax]. Solves (A - sigma I) Z = V
        once, then sequentially orthogonalizes Re(Z) and Im(Z) into real Q.
      - 'aaa_rational': Mixed real + complex-conjugate poles extracted via AAA
        approximation of the fractional wave kernel cos(t_ref * lambda^(alpha/2)).
    """
    t0 = time.perf_counter()
    n_dof = A.shape[0]
    ident_real = eye(n_dof, format="csc")
    ident_cplx = eye(n_dof, format="csc", dtype=np.complex128)
    A_cplx = A.astype(np.complex128) if method in ("conjugate_pair", "aaa_rational") else None

    Q, V_curr = mgs2_append(None, B)
    lu_cache: Dict = {}
    lu_count = 0
    aaa_meta: Optional[Dict] = None

    if method == "polynomial":
        schedule = []
    elif method == "real_shift":
        raw = list(-np.geomspace(lmin, lmax, n_shifts))
        schedule = [("real", float(s)) for s in _spread_order(raw)]
    elif method == "conjugate_pair":
        mus = np.geomspace(lmin, lmax, n_shifts)
        nus = 0.55 * mus + 0.35 * np.sqrt(mus * lmax)
        raw = [complex(mu, nu) for mu, nu in zip(mus, nus)]
        schedule = [("cplx", s) for s in _spread_order(raw)]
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

    step = 0
    while Q.shape[1] < k_max:
        if V_curr.shape[1] == 0:
            break

        if method == "polynomial":
            W = A @ V_curr
            Q, V_new = mgs2_append(Q, W)
            if V_new.shape[1] == 0:
                break
            V_curr = V_new
        else:
            kind, shift = schedule[step % len(schedule)]
            cache_key = (kind, shift)
            if cache_key not in lu_cache:
                if kind == "real":
                    lu_cache[cache_key] = splu(A - float(shift) * ident_real)
                else:
                    lu_cache[cache_key] = splu(A_cplx - complex(shift) * ident_cplx)
                lu_count += 1

            if kind == "real":
                W = lu_cache[cache_key].solve(V_curr)
                Q, V_new = mgs2_append(Q, W)
                if V_new.shape[1] == 0:
                    break
                V_curr = V_new
            else:
                # Real-preserving conjugate pair update:
                # span_C{(A - s I)^{-1} V, (A - conj(s) I)^{-1} V}
                # = span_C{Re(Z), Im(Z)}
                Z = lu_cache[cache_key].solve(V_curr.astype(np.complex128))
                Q, V_re = mgs2_append(Q, Z.real)
                if Q.shape[1] >= k_max:
                    Q = Q[:, :k_max]
                    break
                Q, V_im = mgs2_append(Q, Z.imag)
                V_curr = V_im if V_im.shape[1] > 0 else V_re
                if V_curr.shape[1] == 0:
                    break
        step += 1

    if Q.shape[1] > k_max:
        Q = Q[:, :k_max]

    setup_time = time.perf_counter() - t0
    orth_err = float(np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1]), ord="fro"))
    return {
        "Q": Q,
        "lu_count": lu_count,
        "setup_time": setup_time,
        "orth_err": orth_err,
        "n_cols": int(Q.shape[1]),
        "aaa_meta": aaa_meta,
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
    Strictly compute the physical Hamiltonian energy prefix error:
        max_m sqrt( sum_{k<=m} (||A^(alpha/2) du_k||^2 + ||dv_k||^2)
                  / sum_{k<=m} (||A^(alpha/2)  u_k||^2 + || v_k||^2) )
    using the exact eigenpairs (evals, evecs) of A.
    """
    dU = U_approx - U_exact
    dV = V_approx - V_exact
    lam_alpha = evals ** alpha

    c_dU = evecs.T @ dU
    c_U = evecs.T @ U_exact

    num_k = np.sum(lam_alpha[:, None] * (c_dU ** 2), axis=0) + np.sum(dV ** 2, axis=0)
    den_k = np.sum(lam_alpha[:, None] * (c_U ** 2), axis=0) + np.sum(V_exact ** 2, axis=0)

    cum_num = np.cumsum(num_k)
    cum_den = np.cumsum(den_k)
    return float(np.max(np.sqrt(cum_num / cum_den)))


def prefix_l2_error(
    U_approx: np.ndarray,
    V_approx: np.ndarray,
    U_exact: np.ndarray,
    V_exact: np.ndarray,
) -> float:
    """Compute Euclidean L2 prefix error (diagnostic only, never replaces energy norm)."""
    dU = U_approx - U_exact
    dV = V_approx - V_exact
    num_k = np.sum(dU ** 2, axis=0) + np.sum(dV ** 2, axis=0)
    den_k = np.sum(U_exact ** 2, axis=0) + np.sum(V_exact ** 2, axis=0)
    return float(np.max(np.sqrt(np.cumsum(num_k) / np.cumsum(den_k))))


def run_unit_tests() -> Dict:
    """
    Run mandatory P0 invariant unit tests:
      1. ||Q^T Q - I||_F < 1e-11 for all 4 methods.
      2. Real-preserving conjugate_pair subspace invariance against exact complex span.
      3. prefix_energy_error strictly incorporates A and alpha (not Euclidean L2).
      4. Exact eigh solver conserves discrete Hamiltonian energy to < 1e-12.
    """
    n_grid = 16
    alpha = 1.5
    t_ref = 0.10
    times = np.linspace(t_ref / 10, t_ref, 10)
    A = build_laplacian_2d(n_grid)
    u0, v0 = make_smooth_gaussian_source(n_grid)
    B = np.column_stack([u0, v0])

    ref = solve_exact_eigh(A, u0, v0, times, alpha)
    evals, evecs = ref["evals"], ref["evecs"]
    lmin, lmax = float(evals[0]), float(evals[-1])

    # Test 1: Global orthogonality ||Q^T Q - I||_F < 1e-11 for all 4 methods
    orth_results = {}
    for method in ["polynomial", "real_shift", "conjugate_pair", "aaa_rational"]:
        res = build_rational_krylov_basis(
            A, B, method, k_max=48, lmin=lmin, lmax=lmax, alpha=alpha, t_ref=t_ref
        )
        assert res["orth_err"] < 1e-11, (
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
    # Build real basis via our sequential Re/Im MGS2
    Q_real, _ = mgs2_append(None, B)
    Q_real, _ = mgs2_append(Q_real, Z1.real)
    Q_real, _ = mgs2_append(Q_real, Z1.imag)
    # Every vector in complex Krylov span {B, Z1, Z2} must have zero residual outside Q_real
    C_span = np.hstack([B.astype(np.complex128), Z1, Z2])
    proj_residual = np.linalg.norm(
        C_span - Q_real @ (Q_real.T @ C_span), ord="fro"
    ) / np.linalg.norm(C_span, ord="fro")
    assert proj_residual < 1e-11, (
        f"Conjugate-pair Krylov invariance failed: residual={proj_residual:.2e}"
    )

    # Test 3: prefix_energy_error genuinely uses A and alpha
    # Perturb U_exact along the highest eigenmode vs lowest eigenmode
    phi_low = evecs[:, 0:1]
    phi_high = evecs[:, -1:]
    eps = 1e-3
    U_zero = np.zeros_like(ref["U"])
    V_unit = np.zeros_like(ref["V"])
    V_unit[0, :] = 1.0  # unit velocity energy
    # Exact state = (phi_low, 0), perturbed by eps * phi_high in u
    U_base = np.repeat(phi_low, len(times), axis=1)
    V_base = np.zeros_like(U_base)
    U_pert = U_base + eps * np.repeat(phi_high, len(times), axis=1)
    e_energy = prefix_energy_error(U_pert, V_base, U_base, V_base, evals, evecs, alpha)
    e_l2 = prefix_l2_error(U_pert, V_base, U_base, V_base)
    expected_ratio = (evals[-1] / evals[0]) ** (0.5 * alpha)
    observed_ratio = e_energy / e_l2
    assert abs(observed_ratio - expected_ratio) / expected_ratio < 1e-12, (
        f"prefix_energy_error mismatch: observed ratio {observed_ratio} vs {expected_ratio}"
    )

    # Test 4: Exact Hamiltonian energy conservation
    lam_a = evals ** alpha
    cU = evecs.T @ ref["U"]
    energies = np.sum(lam_a[:, None] * (cU ** 2), axis=0) + np.sum(ref["V"] ** 2, axis=0)
    e0 = np.sum(lam_a * ((evecs.T @ u0) ** 2)) + np.sum(v0 ** 2)
    energy_drift = float(np.max(np.abs(energies - e0)) / e0)
    assert energy_drift < 1e-12, f"Exact energy conservation failed: {energy_drift:.2e}"

    return {
        "passed": True,
        "orthogonality_fro_errors": orth_results,
        "conjugate_pair_invariance_residual": float(proj_residual),
        "energy_vs_l2_ratio_check": {
            "expected": float(expected_ratio),
            "observed": float(observed_ratio),
        },
        "exact_energy_conservation_drift": energy_drift,
    }


if __name__ == "__main__":
    summary = run_unit_tests()
    print("All unit tests PASSED:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
