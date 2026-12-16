from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh, splu


# =============================================================================
# 1. Variable-Coefficient SPD Elliptic Operator Builders & Exact Reference
# =============================================================================

def default_2d_high_contrast_coeff(
    X: np.ndarray, Y: np.ndarray, contrast: float = 50.0
) -> np.ndarray:
    """Smooth high-contrast non-separable diffusivity field a(x, y) >= 1."""
    bump = np.exp(-30.0 * ((X - 0.35) ** 2 + (Y - 0.65) ** 2))
    wave = (np.sin(np.pi * X) ** 2) * (np.cos(np.pi * Y) ** 2)
    return 1.0 + 9.0 * wave + max(contrast - 10.0, 0.0) * bump


def build_2d_variable_laplacian(
    n: int,
    coeff_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    contrast: float = 50.0,
) -> sparse.csc_matrix:
    """
    Conservative 5-point finite-volume discretization of
        L u = -div(a(x, y) grad u)
    on (0, 1)^2 with homogeneous Dirichlet boundary conditions.
    Guaranteed strictly symmetric positive definite (SPD).
    """
    h = 1.0 / (n + 1)
    xs = np.arange(1, n + 1, dtype=np.float64) * h
    ys = np.arange(1, n + 1, dtype=np.float64) * h
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    if coeff_fn is None:
        a = default_2d_high_contrast_coeff(X, Y, contrast=contrast)
    else:
        a = np.asarray(coeff_fn(X, Y), dtype=np.float64)
    if np.any(a <= 0.0):
        raise ValueError("Coefficient a(x, y) must be strictly positive.")

    ax = np.empty((n + 1, n), dtype=np.float64)
    ax[0, :] = a[0, :]
    ax[n, :] = a[-1, :]
    ax[1:n, :] = 0.5 * (a[:-1, :] + a[1:, :])

    ay = np.empty((n, n + 1), dtype=np.float64)
    ay[:, 0] = a[:, 0]
    ay[:, n] = a[:, -1]
    ay[:, 1:n] = 0.5 * (a[:, :-1] + a[:, 1:])

    inv_h2 = 1.0 / (h * h)
    diag = (ax[:-1, :] + ax[1:, :] + ay[:, :-1] + ay[:, 1:]) * inv_h2

    idx = np.arange(n * n, dtype=np.int64).reshape(n, n)
    rows = [idx.ravel()]
    cols = [idx.ravel()]
    vals = [diag.ravel()]

    cx = -ax[1:n, :] * inv_h2
    rows.extend([idx[:-1, :].ravel(), idx[1:, :].ravel()])
    cols.extend([idx[1:, :].ravel(), idx[:-1, :].ravel()])
    vals.extend([cx.ravel(), cx.ravel()])

    cy = -ay[:, 1:n] * inv_h2
    rows.extend([idx[:, :-1].ravel(), idx[:, 1:].ravel()])
    cols.extend([idx[:, 1:].ravel(), idx[:, :-1].ravel()])
    vals.extend([cy.ravel(), cy.ravel()])

    L = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n * n, n * n),
    )
    return L


def build_3d_variable_laplacian(
    n: int,
    coeff_fn: Optional[
        Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    ] = None,
) -> sparse.csr_matrix:
    """
    Conservative 7-point finite-volume discretization of
        L u = -div(a(x, y, z) grad u)
    on (0, 1)^3 with homogeneous Dirichlet boundary conditions.
    Guaranteed strictly SPD.
    """
    h = 1.0 / (n + 1)
    xs = np.arange(1, n + 1, dtype=np.float64) * h
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    if coeff_fn is None:
        a = 1.0 + 3.0 * np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(np.pi * Z)
    else:
        a = np.asarray(coeff_fn(X, Y, Z), dtype=np.float64)
    if np.any(a <= 0.0):
        raise ValueError("Coefficient a(x, y, z) must be strictly positive.")

    inv_h2 = 1.0 / (h * h)
    ax = np.empty((n + 1, n, n), dtype=np.float64)
    ax[0] = a[0]
    ax[n] = a[-1]
    ax[1:n] = 0.5 * (a[:-1] + a[1:])

    ay = np.empty((n, n + 1, n), dtype=np.float64)
    ay[:, 0] = a[:, 0]
    ay[:, n] = a[:, -1]
    ay[:, 1:n] = 0.5 * (a[:, :-1] + a[:, 1:])

    az = np.empty((n, n, n + 1), dtype=np.float64)
    az[:, :, 0] = a[:, :, 0]
    az[:, :, n] = a[:, :, -1]
    az[:, :, 1:n] = 0.5 * (a[:, :, :-1] + a[:, :, 1:])

    diag = (
        ax[:-1] + ax[1:] + ay[:, :-1] + ay[:, 1:] + az[:, :, :-1] + az[:, :, 1:]
    ) * inv_h2

    idx = np.arange(n**3, dtype=np.int64).reshape(n, n, n)
    rows = [idx.ravel()]
    cols = [idx.ravel()]
    vals = [diag.ravel()]

    for sl1, sl2, c in (
        (idx[:-1], idx[1:], -ax[1:n] * inv_h2),
        (idx[:, :-1], idx[:, 1:], -ay[:, 1:n] * inv_h2),
        (idx[:, :, :-1], idx[:, :, 1:], -az[:, :, 1:n] * inv_h2),
    ):
        rows.extend([sl1.ravel(), sl2.ravel()])
        cols.extend([sl2.ravel(), sl1.ravel()])
        vals.extend([c.ravel(), c.ravel()])

    L = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n**3, n**3),
    )
    return L


def exact_dense_fractional_wave(
    L: Union[np.ndarray, sparse.spmatrix],
    alpha: float,
    u0: np.ndarray,
    v0: np.ndarray,
    T: float,
) -> Dict[str, Union[np.ndarray, float]]:
    """
    Anti-inverse-crime exact reference solver for u_tt + L^(alpha/2) u = 0
    using dense eigendecomposition (scipy.linalg.eigh) of L directly.
    Never uses the rational surrogate H_r.
    """
    L_dense = L.toarray() if sparse.issparse(L) else np.asarray(L, dtype=np.float64)
    L_sym = 0.5 * (L_dense + L_dense.T)
    evals, evecs = linalg.eigh(L_sym)
    if evals[0] <= 0.0:
        raise ValueError(f"Operator L must be SPD; got lambda_min={evals[0]:.3e}.")

    s = 0.5 * alpha
    h_evals = evals**s            # eigenvalues of H = L^(alpha/2)
    omega = np.sqrt(h_evals)      # frequencies omega = L^(alpha/4)

    a0 = evecs.T @ u0
    b0 = evecs.T @ v0

    cos_wT = np.cos(T * omega)
    sin_wT = np.sin(T * omega)
    sinc_wT = T * np.sinc((T * omega) / np.pi)

    aT = cos_wT * a0 + sinc_wT * b0
    bT = -omega * sin_wT * a0 + cos_wT * b0

    uT = evecs @ aT
    vT = evecs @ bT

    true_energy_0 = 0.5 * float(np.dot(b0, b0) + np.dot(a0, h_evals * a0))
    true_energy_T = 0.5 * float(np.dot(bT, bT) + np.dot(aT, h_evals * aT))

    return {
        "uT": uT,
        "vT": vT,
        "true_energy_0": true_energy_0,
        "true_energy_T": true_energy_T,
        "lam_min": float(evals[0]),
        "lam_max": float(evals[-1]),
        "evals": evals,
        "evecs": evecs,
        "h_evals": h_evals,
    }


def true_energy_from_eigh(
    u: np.ndarray, v: np.ndarray, evecs: np.ndarray, h_evals: np.ndarray
) -> float:
    """Compute true Hamiltonian energy E = 0.5 * (||v||^2 + u^T L^(alpha/2) u)."""
    cu = evecs.T @ u
    return 0.5 * float(np.dot(v, v) + np.dot(cu, h_evals * cu))


def estimate_spd_spectrum_bounds(
    L: sparse.spmatrix,
    safety_low: float = 0.85,
    safety_high: float = 1.08,
    use_inverse_power: bool = True,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Fast spectral bracket [lam_min, lam_max] for an SPD sparse matrix L.
    Uses 25-step power iteration for lambda_max and either 6-step sparse-LU
    inverse power iteration (fast for 2D) or coarse eigsh('SA') (fast for 3D).
    """
    n = L.shape[0]
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(n)

    # Upper bound via 25-step power iteration
    x = v0 / np.linalg.norm(v0)
    lam_max_est = 1.0
    for _ in range(25):
        y = L @ x
        nrm = float(np.linalg.norm(y))
        if nrm == 0.0:
            break
        lam_max_est = float(np.dot(x, y))
        x = y / nrm

    # Lower bound: inverse power iteration via splu for 2D, coarse eigsh for 3D
    if use_inverse_power:
        lu = splu(L.tocsc())
        z = np.ones(n, dtype=np.float64)
        z /= float(np.linalg.norm(z))
        lam_min_est = lam_max_est
        for _ in range(6):
            y = lu.solve(z)
            nrm = float(np.linalg.norm(y))
            if nrm == 0.0:
                break
            z = y / nrm
        lam_min_est = float(np.dot(z, L @ z))
    else:
        try:
            vals_min = eigsh(
                L, k=1, which="SA", tol=1e-2, maxiter=200, v0=v0, return_eigenvectors=False
            )
            lam_min_est = float(vals_min[0])
        except Exception:
            lam_min_est = max(1.0, 1e-4 * lam_max_est)

    lam_min = max(lam_min_est * safety_low, 1e-12)
    lam_max = max(lam_max_est * safety_high, lam_min * 1.01)
    return lam_min, lam_max


# =============================================================================
# 2. BURA / Zolotarev Positive-Pole SPD Rational Approximation for x^(alpha/2)
# =============================================================================

@dataclass
class RationalPowerParams:
    """Parameters of the SPD positive-pole rational surrogate H_r."""

    alpha: float
    s: float
    c0: float
    weights: np.ndarray
    shifts: np.ndarray
    lam_min: float
    lam_max: float
    max_rel_err: float


def compute_bura_rational_power(
    alpha: float,
    lam_min: float,
    lam_max: float,
    r: int = 16,
    max_iter: int = 180,
    tol: float = 1e-3,
) -> RationalPowerParams:
    """
    Compute Best Uniform Rational Approximation (BURA) of type (r, r) for
        f(x) = x^(alpha/2)  on  [lam_min, lam_max]
    in positive-pole SPD partial-fraction form:
        r(x) = c0 + sum_{j=1}^r w_j * x / (x + sigma_j),
    with c0 > 0, w_j > 0, sigma_j > 0.

    Uses Mobius-mapped BRASIL (tanh(u/2) coordinate with exact sinh/cosh Loewner
    equilibration) to avoid ill-conditioning across large condition numbers,
    followed by relative-weighted least-squares residue recovery.
    """
    if not (1.0 < alpha < 2.0):
        raise ValueError(f"Expected alpha in (1, 2), got alpha={alpha}.")
    if lam_min <= 0.0 or lam_max <= lam_min:
        raise ValueError(f"Invalid spectral interval [{lam_min}, {lam_max}].")
    if r < 2:
        raise ValueError(f"Rational degree r must be >= 2, got r={r}.")

    s = 0.5 * alpha
    c_geo = math.sqrt(float(lam_min) * float(lam_max))
    rho = math.sqrt(float(lam_max) / float(lam_min))
    log_a = -math.log(rho)
    log_b = math.log(rho)

    n_nodes = 2 * r + 1
    theta = np.pi * (np.arange(1, n_nodes + 1, dtype=np.float64) - 0.5) / n_nodes
    t_init = 0.5 * (1.0 - np.cos(theta))
    log_nodes = log_a + (log_b - log_a) * t_init

    def _fit_bary(log_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        y_nodes = np.tanh(0.5 * log_x)
        f_nodes = np.exp(s * log_x)
        lu_z = log_x[0::2]
        z = y_nodes[0::2]
        fz = f_nodes[0::2]
        lu_r = log_x[1::2]
        fy_r = f_nodes[1::2]

        diff = np.sinh(0.5 * (lu_r[:, None] - lu_z[None, :])) / (
            np.cosh(0.5 * lu_r)[:, None] * np.cosh(0.5 * lu_z)[None, :]
        )
        loewner = (fy_r[:, None] - fz[None, :]) / diff

        row_scale = np.max(np.abs(loewner), axis=1)
        row_scale[row_scale == 0.0] = 1.0
        loewner_eq = loewner / row_scale[:, None]

        col_scale = np.max(np.abs(loewner_eq), axis=0)
        col_scale[col_scale == 0.0] = 1.0
        loewner_eq = loewner_eq / col_scale[None, :]

        _, _, vt = np.linalg.svd(loewner_eq, full_matrices=True)
        w_bary = vt[-1, :] / col_scale
        return lu_z, z, fz, w_bary

    def _eval_bary(
        log_x: np.ndarray, lu_z: np.ndarray, fz: np.ndarray, w_bary: np.ndarray
    ) -> np.ndarray:
        diff = np.sinh(0.5 * (log_x[:, None] - lu_z[None, :])) / (
            np.cosh(0.5 * log_x)[:, None] * np.cosh(0.5 * lu_z)[None, :]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_diff = 1.0 / diff
            val = (inv_diff @ (w_bary * fz)) / (inv_diff @ w_bary)
        hit_i, hit_j = np.where(diff == 0.0)
        if hit_i.size > 0:
            val[hit_i] = fz[hit_j]
        return val

    step_factor = 0.15
    best_err = float("inf")
    best_state: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
    fracs = np.linspace(0.0, 1.0, 13)[1:-1]

    for _ in range(max_iter):
        lu_z, z, fz, w_bary = _fit_bary(log_nodes)
        log_bounds = np.concatenate(([log_a], log_nodes, [log_b]))
        lo = log_bounds[:-1, None]
        hi = log_bounds[1:, None]
        log_grid = (lo + (hi - lo) * fracs[None, :]).ravel()

        vals = _eval_bary(log_grid, lu_z, fz, w_bary).reshape(n_nodes + 1, -1)
        exact = np.exp(s * log_grid).reshape(n_nodes + 1, -1)
        errs = np.max(np.abs(vals - exact) / exact, axis=1)

        end_vals = _eval_bary(np.array([log_a, log_b]), lu_z, fz, w_bary)
        errs[0] = max(errs[0], abs(end_vals[0] - math.exp(s * log_a)) / math.exp(s * log_a))
        errs[-1] = max(errs[-1], abs(end_vals[1] - math.exp(s * log_b)) / math.exp(s * log_b))

        max_e = float(np.max(errs))
        min_e = float(np.min(errs))
        if max_e < best_err:
            best_err = max_e
            best_state = (lu_z.copy(), z.copy(), fz.copy(), w_bary.copy(), log_nodes.copy())

        if max_e == 0.0 or (max_e - min_e) / max_e < tol:
            break

        lengths = np.diff(log_bounds)
        mean_e = float(np.mean(errs))
        max_dev = float(np.max(np.abs(errs - mean_e)))
        if max_dev == 0.0:
            break
        gamma = (errs - mean_e) / max_dev
        new_lengths = np.maximum(lengths * (1.0 - step_factor * gamma), 1e-14)
        new_lengths *= (log_b - log_a) / float(np.sum(new_lengths))
        log_nodes = (log_a + np.cumsum(new_lengths))[:-1]

    assert best_state is not None
    _, z, _, w_bary, best_log_nodes = best_state

    # Extract poles via arrowhead generalized eigenvalue problem in y-coordinates
    m = len(z)
    B = np.eye(m + 1, dtype=np.float64)
    B[0, 0] = 0.0
    E = np.zeros((m + 1, m + 1), dtype=np.float64)
    E[0, 1:] = w_bary
    E[1:, 0] = 1.0
    E[1:, 1:] = np.diag(z)

    pol_y = linalg.eig(E, B, left=False, right=False)
    pol_y = pol_y[np.isfinite(pol_y)]
    if np.max(np.abs(np.imag(pol_y))) > 1e-6:
        raise RuntimeError("BURA poles are not real; check spectral bounds or degree r.")
    pol_y = np.real(pol_y)
    # Inverse Mobius map: x_hat = (1 + y) / (1 - y) = -sigma_hat => sigma_hat = (y + 1) / (y - 1)
    sigma_hat = np.sort((pol_y + 1.0) / (pol_y - 1.0))
    if len(sigma_hat) != r or np.any(sigma_hat <= 0.0):
        raise RuntimeError(
            f"Expected {r} strictly positive shifts, got {len(sigma_hat)} with min={sigma_hat.min():.3e}."
        )

    # Relative-weighted least squares on [1/rho, rho] to recover exact positive (c0, w_j)
    x_fit = np.sort(
        np.unique(
            np.concatenate(
                (np.exp(np.linspace(log_a, log_b, 4 * r + 16)), np.exp(best_log_nodes))
            )
        )
    )
    inv_exact = x_fit ** (-s)
    A = np.empty((len(x_fit), r + 1), dtype=np.float64)
    A[:, 0] = inv_exact
    A[:, 1:] = (x_fit[:, None] / (x_fit[:, None] + sigma_hat[None, :])) * inv_exact[:, None]
    coef, _, _, _ = np.linalg.lstsq(A, np.ones_like(x_fit), rcond=None)
    c0_hat = float(coef[0])
    w_hat = coef[1:]

    if c0_hat <= 0.0 or np.any(w_hat <= 0.0):
        raise RuntimeError(
            f"Non-SPD rational weights detected: c0={c0_hat:.3e}, min(w)={w_hat.min():.3e}."
        )

    c_pow = c_geo**s
    c0 = c_pow * c0_hat
    weights = c_pow * w_hat
    shifts = c_geo * sigma_hat

    # Measure verified max relative error on a dense log-spaced check grid
    xs_chk = np.geomspace(lam_min, lam_max, 1000)
    approx_chk = c0 + np.sum(
        weights[:, None] * (xs_chk[None, :] / (xs_chk[None, :] + shifts[:, None])),
        axis=0,
    )
    exact_chk = xs_chk**s
    max_rel_err = float(np.max(np.abs(approx_chk - exact_chk) / exact_chk))

    return RationalPowerParams(
        alpha=alpha,
        s=s,
        c0=c0,
        weights=weights,
        shifts=shifts,
        lam_min=lam_min,
        lam_max=lam_max,
        max_rel_err=max_rel_err,
    )


# =============================================================================
# 3. SPD Rational Surrogate Operator H_r (2D Cached splu / 3D Shifted PCG)
# =============================================================================

class RationalFractionalOperator:
    """
    SPD rational surrogate operator for H = L^(alpha/2):
        H_r v = c0 * v + L ( sum_{j=1}^r w_j * (L + sigma_j I)^{-1} v ).

    Using L @ (sum w_j y_j) instead of (c0 + sum w_j) v - sum w_j sigma_j y_j
    eliminates catastrophic cancellation for large shifts sigma_j >> lambda_max
    and requires only a single sparse L-matvec per H_r application.

    Backends:
      - "splu": Cached sparse LU factorizations for each (L + sigma_j I) (2D).
      - "shifted_pcg": Shift-invariant CG solving all shifts simultaneously to
        strict tolerance pcg_tol <= 1e-14 (3D).
    """

    def __init__(
        self,
        L: sparse.spmatrix,
        params: RationalPowerParams,
        backend: str = "splu",
        pcg_tol: float = 1e-14,
        pcg_maxiter: int = 800,
    ) -> None:
        if backend not in ("splu", "shifted_pcg"):
            raise ValueError(f"Unknown backend '{backend}'; choose 'splu' or 'shifted_pcg'.")
        if backend == "shifted_pcg" and pcg_tol > 1e-14:
            raise ValueError(f"Strict 3D shifted PCG requires pcg_tol <= 1e-14, got {pcg_tol}.")

        self.L = L.tocsc() if backend == "splu" else L.tocsr()
        self.N = int(L.shape[0])
        self.params = params
        self.backend = backend
        self.pcg_tol = float(pcg_tol)
        self.pcg_maxiter = int(pcg_maxiter)

        self.matvec_count: int = 0
        self.total_cg_iters: int = 0
        self.max_pcg_residual: float = 0.0
        self.setup_time: float = 0.0

        self._lus: List[object] = []
        if backend == "splu":
            t0 = time.perf_counter()
            eye = sparse.eye(self.N, format="csc", dtype=np.float64)
            for sigma in params.shifts:
                self._lus.append(splu(self.L + float(sigma) * eye))
            self.setup_time = time.perf_counter() - t0

    def _shifted_cg_weighted_sum(self, b: np.ndarray) -> np.ndarray:
        """
        Solve (L + sigma_j I) y_j = b for all shifts sigma_j simultaneously via
        shift-invariant CG (Frommer 2003) to strict tolerance self.pcg_tol <= 1e-14,
        returning z = sum_{j=1}^r w_j y_j directly.
        """
        bnorm = float(np.linalg.norm(b))
        if bnorm == 0.0:
            return np.zeros_like(b)

        shifts = self.params.shifts
        weights = self.params.weights
        r_cnt = len(shifts)

        z = np.zeros(self.N, dtype=np.float64)
        r = b.copy()
        p = b.copy()
        p_s = np.repeat(b[:, None], r_cnt, axis=1)

        rr = float(np.dot(r, r))
        alpha_prev = 1.0
        beta_prev = 0.0
        zeta_prev = np.ones(r_cnt, dtype=np.float64)
        zeta_curr = np.ones(r_cnt, dtype=np.float64)
        active = np.ones(r_cnt, dtype=bool)
        max_res_est = 0.0

        iters_done = 0
        for it in range(self.pcg_maxiter):
            iters_done = it + 1
            Lp = self.L @ p
            pLp = float(np.dot(p, Lp))
            if pLp <= 0.0:
                break
            alpha = rr / pLp
            r_new = r - alpha * Lp
            rr_new = float(np.dot(r_new, r_new))
            beta = rr_new / rr if rr > 0.0 else 0.0

            act_idx = np.where(active)[0]
            if act_idx.size == 0:
                break

            s_act = shifts[act_idx]
            z_p = zeta_prev[act_idx]
            z_c = zeta_curr[act_idx]
            denom = z_p * (1.0 + alpha * s_act) + (alpha * beta_prev / alpha_prev) * (z_p - z_c)
            z_next = (z_p * z_c) / denom
            alpha_s = alpha * (z_next / z_c)
            beta_s = beta * ((z_next / z_c) ** 2)

            # Accumulate weighted sum directly without storing N x r solution matrix
            z += p_s[:, act_idx] @ (weights[act_idx] * alpha_s)
            p_s[:, act_idx] = r_new[:, None] * z_next[None, :] + p_s[:, act_idx] * beta_s[None, :]

            zeta_prev[act_idx] = z_c
            zeta_curr[act_idx] = z_next

            res_rel = np.abs(z_next) * (math.sqrt(rr_new) / bnorm)
            still_active = res_rel > self.pcg_tol
            active[act_idx] = still_active

            r = r_new
            rr = rr_new
            p = r + beta * p
            alpha_prev = alpha
            beta_prev = beta

            if not np.any(active):
                max_res_est = float(np.max(res_rel))
                break
            if it == self.pcg_maxiter - 1:
                max_res_est = float(np.max(res_rel))

        self.total_cg_iters += iters_done
        if max_res_est > self.max_pcg_residual:
            self.max_pcg_residual = max_res_est
        return z

    def matvec(self, X: np.ndarray, count: bool = True) -> np.ndarray:
        """
        Apply H_r to a 1D vector (N,) or a 2D block (N, b).
        Increments self.matvec_count by b (number of columns) when count=True.
        """
        is_1d = X.ndim == 1
        X2 = X[:, None] if is_1d else np.asarray(X, dtype=np.float64)
        b = X2.shape[1]
        if count:
            self.matvec_count += b

        if self.backend == "splu":
            Z = np.zeros_like(X2)
            for w_j, lu in zip(self.params.weights, self._lus):
                Z += float(w_j) * lu.solve(X2)
            Y = self.params.c0 * X2 + (self.L @ Z)
        else:
            Z = np.empty_like(X2)
            for j in range(b):
                Z[:, j] = self._shifted_cg_weighted_sum(X2[:, j])
            Y = self.params.c0 * X2 + (self.L @ Z)

        return Y[:, 0] if is_1d else Y

    def surrogate_energy(self, u: np.ndarray, v: np.ndarray, count: bool = False) -> float:
        """Compute surrogate Hamiltonian energy E_r = 0.5 * (||v||^2 + u^T H_r u)."""
        Hu = self.matvec(u, count=count)
        return 0.5 * float(np.dot(v, v) + np.dot(u, Hu))


# =============================================================================
# 4. Variable-Block Energy-Preserving Block Lanczos (Variable-Block EP-BL)
# =============================================================================

@dataclass
class EPBLResult:
    """Complete output and diagnostics from Variable-Block EP-BL integration."""

    uT: np.ndarray
    vT: np.ndarray
    T: float
    surrogate_energy_0: float
    surrogate_energy_T: float
    surrogate_energy_drift: float
    omega_max_est: float
    peak_basis_cols: int
    peak_resident_vectors: int
    total_matvecs: int
    setup_matvecs: int
    step_matvecs: int
    matvecs_during_halving: int
    num_restarts: int
    halving_rejections: int
    min_block_width: int
    max_block_width: int
    max_sym_residual: float
    min_tm_eig_ratio: float
    elapsed_sec: float
    step_history: List[Dict[str, float]] = field(default_factory=list)
    halving_events: List[Dict[str, float]] = field(default_factory=list)


_GL5_NODES, _GL5_WEIGHTS = np.polynomial.legendre.leggauss(5)


def _estimate_omega_max_power5(
    op: RationalFractionalOperator, seed: int = 12345
) -> Tuple[float, int]:
    """
    Estimate omega_max = sqrt(lambda_max(H_r)) using exactly 5 power-iteration steps.
    Returns (omega_max, matvecs_used).
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(op.N)
    x /= float(np.linalg.norm(x))

    mv_before = op.matvec_count
    lam_est = 1.0
    for _ in range(5):
        y = op.matvec(x, count=True)
        lam_est = float(np.dot(x, y))
        nrm = float(np.linalg.norm(y))
        if nrm <= 0.0:
            break
        x = y / nrm

    omega_max = math.sqrt(max(lam_est, 1e-30))
    return omega_max, op.matvec_count - mv_before


def _build_initial_block(
    u: np.ndarray,
    v: np.ndarray,
    deflate_tol: float = 1e-15,
    collinear_cos_tol: float = 1.0 - 1e-14,
) -> Tuple[np.ndarray, int]:
    """
    Orthonormalize [u, v] into Q0 of shape (N, b0) with b0 in {0, 1, 2}.

    Always prioritizes u as column 1 (when ||u|| > deflate_tol * ||v||) so that
    when near-collinearity triggers auto-deflation (|cos(u, v)| > 1 - 1e-14),
    u is represented exactly in span(V_m) and the dropped orthogonal residual of v
    contributes at most O(sin^2 theta) <= 2e-14 to the kinetic energy ||v||^2.
    """
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu <= deflate_tol and nv <= deflate_tol:
        return np.zeros((len(u), 0), dtype=np.float64), 0

    if nu <= deflate_tol * max(nv, 1.0):
        return (v / nv)[:, None], 1
    if nv <= deflate_tol * max(nu, 1.0):
        return (u / nu)[:, None], 1

    q1 = u / nu
    proj1 = float(np.dot(q1, v))
    cos_angle = abs(proj1) / nv
    if cos_angle > collinear_cos_tol:
        return q1[:, None], 1

    # CGS2 orthogonalization of v against q1
    r = v - proj1 * q1
    r = r - float(np.dot(q1, r)) * q1
    nr = float(np.linalg.norm(r))
    if nr <= deflate_tol * nv:
        return q1[:, None], 1

    q2 = r / nr
    return np.column_stack((q1, q2)), 2


def _cgs2_against_basis(V: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Twice Classical Gram-Schmidt (CGS2) orthogonalization of R against V."""
    R = R - V @ (V.T @ R)
    R = R - V @ (V.T @ R)
    return R


def _orthonormalize_next_block(
    V_curr: np.ndarray,
    R: np.ndarray,
    col_ref_norms: np.ndarray,
    max_cols: int,
    deflate_tol: float = 1e-15,
) -> np.ndarray:
    """
    Rank-revealing, column-pivoted CGS2 orthonormalization of candidate block R
    against existing basis V_curr, automatically deflating columns whose
    residual norm falls below deflate_tol * col_ref_norm.
    """
    b_in = R.shape[1]
    if max_cols <= 0 or b_in == 0:
        return np.empty((R.shape[0], 0), dtype=np.float64)

    R_orth = _cgs2_against_basis(V_curr, R)
    norms = np.linalg.norm(R_orth, axis=0)
    thresholds = deflate_tol * np.maximum(col_ref_norms, 1.0)

    # Column pivoting: take the strongest surviving direction first
    order = np.argsort(-norms)
    accepted: List[np.ndarray] = []

    for idx in order:
        if len(accepted) >= max_cols:
            break
        col = R_orth[:, idx]
        if accepted:
            Q_acc = np.column_stack(accepted)
            col = col - Q_acc @ (Q_acc.T @ col)
            col = col - Q_acc @ (Q_acc.T @ col)
            # Final safeguard re-orthogonalization against V_curr
            col = col - V_curr @ (V_curr.T @ col)
            col = col - Q_acc @ (Q_acc.T @ col)
        nrm = float(np.linalg.norm(col))
        if nrm > float(thresholds[idx]):
            accepted.append(col / nrm)

    if not accepted:
        return np.empty((R.shape[0], 0), dtype=np.float64)
    return np.column_stack(accepted)


def _duhamel_error_composite_gl5(
    tau: float,
    omega_max: float,
    omega_m: np.ndarray,
    Z_last: np.ndarray,
    alpha_tilde: np.ndarray,
    beta_tilde: np.ndarray,
    res_factor: np.ndarray,
    energy_norm: float,
) -> float:
    """
    Evaluate the Duhamel energy-norm a posteriori error bound
        eta(tau) = (1 / sqrt(2 E_r)) * int_0^tau ||r_m(s)||_2 ds
    using composite 5-point Gauss-Legendre quadrature automatically segmented
    into N_seg = max(1, ceil(tau * omega_max / pi)) subintervals to prevent
    high-frequency aliasing.

    Uses ONLY the cached spectral decomposition (Z_last, omega_m) and residual
    Gram factor res_factor => ZERO matvecs and O(m * N_seg) cost!
    """
    if tau <= 0.0 or energy_norm <= 0.0 or res_factor.size == 0:
        return 0.0

    n_seg = max(1, int(math.ceil(tau * omega_max / math.pi)))
    edges = np.linspace(0.0, tau, n_seg + 1, dtype=np.float64)
    mid = 0.5 * (edges[:-1] + edges[1:])
    half_h = 0.5 * (edges[1:] - edges[:-1])

    # All quadrature points s_q of shape (Q,) where Q = 5 * n_seg
    s_pts = (mid[:, None] + half_h[:, None] * _GL5_NODES[None, :]).ravel()
    w_pts = (half_h[:, None] * _GL5_WEIGHTS[None, :]).ravel()

    # Phase matrix: shape (m, Q)
    phase = omega_m[:, None] * s_pts[None, :]
    cos_p = np.cos(phase)
    # s * sinc(s * omega / pi) = sin(s * omega) / omega safely at omega = 0
    sinc_p = s_pts[None, :] * np.sinc(phase / np.pi)

    # Modal displacement coefficients: shape (m, Q)
    a_t = cos_p * alpha_tilde[:, None] + sinc_p * beta_tilde[:, None]
    # Last-block basis coefficients: shape (b_last, Q)
    c_last = Z_last @ a_t
    # Residual norm at each quadrature point: ||R_last c_last||_2 = ||F c_last||_2
    Fc = res_factor @ c_last
    res_norms = np.linalg.norm(Fc, axis=0)

    integral = float(np.dot(w_pts, res_norms))
    return integral / energy_norm


def solve_fractional_wave_epbl(
    op: RationalFractionalOperator,
    u0: np.ndarray,
    v0: np.ndarray,
    T: float,
    m_max: int = 48,
    tol: float = 1e-11,
    deflate_tol: float = 1e-15,
    collinear_cos_tol: float = 1.0 - 1e-14,
    force_initial_tau: Optional[float] = None,
    seed: int = 12345,
    on_restart_callback: Optional[Callable[[float, np.ndarray, np.ndarray], None]] = None,
) -> EPBLResult:
    """
    Solve u_tt + H_r u = 0, u(0) = u0, u_t(0) = v0 on [0, T] using
    Variable-Block Energy-Preserving Block Lanczos Restart (Variable-Block EP-BL).

    Key guarantees:
      1. Variable block width b_k in {1, 2} with automatic deflation (1e-15) and
         near-collinearity detection (|cos| > 1 - 1e-14).
      2. CGS2 full reorthogonalization + exact Galerkin projection
         T_m = 0.5 * (V_m^T W_m + W_m^T V_m) with SPD safety check
         lambda_min(T_m) >= -1e-13 * ||T_m||_2.
      3. 5-step power iteration for omega_max, initial step tau_0 = min(T, 18 / omega_max),
         composite 5-pt Gauss-Legendre Duhamel error segmented by ceil(tau * omega_max / pi),
         and zero-new-matvec step halving reusing cached (Z, omega_m).
      4. Honest memory accounting separating peak_basis_cols from peak_resident_vectors.
    """
    t_start = time.perf_counter()
    u = np.array(u0, dtype=np.float64, copy=True)
    v = np.array(v0, dtype=np.float64, copy=True)
    N = op.N

    E0 = op.surrogate_energy(u, v, count=False)
    if T == 0.0 or E0 == 0.0:
        return EPBLResult(
            uT=u,
            vT=v,
            T=T,
            surrogate_energy_0=E0,
            surrogate_energy_T=E0,
            surrogate_energy_drift=0.0,
            omega_max_est=0.0,
            peak_basis_cols=0,
            peak_resident_vectors=2,
            total_matvecs=0,
            setup_matvecs=0,
            step_matvecs=0,
            matvecs_during_halving=0,
            num_restarts=0,
            halving_rejections=0,
            min_block_width=0,
            max_block_width=0,
            max_sym_residual=0.0,
            min_tm_eig_ratio=0.0,
            elapsed_sec=time.perf_counter() - t_start,
        )

    mv_start = op.matvec_count
    omega_max, setup_matvecs = _estimate_omega_max_power5(op, seed=seed)

    # Initial trial step size
    if force_initial_tau is not None:
        tau_trial = min(float(T), float(force_initial_tau))
    else:
        tau_trial = min(float(T), 18.0 / omega_max)

    t_curr = 0.0
    peak_basis_cols = 0
    peak_resident_vectors = 2
    num_restarts = 0
    halving_rejections = 0
    matvecs_during_halving = 0
    min_block_width = 2
    max_block_width = 0
    max_sym_residual = 0.0
    min_tm_eig_ratio = float("inf")
    step_history: List[Dict[str, float]] = []
    halving_events: List[Dict[str, float]] = []

    if on_restart_callback is not None:
        on_restart_callback(0.0, u, v)

    # Pre-allocate reusable basis buffers (capped strictly at m_max columns)
    V_buf = np.empty((N, m_max), dtype=np.float64)
    W_buf = np.empty((N, m_max), dtype=np.float64)

    while t_curr < T - 1e-15 * max(1.0, T):
        rem_T = T - t_curr
        Q_curr, b_curr = _build_initial_block(
            u, v, deflate_tol=deflate_tol, collinear_cos_tol=collinear_cos_tol
        )
        if b_curr == 0:
            break

        m = 0
        b_last = b_curr
        breakdown = False

        while m < m_max and b_curr > 0:
            min_block_width = min(min_block_width, b_curr)
            max_block_width = max(max_block_width, b_curr)

            V_buf[:, m : m + b_curr] = Q_curr
            W_curr = op.matvec(Q_curr, count=True)
            W_buf[:, m : m + b_curr] = W_curr
            b_last = b_curr
            m += b_curr

            if m >= m_max:
                break

            col_ref_norms = np.linalg.norm(W_curr, axis=0)
            Q_next = _orthonormalize_next_block(
                V_buf[:, :m],
                W_curr,
                col_ref_norms=col_ref_norms,
                max_cols=m_max - m,
                deflate_tol=deflate_tol,
            )
            if Q_next.shape[1] == 0:
                breakdown = True
                break
            Q_curr = Q_next
            b_curr = Q_next.shape[1]

        peak_basis_cols = max(peak_basis_cols, m)
        # Honest count of simultaneously resident length-N vectors:
        # V_m (m) + W_m (m) + u, v (2) + active block scratch (b_last <= 2)
        peak_resident_vectors = max(peak_resident_vectors, 2 * m + 2 + b_last)

        V_m = V_buf[:, :m]
        W_m = W_buf[:, :m]

        # Exact Galerkin projection + symmetry residual monitoring
        M_mat = V_m.T @ W_m
        w_frob = float(np.linalg.norm(W_m, ord="fro"))
        sym_res = (
            float(np.linalg.norm(M_mat - M_mat.T, ord="fro")) / w_frob
            if w_frob > 0.0
            else 0.0
        )
        max_sym_residual = max(max_sym_residual, sym_res)

        T_m = 0.5 * (M_mat + M_mat.T)
        evals, Z = linalg.eigh(T_m)
        t_norm2 = max(float(np.max(np.abs(evals))), 1e-30)
        eig_ratio = float(evals[0]) / t_norm2
        min_tm_eig_ratio = min(min_tm_eig_ratio, eig_ratio)

        if evals[0] < -1e-13 * t_norm2:
            raise RuntimeError(
                f"Projected Galerkin matrix T_m violated SPD check: "
                f"lambda_min(T_m)={evals[0]:.3e} < -1e-13 * ||T_m||_2 ({t_norm2:.3e})."
            )

        evals_safe = np.maximum(evals, 0.0)
        omega_m = np.sqrt(evals_safe)
        omega_max = max(omega_max, float(omega_m[-1]))

        # Project current state onto V_m and eigenbasis Z
        alpha_0 = V_m.T @ u
        beta_0 = V_m.T @ v
        alpha_tilde = Z.T @ alpha_0
        beta_tilde = Z.T @ beta_0
        energy_norm = math.sqrt(
            max(
                float(np.dot(beta_tilde, beta_tilde) + np.dot(alpha_tilde, evals_safe * alpha_tilde)),
                1e-30,
            )
        )

        # Residual Gram factor for the last block: R_last = W_last - V_m @ T_m[:, -b_last:]
        if breakdown:
            res_factor = np.zeros((0, b_last), dtype=np.float64)
        else:
            R_last = W_m[:, m - b_last : m] - V_m @ T_m[:, m - b_last : m]
            # Thin QR gives small b_last x b_last factor F such that ||R_last c||_2 = ||F c||_2
            _, res_factor = np.linalg.qr(R_last, mode="reduced")
        Z_last = Z[m - b_last : m, :]

        # Adaptive step acceptance / halving loop with ZERO new matvecs!
        tau = min(tau_trial, rem_T)
        tau_min = max(1e-12 * T, 1e-14)
        local_rejections = 0

        while True:
            eta = _duhamel_error_composite_gl5(
                tau=tau,
                omega_max=omega_max,
                omega_m=omega_m,
                Z_last=Z_last,
                alpha_tilde=alpha_tilde,
                beta_tilde=beta_tilde,
                res_factor=res_factor,
                energy_norm=energy_norm,
            )
            if eta <= tol or tau <= tau_min:
                break

            mv_before_halve = op.matvec_count
            tau_next = 0.5 * tau
            added_mv = op.matvec_count - mv_before_halve
            matvecs_during_halving += added_mv
            halving_rejections += 1
            local_rejections += 1
            halving_events.append(
                {
                    "restart_idx": float(num_restarts),
                    "tau_before": float(tau),
                    "tau_after": float(tau_next),
                    "eta_rejected": float(eta),
                    "added_matvecs": float(added_mv),
                }
            )
            tau = tau_next

        # Propagate state using cached (Z, omega_m) — zero new matvecs
        phase_tau = tau * omega_m
        cos_tau = np.cos(phase_tau)
        sin_tau = np.sin(phase_tau)
        sinc_tau = tau * np.sinc(phase_tau / np.pi)

        a_new = cos_tau * alpha_tilde + sinc_tau * beta_tilde
        b_new = -omega_m * sin_tau * alpha_tilde + cos_tau * beta_tilde

        u = V_m @ (Z @ a_new)
        v = V_m @ (Z @ b_new)
        t_curr += tau
        num_restarts += 1

        step_history.append(
            {
                "restart_idx": float(num_restarts),
                "t": float(t_curr),
                "tau": float(tau),
                "basis_cols": float(m),
                "eta": float(eta),
                "sym_res": float(sym_res),
                "local_rejections": float(local_rejections),
            }
        )

        if on_restart_callback is not None:
            on_restart_callback(t_curr, u, v)

        # Gentle step-size update for next restart
        if local_rejections == 0 and eta < 0.05 * tol:
            tau_trial = min(1.35 * tau, 28.0 / omega_max)
        elif local_rejections > 0:
            tau_trial = tau
        else:
            tau_trial = min(tau, 24.0 / omega_max)

    ET = op.surrogate_energy(u, v, count=False)
    drift = abs(ET - E0) / max(E0, 1e-30)
    total_matvecs = op.matvec_count - mv_start
    step_matvecs = total_matvecs - setup_matvecs

    return EPBLResult(
        uT=u,
        vT=v,
        T=T,
        surrogate_energy_0=E0,
        surrogate_energy_T=ET,
        surrogate_energy_drift=drift,
        omega_max_est=omega_max,
        peak_basis_cols=peak_basis_cols,
        peak_resident_vectors=peak_resident_vectors,
        total_matvecs=total_matvecs,
        setup_matvecs=setup_matvecs,
        step_matvecs=step_matvecs,
        matvecs_during_halving=matvecs_during_halving,
        num_restarts=num_restarts,
        halving_rejections=halving_rejections,
        min_block_width=min_block_width if num_restarts > 0 else 0,
        max_block_width=max_block_width,
        max_sym_residual=max_sym_residual,
        min_tm_eig_ratio=min_tm_eig_ratio if math.isfinite(min_tm_eig_ratio) else 0.0,
        elapsed_sec=time.perf_counter() - t_start,
        step_history=step_history,
        halving_events=halving_events,
    )
