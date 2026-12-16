"""v4.1 Adaptive Rational-Polynomial Krylov Solver for 2D Fractional Wave Equations.

Implements all peer-review Must-Fix items:
1. Rational Arnoldi projection residual estimator + periodic polynomial probe
   (replaces deadlock-prone Delta-E_m checkpoint difference).
2. Branch-cut-aware (-inf, 0] pole placement: 2-3 negative real SPD poles
   factored via splu(..., permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
   for wide-spectrum regimes (including T=0.50); complex pole restricted strictly
   to single mid-frequency narrowband; explicit 2-cluster spectral detection.
3. Offline memory-bandwidth-calibrated orthogonalization cost model (out-of-cache
   m=128, 256 calibration vs m<=16 cache-resident), pure marginal remaining-cost
   switching (replaces sunk-cost R_rat < 0.8 R_poly), and adaptive dense H_m
   eigendecomposition stride.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class CostModel:
    """Offline memory-bandwidth-calibrated cost model for block Krylov steps."""

    n: int
    b: int
    t_matvec: float
    t_lu_real: float
    t_solve_real: float
    c0: float
    c_ortho: float
    c_ortho_m16_cache: float
    oob_to_cache_ratio: float

    def ortho_step_cost(self, m: int) -> float:
        return self.c0 + self.c_ortho * float(m)

    def marginal_remaining_cost(
        self,
        m_curr: int,
        k_steps: float,
        is_rational: bool,
        new_lus: int = 0,
    ) -> float:
        """Pure marginal wall-clock cost from current basis size m_curr."""
        k = max(float(k_steps), 1.0)
        m_avg = float(m_curr) + 0.5 * max(k - 1.0, 0.0) * float(self.b)
        ortho_total = k * (self.c0 + self.c_ortho * m_avg)
        if is_rational:
            op_total = float(new_lus) * self.t_lu_real + k * (self.t_solve_real + self.t_matvec)
        else:
            op_total = k * self.t_matvec
        return op_total + ortho_total


_COST_MODEL_CACHE: Dict[Tuple[int, int], CostModel] = {}


def calibrate_cost_model(
    A: sp.csc_matrix,
    b: int = 2,
    lmin: float = 20.0,
    lmax: float = 20000.0,
    force: bool = False,
) -> CostModel:
    """Calibrate out-of-cache CGS2 orthogonalization and sparse linear algebra costs.

    Uses m=128 and m=256 (exceeding L1/L2 cache for n>=2304) so orthogonalization
    slope reflects true memory-bandwidth cost rather than cache-resident m<=16 speed.
    """
    n = A.shape[0]
    key = (n, b)
    if not force and key in _COST_MODEL_CACHE:
        return _COST_MODEL_CACHE[key]

    rng = np.random.default_rng(2026)
    V = rng.standard_normal((n, b))

    # 1. Matvec timing
    _ = A @ V
    n_mv = 25
    t0 = time.perf_counter()
    for _ in range(n_mv):
        _ = A @ V
    t_matvec = (time.perf_counter() - t0) / n_mv

    # 2. Out-of-cache CGS2 orthogonalization at m=128 and m=256 (+ m=16 diagnostic)
    m_hi = 256
    m_lo = 128
    Q_T = rng.standard_normal((m_hi, n))
    Zt = np.ascontiguousarray(V.T)

    def _bench_cgs2(m_val: int, reps: int) -> float:
        Qm = Q_T[:m_val, :]
        w = Zt.copy()
        w -= (w @ Qm.T) @ Qm
        t_s = time.perf_counter()
        for _ in range(reps):
            w = Zt.copy()
            w -= (w @ Qm.T) @ Qm
            w -= (w @ Qm.T) @ Qm
        return (time.perf_counter() - t_s) / reps

    t_m16 = _bench_cgs2(16, 30)
    t_m128 = _bench_cgs2(m_lo, 12)
    t_m256 = _bench_cgs2(m_hi, 8)

    c_ortho = max((t_m256 - t_m128) / float(m_hi - m_lo), 1e-9)
    c0 = max(t_m128 - c_ortho * float(m_lo), 0.0)
    c_ortho_m16 = t_m16 / 16.0
    ratio = (t_m256 / float(m_hi)) / max(c_ortho_m16, 1e-12)

    # 3. Real SPD splu and block triangular solve timing
    sigma = math.sqrt(max(lmin * lmax, 1.0))
    M = (A + sigma * sp.eye(n, format="csc")).tocsc()
    t0 = time.perf_counter()
    lu = spla.splu(M, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
    t_lu_real = time.perf_counter() - t0

    _ = lu.solve(V)
    n_sv = 8
    t0 = time.perf_counter()
    for _ in range(n_sv):
        _ = lu.solve(V)
    t_solve_real = (time.perf_counter() - t0) / n_sv

    model = CostModel(
        n=n,
        b=b,
        t_matvec=t_matvec,
        t_lu_real=t_lu_real,
        t_solve_real=t_solve_real,
        c0=c0,
        c_ortho=c_ortho,
        c_ortho_m16_cache=c_ortho_m16,
        oob_to_cache_ratio=ratio,
    )
    _COST_MODEL_CACHE[key] = model
    return model


@dataclass
class SpectralProfile:
    regime: str  # "wide_spectrum", "two_cluster", "mid_narrowband"
    lmin: float
    lmax: float
    a_eff: float
    b_eff: float
    clusters: List[Tuple[float, float]]
    poles_real: List[float] = field(default_factory=list)
    pole_complex: Optional[complex] = None


def analyze_spectrum_and_select_poles(
    evals: np.ndarray,
    uh0: np.ndarray,
    vh0: np.ndarray,
    alpha: float,
    T: float,
    lmin_bound: Optional[float] = None,
    lmax_bound: Optional[float] = None,
) -> SpectralProfile:
    """Detect spectral regime (wide_spectrum / two_cluster / mid_narrowband) and select poles.

    Rules (Must-Fix 2):
    - Wide-spectrum (including T=0.50): 2-3 negative real SPD poles along (-inf, 0]
      using geometric midpoint (Zolotarev-like) spacing on [a_eff, b_eff].
    - Two disconnected spectral clusters: detect largest spectral gap with >=1% energy
      on both sides; place 2 real SPD poles targeting the two cluster centers.
    - Single mid-frequency narrowband: ONLY regime permitted to enable a complex pole.
    """
    evals = np.maximum(np.asarray(evals, dtype=np.float64), 1e-12)
    lmin = float(min(evals[0], lmin_bound)) if lmin_bound is not None else float(evals[0])
    lmax = float(max(evals[-1], lmax_bound)) if lmax_bound is not None else float(evals[-1])

    weights = (evals ** alpha) * (uh0 ** 2) + (vh0 ** 2)
    total_w = float(np.sum(weights)) + 1e-30
    probs = weights / total_w

    active_mask = probs >= 1e-4
    if not np.any(active_mask):
        active_mask = np.ones_like(evals, dtype=bool)
    act_ev = evals[active_mask]
    act_p = probs[active_mask]

    cum = np.cumsum(probs)
    i_lo = int(np.searchsorted(cum, 5e-4))
    i_hi = int(min(np.searchsorted(cum, 1.0 - 5e-4), len(evals) - 1))
    a_eff = float(evals[i_lo])
    b_eff = float(max(evals[i_hi], a_eff * 1.05))

    # 1. Check for 2 disconnected spectral clusters
    if len(act_ev) >= 2:
        gaps_lin = np.diff(act_ev) / max(lmax, 1e-12)
        gaps_log = np.diff(np.log(act_ev))
        best_idx = int(np.argmax(gaps_lin))
        max_gap_lin = float(gaps_lin[best_idx])
        max_gap_log = float(gaps_log[best_idx])
        left_mass = float(np.sum(act_p[: best_idx + 1]))
        right_mass = float(np.sum(act_p[best_idx + 1 :]))
        if (
            (max_gap_lin >= 0.18 or (max_gap_log >= 0.95 and max_gap_lin >= 0.12))
            and left_mass >= 0.01
            and right_mass >= 0.01
        ):
            c1 = (float(act_ev[0]), float(act_ev[best_idx]))
            c2 = (float(act_ev[best_idx + 1]), float(act_ev[-1]))
            p1 = math.sqrt(c1[0] * c1[1])
            p2 = math.sqrt(c2[0] * c2[1])
            return SpectralProfile(
                regime="two_cluster",
                lmin=lmin,
                lmax=lmax,
                a_eff=a_eff,
                b_eff=b_eff,
                clusters=[c1, c2],
                poles_real=[p1, p2],
                pole_complex=None,
            )

    # 2. Check for single mid-frequency narrowband (strictly gated)
    rel_bw = (b_eff - a_eff) / max(lmax, 1e-12)
    if (
        a_eff > 0.05 * lmax
        and b_eff < 0.85 * lmax
        and rel_bw < 0.25
        and (b_eff / max(a_eff, 1e-12)) < 2.5
    ):
        mu = 0.5 * (a_eff + b_eff)
        gamma = max(0.5 * (b_eff - a_eff), 0.05 * mu)
        return SpectralProfile(
            regime="mid_narrowband",
            lmin=lmin,
            lmax=lmax,
            a_eff=a_eff,
            b_eff=b_eff,
            clusters=[(a_eff, b_eff)],
            poles_real=[],
            pole_complex=complex(mu, gamma),
        )

    # 3. Wide-spectrum regime (including T=0.50): 2-3 negative real SPD poles on (-inf, 0]
    osc = T * (b_eff ** (alpha / 2.0))
    kappa_eff = b_eff / max(a_eff, 1e-12)
    n_poles = 3 if (osc > 40.0 or kappa_eff > 35.0) else 2
    lo = max(a_eff, lmin)
    hi = min(max(b_eff * 5.0, lo * 12.0), 0.55 * lmax)
    if hi <= lo * 1.1:
        hi = min(lo * 8.0, lmax)
    exps = (np.arange(n_poles) + 0.5) / float(n_poles)
    poles_real = [float(lo * ((hi / lo) ** e)) for e in exps]

    return SpectralProfile(
        regime="wide_spectrum",
        lmin=lmin,
        lmax=lmax,
        a_eff=a_eff,
        b_eff=b_eff,
        clusters=[(a_eff, b_eff)],
        poles_real=poles_real,
        pole_complex=None,
    )


@dataclass
class SolveResult:
    u: np.ndarray
    v: np.ndarray
    cols: int
    n_lu: int
    n_eigh: int
    n_poly_steps: int
    n_rat_steps: int
    res_est: float
    ortho_err: float
    time_ms: float
    regime: str
    clusters: List[Tuple[float, float]]
    poles_used: List[str]
    strategy_trace: List[str]
    converged: bool


def _compute_projection_residual(
    Q_T: np.ndarray,
    W_T: np.ndarray,
    Hm: np.ndarray,
    evals: np.ndarray,
    evecs: np.ndarray,
    uh0: np.ndarray,
    vh0: np.ndarray,
    alpha: float,
    t_chk: np.ndarray,
    lmax_cur: float,
) -> Tuple[float, float, float, np.ndarray]:
    """Rational Arnoldi projection residual estimator (Must-Fix 1).

    Computes exact operator residual R_A c = (A Q_m - Q_m H_m) c without
    relying on Delta-E_m checkpoint differences. Returns:
      (est_total, est_hf, est_phase, top_residual_vec)
    """
    m = Hm.shape[0]
    omega = evals ** (alpha / 2.0)
    e0_m = math.sqrt(float(np.sum((omega * uh0) ** 2 + vh0 ** 2))) + 1e-30

    cos_t = np.cos(np.outer(omega, t_chk))
    sin_t = np.sin(np.outer(omega, t_chk))
    uh = cos_t * uh0[:, None] + (sin_t / omega[:, None]) * vh0[:, None]
    vh = -omega[:, None] * sin_t * uh0[:, None] + cos_t * vh0[:, None]

    Qm = Q_T[:m, :]
    Wm = W_T[:m, :]

    # 1. High-frequency tail energy residual: ||R_A c_u|| / lmax^{1 - alpha/2}
    cu = evecs @ uh
    cv = evecs @ vh
    ru_raw = (cu.T @ Wm - (Hm @ cu).T @ Qm).T
    rv_raw = (cv.T @ Wm - (Hm @ cv).T @ Qm).T
    hf_u = np.sum(ru_raw ** 2, axis=0) / (lmax_cur ** (2.0 - alpha))
    hf_v = np.sum(rv_raw ** 2, axis=0) / (lmax_cur ** 2.0)
    est_hf = float(np.max(np.sqrt(hf_u + hf_v)) / e0_m)

    # 2. Oscillatory-adjusted Duhamel operator residual
    wu = evecs @ ((evals ** (alpha - 1.0))[:, None] * uh)
    wv = evecs @ ((evals ** (alpha / 2.0 - 1.0))[:, None] * vh)
    ru_s = (wu.T @ Wm - (Hm @ wu).T @ Qm).T
    rv_s = (wv.T @ Wm - (Hm @ wv).T @ Qm).T
    phase_scale = (0.5 * alpha * t_chk) / (2.0 * math.pi)
    est_phase = float(
        np.max(phase_scale * np.sqrt(np.sum(ru_s ** 2, axis=0) + np.sum(rv_s ** 2, axis=0)))
        / e0_m
    )

    est_total = max(est_hf, est_phase)
    top_dir = ru_raw[:, -1]
    return est_total, est_hf, est_phase, top_dir


def _cgs2_append(
    Z: np.ndarray,
    A: sp.csc_matrix,
    Q_T: np.ndarray,
    W_T: np.ndarray,
    H: np.ndarray,
    m: int,
) -> Tuple[int, np.ndarray]:
    """Double Classical Gram-Schmidt (CGS2) + economic QR with incremental H update."""
    Qm = Q_T[:m, :]
    Zt = np.ascontiguousarray(Z.T, dtype=np.float64)
    Zt -= (Zt @ Qm.T) @ Qm
    Zt -= (Zt @ Qm.T) @ Qm
    V, R = la.qr(Zt.T, mode="economic")
    diag_r = np.abs(np.diag(R))
    r_max = float(np.max(diag_r)) if len(diag_r) > 0 else 0.0
    if r_max <= 1e-14:
        return m, np.zeros((Z.shape[0], 0), dtype=np.float64)
    keep = diag_r > 1e-12 * r_max
    V = V[:, keep]
    if V.shape[1] == 0:
        return m, V

    Vt = np.ascontiguousarray(V.T)
    Vt -= (Vt @ Qm.T) @ Qm
    V, _ = la.qr(Vt.T, mode="economic")

    b_new = V.shape[1]
    AV = A @ V
    Q_T[m : m + b_new, :] = V.T
    W_T[m : m + b_new, :] = AV.T
    H_12 = Qm @ AV
    H[:m, m : m + b_new] = H_12
    H[m : m + b_new, :m] = H_12.T
    H[m : m + b_new, m : m + b_new] = V.T @ AV
    return m + b_new, V


def solve_fractional_wave_v41(
    A: sp.csc_matrix,
    u0: np.ndarray,
    v0: np.ndarray,
    alpha: float,
    times: np.ndarray,
    tol: float = 1e-6,
    max_cols: int = 440,
    lmin_bound: Optional[float] = None,
    lmax_bound: Optional[float] = None,
    cost_model: Optional[CostModel] = None,
) -> SolveResult:
    """Solve u_tt + A^alpha u = 0 using v4.1 adaptive rational-polynomial Krylov."""
    n = A.shape[0]
    b = 2
    T = float(times[-1])
    t_chk = np.array([0.5 * T, T], dtype=np.float64)

    if cost_model is None:
        cost_model = calibrate_cost_model(
            A,
            b=b,
            lmin=lmin_bound if lmin_bound is not None else 20.0,
            lmax=lmax_bound if lmax_bound is not None else 20000.0,
        )

    t_start = time.perf_counter()

    Q_T = np.zeros((max_cols, n), dtype=np.float64)
    W_T = np.zeros((max_cols, n), dtype=np.float64)
    H = np.zeros((max_cols, max_cols), dtype=np.float64)

    B = np.column_stack([u0, v0])
    V0, R0 = la.qr(B, mode="economic")
    diag0 = np.abs(np.diag(R0))
    keep0 = diag0 > 1e-13 * max(float(np.max(diag0)), 1e-30)
    V0 = V0[:, keep0]
    m = V0.shape[1]
    Q_T[:m, :] = V0.T
    AV0 = A @ V0
    W_T[:m, :] = AV0.T
    H[:m, :m] = V0.T @ AV0

    n_lu = 0
    n_eigh = 0
    n_poly = 0
    n_rat = 0
    strategy_trace: List[str] = []

    # Phase 1: Short polynomial spectral probe (m0 = 18 cols = 8 block steps)
    m_probe = min(18, max_cols)
    last_poly = V0
    while m + b <= m_probe:
        Z = A @ last_poly
        m_new, V_new = _cgs2_append(Z, A, Q_T, W_T, H, m)
        n_poly += 1
        if V_new.shape[1] == 0:
            break
        m = m_new
        last_poly = V_new

    n_eigh += 1
    Hm = 0.5 * (H[:m, :m] + H[:m, :m].T)
    evals, evecs = la.eigh(Hm)
    evals = np.maximum(evals, 1e-12)
    cu0 = Q_T[:m, :] @ u0
    cv0 = Q_T[:m, :] @ v0
    uh0 = evecs.T @ cu0
    vh0 = evecs.T @ cv0
    lmax_cur = float(lmax_bound) if lmax_bound is not None else float(evals[-1])

    est, est_hf, est_phase, top_res_dir = _compute_projection_residual(
        Q_T, W_T, Hm, evals, evecs, uh0, vh0, alpha, t_chk, lmax_cur
    )

    profile = analyze_spectrum_and_select_poles(
        evals, uh0, vh0, alpha, T, lmin_bound=lmin_bound, lmax_bound=lmax_bound
    )
    strategy_trace.append(f"probe(m={m},regime={profile.regime},est={est:.2e})")

    converged = est < tol
    lus_real: List[spla.SuperLU] = []
    lu_cplx: Optional[spla.SuperLU] = None
    poles_used: List[str] = []

    # Pure marginal remaining-cost decision (no sunk-cost ratio)
    use_rational = False
    if not converged:
        osc_full = T * (profile.lmax ** (alpha / 2.0))
        osc_act = T * (profile.b_eff ** (alpha / 2.0))
        k_poly_est = max(
            0.55 * osc_full,
            0.35 * math.sqrt(profile.lmax / max(profile.lmin, 1.0)) * math.log10(max(est / tol, 10.0)),
        )
        if profile.regime == "two_cluster":
            c1, c2 = profile.clusters[0], profile.clusters[1]
            kappa_span = c2[1] / max(c1[0], 1e-12)
            k_poly_est = min(k_poly_est, 0.45 * T * (c2[1] ** (alpha / 2.0)) * (1.0 - c1[0] / c2[1]))
            if kappa_span < 15.0:
                k_rat_est = k_poly_est * 1.15
            else:
                k_rat_est = max(25.0, 0.55 * T * (c1[1] ** (alpha / 2.0)) + 30.0)
            n_new_lu = len(profile.poles_real)
        elif profile.regime == "mid_narrowband":
            k_rat_est = max(18.0, 0.30 * osc_act)
            n_new_lu = 1
        else:
            bw_ratio = profile.b_eff / max(profile.lmax, 1e-12)
            if bw_ratio > 0.72:
                k_rat_est = k_poly_est * 1.05
            else:
                k_rat_est = max(22.0, 0.65 * osc_act + 16.0 * math.log10(max(est / tol, 10.0)))
            n_new_lu = len(profile.poles_real)

        c_poly_rem = cost_model.marginal_remaining_cost(m, k_poly_est, is_rational=False, new_lus=0)
        c_rat_rem = cost_model.marginal_remaining_cost(m, k_rat_est, is_rational=True, new_lus=n_new_lu)
        use_rational = c_rat_rem < c_poly_rem
        strategy_trace.append(
            f"init_marginal(C_rat={c_rat_rem*1e3:.1f}ms,C_poly={c_poly_rem*1e3:.1f}ms->{'rat' if use_rational else 'poly'})"
        )

    if not converged and use_rational:
        I_n = sp.eye(n, format="csc")
        if profile.regime == "mid_narrowband" and profile.pole_complex is not None:
            p = profile.pole_complex
            M_c = (A.astype(np.complex128) - p * I_n.astype(np.complex128)).tocsc()
            lu_cplx = spla.splu(M_c)
            n_lu += 1
            poles_used.append(f"cplx({p.real:.1f}+{p.imag:.1f}j)")
        else:
            for s in profile.poles_real:
                M_r = (A + s * I_n).tocsc()
                lus_real.append(
                    spla.splu(M_r, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
                )
                n_lu += 1
                poles_used.append(f"-{s:.1f}")

    # Phase 2: Main adaptive expansion loop
    last_rat = V0
    rat_step_idx = 0
    rat_since_probe = 0
    prev_est = est
    prev_m = m
    measured_rat_rate: Optional[float] = None
    measured_poly_rate: Optional[float] = None
    probe_every = 10
    polish_mode = False

    def _next_stride(curr_est: float) -> int:
        if curr_est > 1e-2:
            return 32
        if curr_est > 1e-4:
            return 20
        return 10

    next_chk_m = m + _next_stride(est)
    hf_boost_pending = False

    while not converged and m + b <= max_cols:
        do_poly_step = False
        if not use_rational:
            do_poly_step = True
        elif hf_boost_pending or (rat_since_probe >= probe_every):
            do_poly_step = True

        if do_poly_step:
            if use_rational and hf_boost_pending:
                d1 = top_res_dir
                nrm = la.norm(d1)
                if nrm > 1e-30:
                    d1 = d1 / nrm
                    Z = np.column_stack([d1, A @ d1])
                else:
                    Z = A @ last_poly
                hf_boost_pending = False
            else:
                Z = A @ last_poly
            m_new, V_new = _cgs2_append(Z, A, Q_T, W_T, H, m)
            n_poly += 1
            rat_since_probe = 0
            if V_new.shape[1] == 0:
                break
            m = m_new
            last_poly = V_new
        else:
            if lu_cplx is not None:
                z_c = lu_cplx.solve(last_rat[:, 0].astype(np.complex128))
                Z = np.column_stack([z_c.real, z_c.imag])
            else:
                lu = lus_real[rat_step_idx % len(lus_real)]
                Z = lu.solve(last_rat)
            rat_step_idx += 1
            rat_since_probe += 1
            m_new, V_new = _cgs2_append(Z, A, Q_T, W_T, H, m)
            n_rat += 1
            if V_new.shape[1] == 0:
                use_rational = False
                strategy_trace.append(f"sat_switch_poly(m={m})")
                continue
            m = m_new
            last_rat = V_new

        if m >= next_chk_m or m + b > max_cols:
            n_eigh += 1
            Hm = 0.5 * (H[:m, :m] + H[:m, :m].T)
            evals, evecs = la.eigh(Hm)
            evals = np.maximum(evals, 1e-12)
            cu0 = Q_T[:m, :] @ u0
            cv0 = Q_T[:m, :] @ v0
            uh0 = evecs.T @ cu0
            vh0 = evecs.T @ cv0
            lmax_cur = max(lmax_cur, float(evals[-1]))

            est, est_hf, est_phase, top_res_dir = _compute_projection_residual(
                Q_T, W_T, Hm, evals, evecs, uh0, vh0, alpha, t_chk, lmax_cur
            )

            dm_steps = max((m - prev_m) / float(b), 1.0)
            inst_rate = math.log(prev_est / max(est, 1e-30)) / dm_steps if prev_est > 0 else 0.0
            if inst_rate > 0:
                if use_rational:
                    measured_rat_rate = inst_rate if measured_rat_rate is None else 0.5 * (measured_rat_rate + inst_rate)
                else:
                    measured_poly_rate = inst_rate if measured_poly_rate is None else 0.5 * (measured_poly_rate + inst_rate)

            if use_rational and tol < est < 1e-3 and inst_rate < 0.06:
                r_rat_now = max(inst_rate, 1e-4)
                r_poly_est = measured_poly_rate if measured_poly_rate is not None else 0.12
                k_rat_rem = math.log(max(est / tol, 1.1)) / r_rat_now
                k_poly_rem = math.log(max(est / tol, 1.1)) / max(r_poly_est, 1e-4)
                c_rat = cost_model.marginal_remaining_cost(m, k_rat_rem, is_rational=True, new_lus=0)
                c_poly = cost_model.marginal_remaining_cost(m, k_poly_rem, is_rational=False, new_lus=0)
                if c_poly < c_rat:
                    d1 = top_res_dir
                    nrm = la.norm(d1)
                    if nrm > 1e-30 and m + b <= max_cols:
                        d1 = d1 / nrm
                        m_hf, V_hf = _cgs2_append(np.column_stack([d1, A @ d1]), A, Q_T, W_T, H, m)
                        if V_hf.shape[1] > 0:
                            m = m_hf
                            last_poly = V_hf
                            n_poly += 1
                    if est_phase < 2.0 * tol:
                        use_rational = False
                        strategy_trace.append(
                            f"marginal_switch_poly(m={m},est={est:.2e},C_poly={c_poly*1e3:.1f}ms<C_rat={c_rat*1e3:.1f}ms)"
                        )
                    elif not polish_mode:
                        polish_mode = True
                        probe_every = 2
                        strategy_trace.append(
                            f"marginal_polish_2to1(m={m},est={est:.2e},C_poly={c_poly*1e3:.1f}ms<C_rat={c_rat*1e3:.1f}ms)"
                        )
            elif use_rational and est_hf > 0.35 * max(est, tol):
                hf_boost_pending = True

            prev_est = est
            prev_m = m
            if est < tol:
                converged = True
                break
            next_chk_m = m + _next_stride(est)

    # Final reconstruction at all M time points
    Hm = 0.5 * (H[:m, :m] + H[:m, :m].T)
    evals, evecs = la.eigh(Hm)
    evals = np.maximum(evals, 1e-12)
    omega = evals ** (alpha / 2.0)
    cu0 = Q_T[:m, :] @ u0
    cv0 = Q_T[:m, :] @ v0
    uh0 = evecs.T @ cu0
    vh0 = evecs.T @ cv0

    cos_all = np.cos(np.outer(omega, times))
    sin_all = np.sin(np.outer(omega, times))
    uh_all = cos_all * uh0[:, None] + (sin_all / omega[:, None]) * vh0[:, None]
    vh_all = -omega[:, None] * sin_all * uh0[:, None] + cos_all * vh0[:, None]

    u_app = (evecs @ uh_all).T @ Q_T[:m, :]
    v_app = (evecs @ vh_all).T @ Q_T[:m, :]

    time_ms = (time.perf_counter() - t_start) * 1000.0
    ortho_err = float(la.norm(Q_T[:m, :] @ Q_T[:m, :].T - np.eye(m), "fro"))

    return SolveResult(
        u=u_app,
        v=v_app,
        cols=m,
        n_lu=n_lu,
        n_eigh=n_eigh,
        n_poly_steps=n_poly,
        n_rat_steps=n_rat,
        res_est=est,
        ortho_err=ortho_err,
        time_ms=time_ms,
        regime=profile.regime,
        clusters=profile.clusters,
        poles_used=poles_used,
        strategy_trace=strategy_trace,
        converged=converged,
    )
