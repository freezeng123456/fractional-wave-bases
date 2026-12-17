import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la

from grids_v7 import build_benchmark_grids
from fixc_v2_benchmark import (
    N_STEPS, H_HALF, DT, T_END, ALPHAS, TOL,
    make_sources_and_forcings,
    solve_diagonal_midpoint,
    eval_true_error_from_eigs,
    align16,
    cho_s1_check,
    R6ReuseGate,
    build_fatblock4_step,
    run_fixc as run_fixc_v2,
    find_oracle_rstar_and_time,
    time_subspace_query,
    time_no_reuse_query,
    time_direct_sparse_mid,
    compute_breakeven,
)


def extract_collinear_basis(V_cur, AV_cur, H_cur, tail_cols=16, sv_tol=1e-10, leak_tol=1e-4):
    """
    Extract adaptive-rank orthonormal basis U_perp (n x k_perp) of W_perp = AV - V H
    from the last `tail_cols` columns (exact for FatBlock4 s-step rational Arnoldi),
    with a 2-column random sketch guard against float64 roundoff leakage.
    Returns (U_perp, G, ok_collinear, k_perp, leak_sketch) where W_perp approx U_perp @ G.T.
    """
    r = V_cur.shape[1]
    tc = min(tail_cols, r)
    R_tail = AV_cur[:, r - tc:r] - V_cur @ H_cur[:, r - tc:r]
    # Reorthogonalize against V_cur (CGS1 is sufficient since R_tail already orthogonalized once)
    R_tail = R_tail - V_cur @ (V_cur.T @ R_tail)
    U_t, s_t, _ = la.svd(R_tail, full_matrices=False, check_finite=False)
    if s_t.size == 0 or s_t[0] <= 1e-30:
        return None, None, False, 0, 1.0

    k_perp = int(np.sum(s_t > sv_tol * s_t[0]))
    k_perp = max(1, min(k_perp, tc))
    U_perp = np.asfortranarray(U_t[:, :k_perp])

    # 2-column deterministic random sketch guard (O(2 n r), zero W_perp allocation)
    rng = np.random.default_rng(20261216 + r)
    omega = rng.standard_normal((r, 2))
    S = AV_cur @ omega - V_cur @ (H_cur @ omega)
    norm_S = float(np.linalg.norm(S, 'fro'))
    if norm_S <= 1e-30:
        return None, None, False, k_perp, 1.0
    proj_S = U_perp @ (U_perp.T @ S)
    leak_sketch = float(np.linalg.norm(S - proj_S, 'fro') / norm_S)

    if leak_sketch > leak_tol:
        return None, None, False, k_perp, leak_sketch

    # G = (AV - VH)^T U_perp = AV^T U_perp (since U_perp perp V)
    G = np.ascontiguousarray(AV_cur.T @ U_perp)  # (r, k_perp)
    return U_perp, G, True, k_perp, leak_sketch


def cho_s1_check_v3(V_cur, AV_cur, H_cur, B_V, forcings):
    """
    Stage-1 ChoS1_ZeroLag with exact O(k_perp * r * N) collinear residual.
    Automatically falls back to dense residual if sketch guard detects leakage.
    """
    t0 = time.perf_counter()
    r = H_cur.shape[0]
    h = H_HALF
    h2 = h * h
    inv_h = 1.0 / h

    M = H_cur * h2
    M[np.diag_indices(r)] += 1.0
    c_fac = la.cho_factor(M, lower=True, check_finite=False)
    t_cho = time.perf_counter() - t0

    t1 = time.perf_counter()
    U_perp, G, ok_col, k_perp, _ = extract_collinear_basis(V_cur, AV_cur, H_cur)

    nf = len(forcings)
    G_stack = np.empty((r, nf, N_STEPS), order='F')
    for fi, c in enumerate(forcings):
        G_stack[:, fi, :] = (2.0 * h2) * (B_V @ c)

    U_all = np.empty((r, nf * N_STEPS), order='F')
    Y_mids = np.empty((r, nf * N_STEPS), order='F')
    V_sq = np.empty((nf, N_STEPS))
    u = np.zeros((r, nf), order='F')
    v = np.zeros((r, nf), order='F')

    for k in range(N_STEPS):
        rhs = 2.0 * u + (2.0 * h) * v + G_stack[:, :, k]
        u_next = la.cho_solve(c_fac, rhs, check_finite=False) - u
        v_next = (u_next - u) * inv_h - v
        ymid = 0.5 * (u_next + u)
        for fi in range(nf):
            idx = fi * N_STEPS + k
            U_all[:, idx] = u_next[:, fi]
            Y_mids[:, idx] = ymid[:, fi]
        V_sq[:, k] = np.sum(v_next * v_next, axis=0)
        u = u_next
        v = v_next

    HU = H_cur @ U_all
    uHu = np.sum(U_all * HU, axis=0)

    if ok_col:
        # Exact O(k_perp * r * nf * N) residual norm!
        R_small = G.T @ Y_mids  # (k_perp, nf * N_STEPS)
        r_norms = np.linalg.norm(R_small, axis=0)
    else:
        HY = np.empty_like(HU)
        for fi in range(nf):
            s0 = fi * N_STEPS
            s1 = s0 + N_STEPS
            HY[:, s0] = 0.5 * HU[:, s0]
            HY[:, s0 + 1:s1] = 0.5 * (HU[:, s0 + 1:s1] + HU[:, s0:s1 - 1])
        R = AV_cur @ Y_mids - V_cur @ HY
        r_norms = np.linalg.norm(R, axis=0)

    eta_s1 = 0.0
    for fi in range(nf):
        sl = slice(fi * N_STEPS, (fi + 1) * N_STEPS)
        cum_E = np.cumsum(uHu[sl] + V_sq[fi])
        err_amp = np.cumsum(DT * r_norms[sl])
        rel = float(np.max(np.sqrt(np.cumsum(err_amp * err_amp) / np.maximum(cum_E, 1e-30))))
        if rel > eta_s1:
            eta_s1 = rel

    t_res = time.perf_counter() - t1
    return eta_s1, t_cho, t_res, ok_col, k_perp


class R6ReuseGateV3(R6ReuseGate):
    """
    Stage-2 R6_FracQuad_Collinear:
    Exploits W_perp = U_perp G^T (rank k_perp <= 16, typically 4-6) so each Balakrishnan
    quadrature node solves (t_m I + A) Z_m = U_perp for ONLY k_perp RHSs (no q=12 SVD truncation!),
    uses QR of Z_all = [Z_1,...,Z_M, U_perp] for exact numerical stability, and falls back
    to R6ReuseGate (v2) if the 2-column sketch guard detects float64 leakage.
    """
    def evaluate(self, V_cur, AV_cur, H_cur, B_V, forcings):
        t0 = time.perf_counter()
        U_perp, G, ok_col, k_perp, leak_sk = extract_collinear_basis(V_cur, AV_cur, H_cur)
        if not ok_col:
            worst_eta, eta_by_a, theta, Z, _ = super().evaluate(V_cur, AV_cur, H_cur, B_V, forcings)
            return worst_eta, eta_by_a, theta, Z, time.perf_counter() - t0, False, k_perp

        theta, Z = la.eigh(H_cur)
        theta = np.maximum(theta, 1e-15)
        if not self.initialized:
            self._init_quad(float(theta[-1]))

        B_Z = Z.T @ B_V
        GZ = np.ascontiguousarray(G.T @ Z)  # (k_perp, r)
        nf = len(forcings)
        r = theta.shape[0]
        m_quad = len(self.ts)

        eta_by_alpha = {}
        worst_eta = 0.0

        # 1. Exact alpha=1.0 residual check: ||W_perp Z Y1||_2 = ||G^T Z Y1||_2
        Y_mids_1, cum_Es_1 = [], []
        for fi, c_hist in enumerate(forcings):
            Yh, Wh = solve_diagonal_midpoint(theta, B_Z, c_hist, 1.0)
            Y_prev = np.zeros_like(Yh)
            Y_prev[:, 1:] = Yh[:, :-1]
            Y_mids_1.append(0.5 * (Yh + Y_prev))
            cum_Es_1.append(np.cumsum(np.sum(theta[:, None] * (Yh * Yh) + Wh * Wh, axis=0)))
        Y1_all = np.hstack(Y_mids_1)
        R1_small = GZ @ Y1_all  # (k_perp, nf * N_STEPS)
        r1_norms = np.linalg.norm(R1_small, axis=0)
        eta_1 = 0.0
        for fi in range(nf):
            rn = r1_norms[fi * N_STEPS:(fi + 1) * N_STEPS]
            err_amp = np.cumsum(DT * rn)
            rel = float(np.max(np.sqrt(np.cumsum(err_amp * err_amp) / np.maximum(cum_Es_1[fi], 1e-30))))
            eta_1 = max(eta_1, rel)
        eta_by_alpha[1.0] = eta_1
        worst_eta = max(worst_eta, eta_1)

        # 2. Solve (t_m I + A) Z_m = U_perp for ONLY k_perp RHSs!
        total_cols = k_perp * (m_quad + 1)
        Z_all = np.empty((self.n, total_cols), order='F')
        for mi, lu_t in enumerate(self.lus):
            Z_all[:, mi * k_perp:(mi + 1) * k_perp] = lu_t.solve(U_perp)
        Z_all[:, m_quad * k_perp:] = U_perp

        # Thin QR of Z_all (n x total_cols) -> R_Z (total_cols x total_cols)
        # Avoids squaring cond(Z_all) unlike Z_all^T Z_all!
        _, R_Z = la.qr(Z_all, mode='economic', check_finite=False)

        # Precompute GZ / (t_m + theta) for all m (shared across all fractional alphas!)
        # Wait: even cleaner, store GZ_inv[m] = GZ / (t_m + theta)[None, :]
        GZ_inv = [GZ / (t_val + theta)[None, :] for t_val in self.ts]

        # 3. Exact untruncated Balakrishnan fractional residual for ALL alphas in {0.25, 0.5, 0.75}
        frac_alphas = [a for a in ALPHAS if a < 1.0]
        GZ_stack = np.empty((total_cols, r))
        for alpha in frac_alphas:
            sin_pref = np.sin(np.pi * alpha) / np.pi
            th_a = np.power(theta, alpha)
            Y_list, cum_E_list = [], []
            for fi, c_hist in enumerate(forcings):
                Yh, Wh = solve_diagonal_midpoint(theta, B_Z, c_hist, alpha)
                Y_prev = np.zeros_like(Yh)
                Y_prev[:, 1:] = Yh[:, :-1]
                Y_list.append(0.5 * (Yh + Y_prev))
                cum_E_list.append(np.cumsum(np.sum(th_a[:, None] * (Yh * Yh) + Wh * Wh, axis=0)))
            Y_cat = np.hstack(Y_list)  # (r, nf * N_STEPS)

            for mi, (t_val, w_xi) in enumerate(zip(self.ts, self.w_xis)):
                w_m = sin_pref * w_xi * (t_val ** (alpha + 1.0))
                GZ_stack[mi * k_perp:(mi + 1) * k_perp, :] = w_m * GZ_inv[mi]
            w_tail = sin_pref * (self.t_hi ** (alpha - 1.0)) / (1.0 - alpha)
            GZ_stack[m_quad * k_perp:, :] = w_tail * GZ

            # Multiply R_Z (total_cols x total_cols) @ GZ_stack (total_cols x r) first!
            RG = R_Z @ GZ_stack            # (total_cols, r)
            RC = RG @ Y_cat                # (total_cols, nf * N_STEPS)
            rn_all = np.linalg.norm(RC, axis=0)

            a_eta = 0.0
            for fi in range(nf):
                rn = rn_all[fi * N_STEPS:(fi + 1) * N_STEPS]
                err_amp = np.cumsum(DT * rn)
                rel = float(np.max(np.sqrt(np.cumsum(err_amp * err_amp) / np.maximum(cum_E_list[fi], 1e-30))))
                a_eta = max(a_eta, rel)
            eta_by_alpha[alpha] = a_eta
            worst_eta = max(worst_eta, a_eta)

        t_eval = time.perf_counter() - t0
        return worst_eta, eta_by_alpha, theta, Z, t_eval, True, k_perp


def _s2_fallback_jump(r, eta_r6):
    if eta_r6 > 100.0 * TOL:
        return align16(max(96, int(0.15 * r)), r0=0)
    elif eta_r6 > 10.0 * TOL:
        return 64
    elif eta_r6 > 3.0 * TOL:
        return 32
    else:
        return 16


def run_fixc_v3(A, B, forcings, max_r=None):
    n = A.shape[0]
    p = B.shape[1]
    if max_r is None:
        max_r = min(n, 2200)

    t_start = time.perf_counter()
    M_mat = (sp.eye(n, format='csc') + (H_HALF**2) * A).tocsc()
    lu_shift = spla.splu(M_mat)

    V = np.zeros((n, max_r + 32), order='F')
    AV = np.zeros((n, max_r + 32), order='F')
    H = np.zeros((max_r + 32, max_r + 32), order='F')

    V[:, :p] = B
    AV[:, :p] = A @ B
    H[:p, :p] = V[:, :p].T @ AV[:, :p]
    H[:p, :p] = 0.5 * (H[:p, :p] + H[:p, :p].T)

    r = p
    W = B.copy()
    mode_b = 4
    fb_count = 0

    r6_gate = R6ReuseGateV3(A, q_svd=12)

    s1_calls = 0
    s2_calls = 0
    t_s1_total = 0.0
    t_s2_total = 0.0
    in_s2 = False
    prev_s2 = None  # (r_prev, eta_prev) for log-rate/secant predictor
    collinear_fallbacks = 0
    k_perp_max = 0

    next_check_r = align16(164, r0=p)

    theta_final, Z_final = None, None
    eta_final = np.inf

    while r < max_r:
        r, W, mode_b, fb_trig, ok = build_fatblock4_step(
            A, lu_shift, V, AV, H, r, W, p, mode_b, max_r
        )
        fb_count += fb_trig
        if not ok:
            break
        if r < next_check_r and r < max_r:
            continue

        V_cur = np.asfortranarray(V[:, :r])
        AV_cur = np.asfortranarray(AV[:, :r])
        H_cur = np.ascontiguousarray(H[:r, :r])
        B_V = V_cur.T @ B

        if not in_s2:
            s1_calls += 1
            eta_s1, t_cho, t_res, ok_c, kp = cho_s1_check_v3(V_cur, AV_cur, H_cur, B_V, forcings)
            t_s1_total += (t_cho + t_res)
            if not ok_c:
                collinear_fallbacks += 1
            k_perp_max = max(k_perp_max, kp)
            if eta_s1 <= TOL:
                in_s2 = True
            else:
                next_check_r = align16(max(r + 64, int(round(r * 1.25))), r0=p)
                continue

        s2_calls += 1
        eta_r6, _, theta, Z, t_eval, ok_c, kp = r6_gate.evaluate(V_cur, AV_cur, H_cur, B_V, forcings)
        t_s2_total += t_eval
        if not ok_c:
            collinear_fallbacks += 1
        k_perp_max = max(k_perp_max, kp)
        eta_final = eta_r6
        theta_final = theta
        Z_final = Z

        if eta_r6 <= TOL:
            break
        else:
            # Log-rate / secant S2 step predictor after 2 consecutive rejections with eta_2 < eta_1
            if prev_s2 is not None and eta_r6 < prev_s2[1]:
                r1, eta1 = prev_s2
                r2, eta2 = r, eta_r6
                denom = np.log(eta1 / eta2)
                if denom > 1e-12:
                    raw_dr = (r2 - r1) * np.log(eta2 / (0.8 * TOL)) / denom
                    dr_clamped = max(16, min(128, int(np.ceil(raw_dr))))
                    jump = align16(dr_clamped, r0=0)
                else:
                    jump = _s2_fallback_jump(r, eta_r6)
            else:
                jump = _s2_fallback_jump(r, eta_r6)
            prev_s2 = (r, eta_r6)
            next_check_r = r + jump

    V_cur = np.asfortranarray(V[:, :r])
    H_cur = np.ascontiguousarray(H[:r, :r])
    if theta_final is None:
        theta_final, Z_final = la.eigh(H_cur)
        theta_final = np.maximum(theta_final, 1e-15)
    V_Z = np.asfortranarray(V_cur @ Z_final)
    B_Z = Z_final.T @ (V_cur.T @ B)
    t_pre = time.perf_counter() - t_start

    return {
        "r_stop": r,
        "fb": fb_count,
        "s1_calls": s1_calls,
        "s2_calls": s2_calls,
        "t_pre": t_pre,
        "t_s1": t_s1_total,
        "t_s2": t_s2_total,
        "t_cert": t_s1_total + t_s2_total,
        "eta_r6": eta_final,
        "collinear_fallbacks": collinear_fallbacks,
        "k_perp_max": k_perp_max,
        "V": V_cur,
        "theta": theta_final,
        "Z": Z_final,
        "V_Z": V_Z,
        "B_Z": B_Z,
    }


def main():
    grids = build_benchmark_grids()
    all_results = {}

    print("=" * 100)
    print("AUDIT #25: FixC_v3 (Collinear S1/S2 + Secant S2) vs FixC_v2 vs Oracle vs External Baselines")
    print("=" * 100, flush=True)

    for gname, (A, coords) in grids.items():
        n = A.shape[0]
        is_weak = gname.startswith("Weak")
        print(f"\n{'='*86}\nGRID: {gname} (n={n}, nnz={A.nnz})\n{'='*86}", flush=True)
        B, forcings = make_sources_and_forcings(coords, p=4)

        # 1. Exact full eigendecomposition (reference + exact_eigh_reuse baseline)
        t0 = time.perf_counter()
        lam_full, Q_full = la.eigh(A.toarray())
        B_full = Q_full.T @ B
        t_pre_eigh = time.perf_counter() - t0
        kappa = float(lam_full[-1] / lam_full[0])

        ref_sols = {}
        for alpha in ALPHAS:
            lam_a = np.power(lam_full, alpha)
            for fi, c_hist in enumerate(forcings):
                U_ref, V_ref = solve_diagonal_midpoint(lam_full, B_full, c_hist, alpha)
                E_ref = np.sum(lam_a[:, None] * (U_ref * U_ref) + V_ref * V_ref, axis=0)
                ref_sols[(alpha, fi)] = (U_ref, V_ref, np.cumsum(E_ref))

        t_q_eigh = time_subspace_query(Q_full, lam_full, B_full, forcings)
        print(f"exact_eigh: T_pre={t_pre_eigh:.3f}s, t_q={t_q_eigh*1e3:.2f}ms, C(64)={t_pre_eigh+64*t_q_eigh:.2f}s, C(256)={t_pre_eigh+256*t_q_eigh:.2f}s, kappa={kappa:.2e}", flush=True)

        max_r = min(n, 2200)

        # 2. FixC_v3
        res_v3 = run_fixc_v3(A, B, forcings, max_r=max_r)
        err_v3, _ = eval_true_error_from_eigs(
            Q_full, lam_full, ref_sols, res_v3["V"], res_v3["theta"], res_v3["Z"], B, forcings
        )
        t_q_v3 = time_subspace_query(res_v3["V_Z"], res_v3["theta"], res_v3["B_Z"], forcings)
        print(f"FixC_v3:    r={res_v3['r_stop']:4d}, fb={res_v3['fb']}, S1#={res_v3['s1_calls']:2d}, S2#={res_v3['s2_calls']:2d}, "
              f"T_pre={res_v3['t_pre']:.3f}s (S1={res_v3['t_s1']:.2f}s, S2={res_v3['t_s2']:.2f}s, cert={100*res_v3['t_cert']/res_v3['t_pre']:.1f}%), "
              f"t_q={t_q_v3*1e3:.2f}ms, eta={res_v3['eta_r6']:.2e}, err={err_v3:.2e}, kp_max={res_v3['k_perp_max']}, col_fb={res_v3['collinear_fallbacks']}", flush=True)

        # 3. FixC_v2 (same process back-to-back)
        res_v2 = run_fixc_v2(A, B, forcings, variant="v2", max_r=max_r)
        err_v2, _ = eval_true_error_from_eigs(
            Q_full, lam_full, ref_sols, res_v2["V"], res_v2["theta"], res_v2["Z"], B, forcings
        )
        t_q_v2 = time_subspace_query(res_v2["V_Z"], res_v2["theta"], res_v2["B_Z"], forcings)
        print(f"FixC_v2:    r={res_v2['r_stop']:4d}, fb={res_v2['fb']}, S1#={res_v2['s1_calls']:2d}, S2#={res_v2['s2_calls']:2d}, "
              f"T_pre={res_v2['t_pre']:.3f}s (S1={res_v2['t_s1']:.2f}s, S2={res_v2['t_s2']:.2f}s, cert={100*res_v2['t_cert']/res_v2['t_pre']:.1f}%), "
              f"t_q={t_q_v2*1e3:.2f}ms, eta={res_v2['eta_r6']:.2e}, err={err_v2:.2e}", flush=True)

        # Exactness spot-check at v3's r_stop: compare v3 gate vs v2 gate
        V_c = res_v3["V"]
        AV_c = A @ V_c
        H_c = 0.5 * (V_c.T @ AV_c + (V_c.T @ AV_c).T)
        B_Vc = V_c.T @ B
        g_v2_chk = R6ReuseGate(A, q_svd=12)
        eta_v2_at_v3, by_a_v2, _, _, t_v2_chk = g_v2_chk.evaluate(V_c, AV_c, H_c, B_Vc, forcings)
        g_v3_chk = R6ReuseGateV3(A, q_svd=12)
        eta_v3_at_v3, by_a_v3, _, _, t_v3_chk, ok_chk, kp_chk = g_v3_chk.evaluate(V_c, AV_c, H_c, B_Vc, forcings)
        print(f"GateCheck @ r={res_v3['r_stop']}: v3_eta={eta_v3_at_v3:.4e} vs v2_eta={eta_v2_at_v3:.4e} "
              f"(ratio={eta_v3_at_v3/max(eta_v2_at_v3,1e-30):.4f}, ok_col={ok_chk}, kp={kp_chk})", flush=True)

        grid_rec = {
            "n": n, "nnz": A.nnz, "kappa": kappa, "is_weak": is_weak,
            "FixC_v3": {
                "r_stop": res_v3["r_stop"], "fb": res_v3["fb"],
                "s1": res_v3["s1_calls"], "s2": res_v3["s2_calls"],
                "t_pre": res_v3["t_pre"], "t_s1": res_v3["t_s1"], "t_s2": res_v3["t_s2"],
                "t_cert": res_v3["t_cert"], "cert_pct": 100.0 * res_v3["t_cert"] / res_v3["t_pre"],
                "t_q": t_q_v3, "eta_r6": res_v3["eta_r6"], "true_err": err_v3,
                "false_stop": bool(res_v3["eta_r6"] <= TOL and err_v3 > TOL),
                "k_perp_max": res_v3["k_perp_max"],
                "collinear_fallbacks": res_v3["collinear_fallbacks"],
            },
            "FixC_v2": {
                "r_stop": res_v2["r_stop"], "fb": res_v2["fb"],
                "s1": res_v2["s1_calls"], "s2": res_v2["s2_calls"],
                "t_pre": res_v2["t_pre"], "t_s1": res_v2["t_s1"], "t_s2": res_v2["t_s2"],
                "t_cert": res_v2["t_cert"], "cert_pct": 100.0 * res_v2["t_cert"] / res_v2["t_pre"],
                "t_q": t_q_v2, "eta_r6": res_v2["eta_r6"], "true_err": err_v2,
                "false_stop": bool(res_v2["eta_r6"] <= TOL and err_v2 > TOL),
            },
            "gate_crosscheck": {
                "r": res_v3["r_stop"],
                "v3_eta": eta_v3_at_v3,
                "v2_eta": eta_v2_at_v3,
                "v3_by_a": {str(k): v for k, v in by_a_v3.items()},
                "v2_by_a": {str(k): v for k, v in by_a_v2.items()},
                "ok_col": ok_chk,
                "kp": kp_chk,
            },
            "exact_eigh_reuse": {"t_pre": t_pre_eigh, "t_q": t_q_eigh},
        }

        if not is_weak:
            r_upper = max(res_v3["r_stop"], res_v2["r_stop"])
            r_star, t_pre_ora, t_be_ora, Vo, th_o, Z_o, VZ_o, BZ_o = find_oracle_rstar_and_time(
                A, B, forcings, Q_full, lam_full, ref_sols, r_upper
            )
            t_q_ora = time_subspace_query(VZ_o, th_o, BZ_o, forcings)
            t_q_noreuse = time_no_reuse_query(Vo, th_o, Z_o, B, forcings, t_be_ora)
            t_pre_dsm, t_q_dsm = time_direct_sparse_mid(A, B, forcings)

            print(f"Oracle:     r*={r_star:4d}, T_pre={t_pre_ora:.3f}s, t_q={t_q_ora*1e3:.2f}ms | no_reuse t_q={t_q_noreuse:.3f}s", flush=True)
            print(f"DSM(a1):    T_pre={t_pre_dsm:.3f}s, t_q={t_q_dsm*1e3:.2f}ms, C(64)={t_pre_dsm+64*t_q_dsm:.2f}s, C(256)={t_pre_dsm+256*t_q_dsm:.2f}s", flush=True)

            grid_rec["Oracle_FatBlock4"] = {"r_star": r_star, "t_pre": t_pre_ora, "t_q": t_q_ora}
            grid_rec["no_reuse_oracle"] = {"t_pre": 0.0, "t_q": t_q_noreuse}
            grid_rec["direct_sparse_mid"] = {"t_pre": t_pre_dsm, "t_q": t_q_dsm}

            grid_rec["Q_star_v3_vs"] = {
                "exact_eigh_reuse": compute_breakeven(res_v3["t_pre"], t_q_v3, t_pre_eigh, t_q_eigh),
                "direct_sparse_mid": compute_breakeven(res_v3["t_pre"], t_q_v3, t_pre_dsm, t_q_dsm),
                "no_reuse_oracle": compute_breakeven(res_v3["t_pre"], t_q_v3, 0.0, t_q_noreuse),
            }
            grid_rec["Q_star_v2_vs"] = {
                "exact_eigh_reuse": compute_breakeven(res_v2["t_pre"], t_q_v2, t_pre_eigh, t_q_eigh),
                "direct_sparse_mid": compute_breakeven(res_v2["t_pre"], t_q_v2, t_pre_dsm, t_q_dsm),
                "no_reuse_oracle": compute_breakeven(res_v2["t_pre"], t_q_v2, 0.0, t_q_noreuse),
            }

        all_results[gname] = grid_rec

    with open("audit25_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved complete Audit #25 results to audit25_results.json")


if __name__ == "__main__":
    main()
