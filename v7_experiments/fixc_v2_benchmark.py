import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la

from grids_v7 import build_benchmark_grids

N_STEPS = 256
H_HALF = 1.0 / 64.0
DT = 2.0 * H_HALF
T_END = N_STEPS * DT
ALPHAS = [0.25, 0.5, 0.75, 1.0]
TOL = 1e-6


def make_sources_and_forcings(coords, p=4):
    n, dim = coords.shape
    if dim == 2:
        centers = np.array([[0.22, 0.28], [0.76, 0.24], [0.26, 0.74], [0.74, 0.78]])
        sigma = 0.055
    else:
        centers = np.array([[0.25, 0.25, 0.25], [0.75, 0.25, 0.75],
                            [0.25, 0.75, 0.75], [0.75, 0.75, 0.25]])
        sigma = 0.11
    B = np.zeros((n, p))
    for j in range(p):
        d2 = np.sum((coords - centers[j])**2, axis=1)
        B[:, j] = np.exp(-0.5 * d2 / (sigma**2))
    B, _ = np.linalg.qr(B, mode='reduced')

    t_mid = (np.arange(N_STEPS) + 0.5) * DT
    c1 = np.zeros((p, N_STEPS))
    c1[0] = np.sin(2.3 * t_mid) * np.exp(-0.15 * (t_mid - 2.0)**2) + 0.4 * np.cos(7.1 * t_mid)
    c1[1] = np.cos(3.7 * t_mid) * np.exp(-0.20 * (t_mid - 4.5)**2) - 0.3 * np.sin(9.3 * t_mid)
    c1[2] = np.sin(5.1 * t_mid + 0.7) * np.exp(-0.12 * (t_mid - 3.0)**2) + 0.5 * np.sin(1.7 * t_mid)
    c1[3] = np.cos(6.4 * t_mid - 0.4) * np.exp(-0.18 * (t_mid - 6.0)**2) + 0.35 * np.cos(4.2 * t_mid)

    c2 = np.zeros((p, N_STEPS))
    c2[0] = np.sin((1.5 + 0.6 * t_mid) * t_mid) * np.exp(-0.08 * (t_mid - 3.5)**2)
    c2[1] = np.cos((2.0 + 0.8 * t_mid) * t_mid) * np.exp(-0.10 * (t_mid - 2.5)**2)
    c2[2] = (t_mid / T_END) * np.sin(11.0 * t_mid) + 0.5 * np.exp(-2.0 * (t_mid - 1.2)**2)
    c2[3] = (1.0 - t_mid / T_END) * np.cos(8.5 * t_mid) - 0.6 * np.exp(-1.5 * (t_mid - 5.2)**2)
    return B, [c1, c2]


def solve_diagonal_midpoint(eigs, B_hat, c_hist, alpha):
    r = eigs.shape[0]
    w_a = np.power(np.maximum(eigs, 1e-15), alpha)
    h = H_HALF
    h2w = (h * h) * w_a
    inv_lhs = 1.0 / (1.0 + h2w)
    c_u = (1.0 - h2w) * inv_lhs
    c_v = (2.0 * h) * inv_lhs
    c_g = (2.0 * h * h) * inv_lhs
    inv_h = 1.0 / h

    G = B_hat @ c_hist
    U = np.empty((r, N_STEPS))
    V = np.empty((r, N_STEPS))
    u = np.zeros(r)
    v = np.zeros(r)
    for k in range(N_STEPS):
        u_next = c_u * u + c_v * v + c_g * G[:, k]
        v_next = (u_next - u) * inv_h - v
        U[:, k] = u_next
        V[:, k] = v_next
        u = u_next
        v = v_next
    return U, V


def eval_true_error_from_eigs(Q_full, lam_full, ref_sols, V_sub, theta, Z, B, forcings):
    theta = np.maximum(theta, 1e-15)
    B_Z = Z.T @ (V_sub.T @ B)
    QtVZ = (Q_full.T @ V_sub) @ Z

    worst_err = 0.0
    errs_by_alpha = {}
    for alpha in ALPHAS:
        lam_a = np.power(lam_full, alpha)
        a_max = 0.0
        for fi, c_hist in enumerate(forcings):
            U_ref, V_ref, cum_E_ref = ref_sols[(alpha, fi)]
            Y_hat, W_hat = solve_diagonal_midpoint(theta, B_Z, c_hist, alpha)
            eu = U_ref - QtVZ @ Y_hat
            ev = V_ref - QtVZ @ W_hat
            E_err = np.sum(lam_a[:, None] * (eu * eu) + ev * ev, axis=0)
            cum_E_err = np.cumsum(E_err)
            rel = float(np.max(np.sqrt(cum_E_err / cum_E_ref)))
            if rel > a_max:
                a_max = rel
            if rel > worst_err:
                worst_err = rel
        errs_by_alpha[alpha] = a_max
    return worst_err, errs_by_alpha


def block_cgs2(V_cur, U):
    U = U - V_cur @ (V_cur.T @ U)
    U = U - V_cur @ (V_cur.T @ U)
    return U


def col_norm(X):
    nrms = np.linalg.norm(X, axis=0)
    nrms[nrms == 0] = 1.0
    return X / nrms


def align16(r_val, r0=4):
    k = int(np.ceil(max(0, r_val - r0) / 16.0))
    return r0 + 16 * k


def cho_s1_check(V_cur, AV_cur, H_cur, B_V, forcings, algebraic_opt=True):
    """Stage-1 ChoS1_ZeroLag check for alpha=1.0 (exact zero-lag)."""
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
    nf = len(forcings)
    G_stack = np.empty((r, nf, N_STEPS), order='F')
    for fi, c in enumerate(forcings):
        G_stack[:, fi, :] = (2.0 * h2) * (B_V @ c)

    U_all = np.empty((r, nf * N_STEPS), order='F')
    Y_mids = np.empty((r, nf * N_STEPS), order='F')
    V_sq = np.empty((nf, N_STEPS))
    u = np.zeros((r, nf), order='F')
    v = np.zeros((r, nf), order='F')

    if algebraic_opt:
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
    else:
        cum_Es = np.empty((nf, N_STEPS))
        Hu = np.zeros((r, nf), order='F')
        for k in range(N_STEPS):
            rhs = u - h2 * Hu + (2.0 * h) * v + G_stack[:, :, k]
            u_next = la.cho_solve(c_fac, rhs, check_finite=False)
            v_next = (u_next - u) * inv_h - v
            ymid = 0.5 * (u_next + u)
            for fi in range(nf):
                Y_mids[:, fi * N_STEPS + k] = ymid[:, fi]
            Hu_next = H_cur @ u_next
            E_k = np.sum(u_next * Hu_next, axis=0) + np.sum(v_next * v_next, axis=0)
            cum_Es[:, k] = E_k if k == 0 else (cum_Es[:, k - 1] + E_k)
            u = u_next
            v = v_next
            Hu = Hu_next
        HY = H_cur @ Y_mids
        R = AV_cur @ Y_mids - V_cur @ HY
        r_norms = np.linalg.norm(R, axis=0)
        eta_s1 = 0.0
        for fi in range(nf):
            rn = r_norms[fi * N_STEPS:(fi + 1) * N_STEPS]
            err_amp = np.cumsum(DT * rn)
            rel = float(np.max(np.sqrt(np.cumsum(err_amp * err_amp) / np.maximum(cum_Es[fi], 1e-30))))
            if rel > eta_s1:
                eta_s1 = rel

    t_res = time.perf_counter() - t1
    return eta_s1, t_cho, t_res


class R6ReuseGate:
    """Stage-2 R6_FracQuad_Res: lu0 + 6 inv-power + cached Balakrishnan + residual-weighted SVD q=12 + upper tail."""
    def __init__(self, A, q_svd=12):
        self.A = A
        self.n = A.shape[0]
        self.q_svd = q_svd
        self.initialized = False
        self.t_setup = 0.0

    def _init_quad(self, lmax_est):
        t0 = time.perf_counter()
        n = self.n
        lu0 = spla.splu(self.A)
        rng = np.random.default_rng(12345)
        x = rng.standard_normal(n)
        x /= np.linalg.norm(x)
        for _ in range(6):
            y = lu0.solve(x)
            x = y / np.linalg.norm(y)
        lmin = max(float(x @ (self.A @ x)), 1e-12)

        xp = rng.standard_normal(n)
        xp /= np.linalg.norm(xp)
        for _ in range(8):
            yp = self.A @ xp
            xp = yp / np.linalg.norm(yp)
        lmax = max(float(xp @ (self.A @ xp)), lmax_est)

        t_lo = lmin / 10.0
        t_hi = 50.0 * lmax
        xi_lo, xi_hi = np.log(t_lo), np.log(t_hi)
        span = xi_hi - xi_lo
        m_quad = max(10, min(20, int(np.ceil(0.75 * span))))

        gl_x, gl_w = np.polynomial.legendre.leggauss(m_quad)
        xis = 0.5 * (xi_hi - xi_lo) * gl_x + 0.5 * (xi_hi + xi_lo)
        w_xis = 0.5 * (xi_hi - xi_lo) * gl_w
        ts = np.exp(xis)

        I_sp = sp.eye(n, format='csc')
        lus = [spla.splu((t_val * I_sp + self.A).tocsc()) for t_val in ts]

        self.lmin = lmin
        self.lmax = lmax
        self.t_hi = t_hi
        self.ts = ts
        self.w_xis = w_xis
        self.lus = lus
        self.initialized = True
        self.t_setup = time.perf_counter() - t0

    def evaluate(self, V_cur, AV_cur, H_cur, B_V, forcings):
        t0 = time.perf_counter()
        theta, Z = la.eigh(H_cur)
        theta = np.maximum(theta, 1e-15)
        if not self.initialized:
            self._init_quad(float(theta[-1]))

        B_Z = Z.T @ B_V
        nf = len(forcings)
        q = self.q_svd

        eta_by_alpha = {}
        worst_eta = 0.0

        # 1. Exact alpha=1.0 residual check
        Y_mids_1, cum_Es_1 = [], []
        for fi, c_hist in enumerate(forcings):
            Yh, Wh = solve_diagonal_midpoint(theta, B_Z, c_hist, 1.0)
            Y_prev = np.zeros_like(Yh)
            Y_prev[:, 1:] = Yh[:, :-1]
            Y_mids_1.append(0.5 * (Yh + Y_prev))
            cum_Es_1.append(np.cumsum(np.sum(theta[:, None] * (Yh * Yh) + Wh * Wh, axis=0)))
        Y1_all = np.hstack(Y_mids_1)
        R1 = AV_cur @ (Z @ Y1_all) - V_cur @ (Z @ (theta[:, None] * Y1_all))
        r1_norms = np.linalg.norm(R1, axis=0)
        eta_1 = 0.0
        for fi in range(nf):
            rn = r1_norms[fi * N_STEPS:(fi + 1) * N_STEPS]
            err_amp = np.cumsum(DT * rn)
            rel = float(np.max(np.sqrt(np.cumsum(err_amp * err_amp) / np.maximum(cum_Es_1[fi], 1e-30))))
            eta_1 = max(eta_1, rel)
        eta_by_alpha[1.0] = eta_1
        worst_eta = max(worst_eta, eta_1)

        # 2. Fractional alphas in {0.25, 0.5, 0.75} with strict RESIDUAL-WEIGHTED SVD (q=12) + Balakrishnan + upper tail
        frac_alphas = [a for a in ALPHAS if a < 1.0]
        tasks, U_blocks, col_offsets = [], [], [0]

        for alpha in frac_alphas:
            th_a = np.power(theta, alpha)
            th_am1 = np.power(theta, alpha - 1.0)
            Y_list, cum_E_list = [], []
            for fi, c_hist in enumerate(forcings):
                Yh, Wh = solve_diagonal_midpoint(theta, B_Z, c_hist, alpha)
                Y_prev = np.zeros_like(Yh)
                Y_prev[:, 1:] = Yh[:, :-1]
                Y_list.append(0.5 * (Yh + Y_prev))
                cum_E_list.append(np.cumsum(np.sum(th_a[:, None] * (Yh * Yh) + Wh * Wh, axis=0)))
            Y_cat = np.hstack(Y_list)
            # Residual-weighted proxy: R_proxy = W_perp Z (theta^{alpha-1} Y_cat)
            Y_w = th_am1[:, None] * Y_cat
            R_proxy = AV_cur @ (Z @ Y_w) - V_cur @ (Z @ (theta[:, None] * Y_w))
            G_gram = R_proxy.T @ R_proxy
            s2, W_all = la.eigh(G_gram)
            q_eff = min(q, nf * N_STEPS)
            idx = np.argsort(s2)[::-1]
            W_q = W_all[:, idx[:q_eff]]
            U_q = Y_cat @ W_q
            tail_s2 = float(np.sum(np.maximum(s2[idx[q_eff:]], 0.0)))
            tail_step_rms = np.sqrt(tail_s2 / (nf * N_STEPS))
            tasks.append((alpha, W_q, cum_E_list, tail_step_rms))
            U_blocks.append(U_q)
            col_offsets.append(col_offsets[-1] + q_eff)

        U_all = np.hstack(U_blocks)
        total_q = U_all.shape[1]
        ZU_all = Z @ U_all
        V_ZU_all = V_cur @ ZU_all
        Wperp_U = AV_cur @ ZU_all - V_cur @ (Z @ (theta[:, None] * U_all))
        D_all = np.zeros((self.n, total_q), order='F')
        alpha_cols = np.empty(total_q)
        for ti, (alpha, W_q, cum_E_list, _) in enumerate(tasks):
            alpha_cols[col_offsets[ti]:col_offsets[ti + 1]] = alpha
        sin_pref = np.sin(np.pi * alpha_cols) / np.pi

        for t_val, w_xi, lu_t in zip(self.ts, self.w_xis, self.lus):
            X_l = U_all / (t_val + theta)[:, None]
            P_l = Z @ X_l
            Q_l = AV_cur @ P_l - (V_ZU_all - t_val * (V_cur @ P_l))
            S_l = lu_t.solve(Q_l)
            D_all += S_l * (sin_pref * w_xi * np.power(t_val, alpha_cols + 1.0))[None, :]
        D_all += Wperp_U * (sin_pref * np.power(self.t_hi, alpha_cols - 1.0) / (1.0 - alpha_cols))[None, :]

        for ti, (alpha, W_q, cum_E_list, tail_rms) in enumerate(tasks):
            c0, c1 = col_offsets[ti], col_offsets[ti + 1]
            D_q = D_all[:, c0:c1]
            G_D = D_q.T @ D_q
            rn_all = np.sqrt(np.maximum(np.sum((W_q @ G_D) * W_q, axis=1), 0.0)) + tail_rms
            a_eta = 0.0
            for fi in range(nf):
                rn = rn_all[fi * N_STEPS:(fi + 1) * N_STEPS]
                err_amp = np.cumsum(DT * rn)
                rel = float(np.max(np.sqrt(np.cumsum(err_amp * err_amp) / np.maximum(cum_E_list[fi], 1e-30))))
                a_eta = max(a_eta, rel)
            eta_by_alpha[alpha] = a_eta
            worst_eta = max(worst_eta, a_eta)

        t_eval = time.perf_counter() - t0
        return worst_eta, eta_by_alpha, theta, Z, t_eval


def build_fatblock4_step(A, lu_shift, V, AV, H, r, W, p, mode_b, max_r):
    fb_triggered = 0
    if r >= max_r:
        return r, W, mode_b, fb_triggered, False
    if mode_b == 4:
        W1 = lu_shift.solve(W)
        W2 = lu_shift.solve(W1)
        W3 = lu_shift.solve(W2)
        W4 = lu_shift.solve(W3)
        U = np.hstack([W1, W2, W3, W4])
        U = block_cgs2(V[:, :r], U)
        Q_blk, R_qr = np.linalg.qr(U, mode='reduced')
        dr = np.abs(np.diag(R_qr))
        if dr.min() < 1e-8 * dr.max():
            fb_triggered = 1
            mode_b = 1
        else:
            m = min(Q_blk.shape[1], max_r - r)
            Q_blk = Q_blk[:, :m]
            AQ_blk = A @ Q_blk
            V[:, r:r + m] = Q_blk
            AV[:, r:r + m] = AQ_blk
            V_old = V[:, :r]
            H_12 = V_old.T @ AQ_blk
            H_22 = Q_blk.T @ AQ_blk
            H_22 = 0.5 * (H_22 + H_22.T)
            H[:r, r:r + m] = H_12
            H[r:r + m, :r] = H_12.T
            H[r:r + m, r:r + m] = H_22
            r += m
            W = Q_blk[:, -p:] if m >= p else col_norm(Q_blk)
            return r, W, mode_b, fb_triggered, True

    added = 0
    for _ in range(4):
        if r >= max_r:
            break
        U = lu_shift.solve(W)
        U = block_cgs2(V[:, :r], U)
        Q_blk, R_qr = np.linalg.qr(U, mode='reduced')
        dr = np.abs(np.diag(R_qr))
        keep = dr >= 1e-12 * max(dr.max(), 1e-30)
        Q_blk = Q_blk[:, keep]
        m = min(Q_blk.shape[1], max_r - r)
        if m == 0:
            break
        Q_blk = Q_blk[:, :m]
        AQ_blk = A @ Q_blk
        V[:, r:r + m] = Q_blk
        AV[:, r:r + m] = AQ_blk
        V_old = V[:, :r]
        H_12 = V_old.T @ AQ_blk
        H_22 = Q_blk.T @ AQ_blk
        H_22 = 0.5 * (H_22 + H_22.T)
        H[:r, r:r + m] = H_12
        H[r:r + m, :r] = H_12.T
        H[r:r + m, r:r + m] = H_22
        r += m
        added += m
        W = Q_blk if m == p else col_norm(U)
    return r, W, mode_b, fb_triggered, (added > 0)


def run_fixc(A, B, forcings, variant="v2", max_r=None):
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

    r6_gate = R6ReuseGate(A, q_svd=12)

    s1_calls = 0
    s2_calls = 0
    t_s1_total = 0.0
    t_s2_total = 0.0
    in_s2 = False

    if variant == "v1":
        next_check_r = align16(68, r0=p)
    else:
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
            eta_s1, t_cho, t_res = cho_s1_check(
                V_cur, AV_cur, H_cur, B_V, forcings, algebraic_opt=(variant == "v2")
            )
            t_s1_total += (t_cho + t_res)
            if eta_s1 <= TOL:
                in_s2 = True
            else:
                if variant == "v1":
                    next_check_r = align16(r + 64, r0=p)
                else:
                    next_check_r = align16(max(r + 64, int(round(r * 1.25))), r0=p)
                continue

        s2_calls += 1
        eta_r6, _, theta, Z, t_eval = r6_gate.evaluate(V_cur, AV_cur, H_cur, B_V, forcings)
        t_s2_total += t_eval
        eta_final = eta_r6
        theta_final = theta
        Z_final = Z

        if eta_r6 <= TOL:
            break
        else:
            if variant == "v1":
                jump = 32 if eta_r6 > 10.0 * TOL else 16
            else:
                if eta_r6 > 100.0 * TOL:
                    jump = align16(max(96, int(0.15 * r)), r0=0)
                elif eta_r6 > 10.0 * TOL:
                    jump = 64
                elif eta_r6 > 3.0 * TOL:
                    jump = 32
                else:
                    jump = 16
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
        "V": V_cur,
        "theta": theta_final,
        "Z": Z_final,
        "V_Z": V_Z,
        "B_Z": B_Z,
    }


def find_oracle_rstar_and_time(A, B, forcings, Q_full, lam_full, ref_sols, r_upper):
    n = A.shape[0]
    p = B.shape[1]
    M_mat = (sp.eye(n, format='csc') + (H_HALF**2) * A).tocsc()
    lu_shift = spla.splu(M_mat)
    V = np.zeros((n, r_upper + 32), order='F')
    AV = np.zeros((n, r_upper + 32), order='F')
    H = np.zeros((r_upper + 32, r_upper + 32), order='F')
    V[:, :p] = B; AV[:, :p] = A @ B
    H[:p, :p] = 0.5 * (V[:, :p].T @ AV[:, :p] + (V[:, :p].T @ AV[:, :p]).T)
    r = p; W = B.copy(); mode_b = 4
    while r < r_upper:
        r, W, mode_b, _, ok = build_fatblock4_step(A, lu_shift, V, AV, H, r, W, p, mode_b, r_upper)
        if not ok:
            break

    max_k = (r - p) // 16
    lo, hi = 1, max_k
    r_star = r
    while lo <= hi:
        mid = (lo + hi) // 2
        rm = p + 16 * mid
        Hm = np.ascontiguousarray(H[:rm, :rm])
        th, Z = la.eigh(Hm)
        err, _ = eval_true_error_from_eigs(Q_full, lam_full, ref_sols, V[:, :rm], th, Z, B, forcings)
        if err <= TOL:
            r_star = rm
            hi = mid - 1
        else:
            lo = mid + 1

    t0 = time.perf_counter()
    lu_o = spla.splu((sp.eye(n, format='csc') + (H_HALF**2) * A).tocsc())
    Vo = np.zeros((n, r_star + 16), order='F')
    AVo = np.zeros((n, r_star + 16), order='F')
    Ho = np.zeros((r_star + 16, r_star + 16), order='F')
    Vo[:, :p] = B; AVo[:, :p] = A @ B
    Ho[:p, :p] = 0.5 * (Vo[:, :p].T @ AVo[:, :p] + (Vo[:, :p].T @ AVo[:, :p]).T)
    ro = p; Wo = B.copy(); mb = 4
    while ro < r_star:
        ro, Wo, mb, _, ok = build_fatblock4_step(A, lu_o, Vo, AVo, Ho, ro, Wo, p, mb, r_star)
        if not ok:
            break
    Vo_c = np.asfortranarray(Vo[:, :ro])
    Ho_c = np.ascontiguousarray(Ho[:ro, :ro])
    th_o, Z_o = la.eigh(Ho_c)
    th_o = np.maximum(th_o, 1e-15)
    t_basis_and_eigh = time.perf_counter() - t0
    VZ_o = np.asfortranarray(Vo_c @ Z_o)
    BZ_o = Z_o.T @ (Vo_c.T @ B)
    t_pre_oracle = time.perf_counter() - t0
    return r_star, t_pre_oracle, t_basis_and_eigh, Vo_c, th_o, Z_o, VZ_o, BZ_o


def time_subspace_query(V_Z, theta, B_Z, forcings):
    t0 = time.perf_counter()
    cnt = 0
    for alpha in ALPHAS:
        for c_hist in forcings:
            Yh, Wh = solve_diagonal_midpoint(theta, B_Z, c_hist, alpha)
            U_full = V_Z @ Yh
            V_full = V_Z @ Wh
            _ = U_full[0, -1] + V_full[0, -1]
            cnt += 1
    return (time.perf_counter() - t0) / cnt


def time_no_reuse_query(Vo, theta, Z, B, forcings, t_basis_and_eigh):
    B_Z = Z.T @ (Vo.T @ B)
    t0 = time.perf_counter()
    cnt = 0
    for alpha in ALPHAS:
        for c_hist in forcings:
            Yh, Wh = solve_diagonal_midpoint(theta, B_Z, c_hist, alpha)
            U_full = Vo @ (Z @ Yh)
            V_full = Vo @ (Z @ Wh)
            _ = U_full[0, -1] + V_full[0, -1]
            cnt += 1
    t_solve = (time.perf_counter() - t0) / cnt
    return t_basis_and_eigh + t_solve


def time_direct_sparse_mid(A, B, forcings):
    n = A.shape[0]
    h = H_HALF
    h2 = h * h
    inv_h = 1.0 / h

    t0 = time.perf_counter()
    lu_mid = spla.splu((sp.eye(n, format='csc') + h2 * A).tocsc())
    t_pre = time.perf_counter() - t0

    t1 = time.perf_counter()
    for c_hist in forcings:
        Bc = B @ c_hist
        U_full = np.empty((n, N_STEPS))
        V_full = np.empty((n, N_STEPS))
        u = np.zeros(n)
        v = np.zeros(n)
        for k in range(N_STEPS):
            rhs = 2.0 * u + (2.0 * h) * v + (2.0 * h2) * Bc[:, k]
            u_next = lu_mid.solve(rhs) - u
            v_next = (u_next - u) * inv_h - v
            U_full[:, k] = u_next
            V_full[:, k] = v_next
            u = u_next
            v = v_next
        _ = U_full[0, -1] + V_full[0, -1]
    t_q = (time.perf_counter() - t1) / len(forcings)
    return t_pre, t_q


def check_partial_eigsh(A, Q_full, lam_full, ref_sols, B, forcings, do_timing=True):
    n = A.shape[0]
    lo, hi = 1, n
    k_star = n
    while lo <= hi:
        mid = (lo + hi) // 2
        worst_err = 0.0
        for alpha in ALPHAS:
            lam_a = np.power(lam_full, alpha)
            for fi in range(len(forcings)):
                U_ref, V_ref, cum_E_ref = ref_sols[(alpha, fi)]
                eu = U_ref[mid:, :]
                ev = V_ref[mid:, :]
                E_err = np.sum(lam_a[mid:, None] * (eu * eu) + ev * ev, axis=0)
                rel = float(np.max(np.sqrt(np.cumsum(E_err) / cum_E_ref)))
                if rel > worst_err:
                    worst_err = rel
        if worst_err <= TOL:
            k_star = mid
            hi = mid - 1
        else:
            lo = mid + 1

    res = {"k_star": k_star, "k_frac": k_star / n, "t_pre_eigsh": None, "t_q_eigsh": None}
    if do_timing:
        k_probe = min(250, n // 4)
        t0 = time.perf_counter()
        spla.eigsh(A, k=k_probe, sigma=0.0, which='LM')
        res["t_probe_k"] = k_probe
        res["t_probe_s"] = time.perf_counter() - t0
    return res


def compute_breakeven(t_pre_a, t_q_a, t_pre_b, t_q_b):
    if t_pre_a <= t_pre_b and t_q_a <= t_q_b:
        return "ALWAYS (0)"
    if t_pre_a >= t_pre_b and t_q_a >= t_q_b:
        return "NEVER"
    if t_pre_a > t_pre_b and t_q_a < t_q_b:
        q_star = (t_pre_a - t_pre_b) / (t_q_b - t_q_a)
        return f"{q_star:.1f}"
    q_max = (t_pre_b - t_pre_a) / (t_q_a - t_q_b)
    return f"<{q_max:.1f}"


def main():
    grids = build_benchmark_grids()
    all_results = {}

    for gname, (A, coords) in grids.items():
        n = A.shape[0]
        is_weak = gname.startswith("Weak")
        print(f"\n{'='*78}\nGRID: {gname} (n={n}, nnz={A.nnz})\n{'='*78}", flush=True)
        B, forcings = make_sources_and_forcings(coords, p=4)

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
        print(f"exact_eigh_reuse: T_pre={t_pre_eigh:.3f}s, t_q={t_q_eigh*1e3:.2f}ms, C(64)={t_pre_eigh+64*t_q_eigh:.2f}s, C(256)={t_pre_eigh+256*t_q_eigh:.2f}s, kappa={kappa:.2e}", flush=True)

        max_r = min(n, 2200)
        res_v2 = run_fixc(A, B, forcings, variant="v2", max_r=max_r)
        err_v2, _ = eval_true_error_from_eigs(
            Q_full, lam_full, ref_sols, res_v2["V"], res_v2["theta"], res_v2["Z"], B, forcings
        )
        t_q_v2 = time_subspace_query(res_v2["V_Z"], res_v2["theta"], res_v2["B_Z"], forcings)
        print(f"FixC_v2: r={res_v2['r_stop']:4d}, fb={res_v2['fb']}, S1#={res_v2['s1_calls']:2d}, S2#={res_v2['s2_calls']:2d}, "
              f"T_pre={res_v2['t_pre']:.3f}s (S1={res_v2['t_s1']:.2f}s, S2={res_v2['t_s2']:.2f}s, cert={100*res_v2['t_cert']/res_v2['t_pre']:.1f}%), "
              f"t_q={t_q_v2*1e3:.2f}ms, eta={res_v2['eta_r6']:.2e}, true_err={err_v2:.2e}", flush=True)

        res_v1 = run_fixc(A, B, forcings, variant="v1", max_r=max_r)
        err_v1, _ = eval_true_error_from_eigs(
            Q_full, lam_full, ref_sols, res_v1["V"], res_v1["theta"], res_v1["Z"], B, forcings
        )
        t_q_v1 = time_subspace_query(res_v1["V_Z"], res_v1["theta"], res_v1["B_Z"], forcings)
        print(f"FixC_v1: r={res_v1['r_stop']:4d}, fb={res_v1['fb']}, S1#={res_v1['s1_calls']:2d}, S2#={res_v1['s2_calls']:2d}, "
              f"T_pre={res_v1['t_pre']:.3f}s (S1={res_v1['t_s1']:.2f}s, S2={res_v1['t_s2']:.2f}s, cert={100*res_v1['t_cert']/res_v1['t_pre']:.1f}%), "
              f"t_q={t_q_v1*1e3:.2f}ms, eta={res_v1['eta_r6']:.2e}, true_err={err_v1:.2e}", flush=True)

        grid_rec = {
            "n": n, "nnz": A.nnz, "kappa": kappa, "is_weak": is_weak,
            "FixC_v2": {
                "r_stop": res_v2["r_stop"], "fb": res_v2["fb"],
                "s1": res_v2["s1_calls"], "s2": res_v2["s2_calls"],
                "t_pre": res_v2["t_pre"], "t_s1": res_v2["t_s1"], "t_s2": res_v2["t_s2"],
                "t_cert": res_v2["t_cert"], "cert_pct": 100.0 * res_v2["t_cert"] / res_v2["t_pre"],
                "t_q": t_q_v2, "eta_r6": res_v2["eta_r6"], "true_err": err_v2,
                "false_stop": bool(res_v2["eta_r6"] <= TOL and err_v2 > TOL),
            },
            "FixC_v1": {
                "r_stop": res_v1["r_stop"], "fb": res_v1["fb"],
                "s1": res_v1["s1_calls"], "s2": res_v1["s2_calls"],
                "t_pre": res_v1["t_pre"], "t_s1": res_v1["t_s1"], "t_s2": res_v1["t_s2"],
                "t_cert": res_v1["t_cert"], "cert_pct": 100.0 * res_v1["t_cert"] / res_v1["t_pre"],
                "t_q": t_q_v1, "eta_r6": res_v1["eta_r6"], "true_err": err_v1,
                "false_stop": bool(res_v1["eta_r6"] <= TOL and err_v1 > TOL),
            },
            "exact_eigh_reuse": {"t_pre": t_pre_eigh, "t_q": t_q_eigh},
        }

        if not is_weak:
            r_upper = max(res_v2["r_stop"], res_v1["r_stop"])
            r_star, t_pre_ora, t_be_ora, Vo, th_o, Z_o, VZ_o, BZ_o = find_oracle_rstar_and_time(
                A, B, forcings, Q_full, lam_full, ref_sols, r_upper
            )
            t_q_ora = time_subspace_query(VZ_o, th_o, BZ_o, forcings)
            t_q_noreuse = time_no_reuse_query(Vo, th_o, Z_o, B, forcings, t_be_ora)
            print(f"Oracle : r*={r_star:4d}, T_pre={t_pre_ora:.3f}s, t_q={t_q_ora*1e3:.2f}ms | no_reuse t_q={t_q_noreuse:.3f}s", flush=True)

            t_pre_dsm, t_q_dsm = time_direct_sparse_mid(A, B, forcings)
            print(f"DSM(a1): T_pre={t_pre_dsm:.3f}s, t_q={t_q_dsm*1e3:.2f}ms, C(64)={t_pre_dsm+64*t_q_dsm:.2f}s, C(256)={t_pre_dsm+256*t_q_dsm:.2f}s", flush=True)

            do_eigsh_time = (gname in ["U4_1_2D_AnisoRot_p4", "U4_4_3D_Hetero_p4"])
            eigsh_rec = check_partial_eigsh(A, Q_full, lam_full, ref_sols, B, forcings, do_timing=do_eigsh_time)
            print(f"eigsh  : k*={eigsh_rec['k_star']}/{n} ({100*eigsh_rec['k_frac']:.1f}%), extra={eigsh_rec}", flush=True)

            grid_rec["Oracle_FatBlock4"] = {"r_star": r_star, "t_pre": t_pre_ora, "t_q": t_q_ora}
            grid_rec["no_reuse_oracle"] = {"t_pre": 0.0, "t_q": t_q_noreuse}
            grid_rec["direct_sparse_mid"] = {"t_pre": t_pre_dsm, "t_q": t_q_dsm}
            grid_rec["partial_eigsh_reuse"] = eigsh_rec

            grid_rec["Q_star_v2_vs"] = {
                "direct_sparse_mid": compute_breakeven(res_v2["t_pre"], t_q_v2, t_pre_dsm, t_q_dsm),
                "exact_eigh_reuse": compute_breakeven(res_v2["t_pre"], t_q_v2, t_pre_eigh, t_q_eigh),
                "no_reuse_oracle": compute_breakeven(res_v2["t_pre"], t_q_v2, 0.0, t_q_noreuse),
            }

        all_results[gname] = grid_rec

    with open("audit24_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved complete strict results to audit24_results.json")


if __name__ == "__main__":
    main()
