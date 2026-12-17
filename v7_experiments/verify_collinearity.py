import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import scipy.linalg as la
from grids_v7 import build_benchmark_grids
from fixc_v2_benchmark import make_sources_and_forcings, run_fixc, build_fatblock4_step, H_HALF
import scipy.sparse as sp
import scipy.sparse.linalg as spla

grids = build_benchmark_grids()

print(f"{'Grid':32s} | {'n':>4s} | {'r':>4s} | {'fb':>2s} | {'sig_1':>9s} | {'sig_4':>9s} | {'sig_5':>9s} | {'sig_8':>9s} | {'s5/s1':>9s} | {'leak_AB':>9s} | {'||W_p||_F':>9s}")
print("-" * 135)

# Use r_stop from Audit 24 or build up to r=404 / r_stop
# Actually let's test at r_mid=260 AND at r_stop (from quick build)
# To be fast, let's check audit24_results_strict.json for exact r_stop values!
import json
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit24_results.json")) as f:
    a24 = json.load(f)

for gname, (A, coords) in grids.items():
    n = A.shape[0]
    p = 4
    B, forcings = make_sources_and_forcings(coords, p=p)
    r_target = a24[gname]["FixC_v2"]["r_stop"]

    M_mat = (sp.eye(n, format='csc') + (H_HALF**2) * A).tocsc()
    lu_shift = spla.splu(M_mat)
    V = np.zeros((n, r_target + 32), order='F')
    AV = np.zeros((n, r_target + 32), order='F')
    H = np.zeros((r_target + 32, r_target + 32), order='F')
    V[:, :p] = B
    AV[:, :p] = A @ B
    H[:p, :p] = 0.5 * (V[:, :p].T @ AV[:, :p] + (V[:, :p].T @ AV[:, :p]).T)

    r = p
    W = B.copy()
    mode_b = 4
    fb = 0
    while r < r_target:
        r, W, mode_b, fb_t, ok = build_fatblock4_step(A, lu_shift, V, AV, H, r, W, p, mode_b, r_target)
        fb += fb_t
        if not ok:
            break

    V_cur = V[:, :r]
    AV_cur = AV[:, :r]
    H_cur = H[:r, :r]

    W_perp = AV_cur - V_cur @ H_cur
    sv = la.svdvals(W_perp)
    norm_W = np.linalg.norm(W_perp, 'fro')

    # Candidate U_perp from (I - V V^T) A B = AB - V H[:, :p]
    # Use CGS2 against V_cur for numerical cleanliness
    R_AB = AV_cur[:, :p] - V_cur @ H_cur[:, :p]
    R_AB = R_AB - V_cur @ (V_cur.T @ R_AB)
    U_perp, R_u = np.linalg.qr(R_AB, mode='reduced')
    # Check leakage outside U_perp
    proj = U_perp @ (U_perp.T @ W_perp)
    leak = np.linalg.norm(W_perp - proj, 'fro') / max(norm_W, 1e-30)

    s1 = sv[0]
    s4 = sv[3] if len(sv) > 3 else 0.0
    s5 = sv[4] if len(sv) > 4 else 0.0
    s8 = sv[7] if len(sv) > 7 else 0.0
    print(f"{gname:32s} | {n:4d} | {r:4d} | {fb:2d} | {s1:9.2e} | {s4:9.2e} | {s5:9.2e} | {s8:9.2e} | {s5/s1:9.2e} | {leak:9.2e} | {norm_W:9.2e}")
