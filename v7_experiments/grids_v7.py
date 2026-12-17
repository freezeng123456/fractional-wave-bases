import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la

# =============================================================================
# 1. Grid Builders (Exact Audit #24 Suite: U4_1-U4_5 + Weak3 + Weak4)
# =============================================================================

def assemble_2d_fem(nx, ny, tensor_fn, mask_fn=None):
    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)
    dof_map = -np.ones((nx + 2, ny + 2), dtype=int)
    idx = 0
    coords = []
    for i in range(1, nx + 1):
        for j in range(1, ny + 1):
            x, y = i * hx, j * hy
            if mask_fn is None or mask_fn(x, y):
                dof_map[i, j] = idx
                coords.append((x, y))
                idx += 1
    n = idx
    coords = np.array(coords)

    G1 = np.array([[-1/hx, -1/hy], [1/hx, 0.0], [0.0, 1/hy]])
    G2 = np.array([[1/hx, 1/hy], [-1/hx, 0.0], [0.0, -1/hy]])
    area = 0.5 * hx * hy
    scale = 1.0 / (hx * hy)

    rows, cols, vals = [], [], []
    for i in range(nx + 1):
        for j in range(ny + 1):
            x0, y0 = i * hx, j * hy
            nodes1 = [dof_map[i, j], dof_map[i + 1, j], dof_map[i, j + 1]]
            if any(nd >= 0 for nd in nodes1):
                K1 = tensor_fn(x0 + hx / 3.0, y0 + hy / 3.0)
                Ke1 = area * (G1 @ K1 @ G1.T) * scale
                for a in range(3):
                    na = nodes1[a]
                    if na < 0: continue
                    for b in range(3):
                        nb = nodes1[b]
                        if nb < 0: continue
                        rows.append(na); cols.append(nb); vals.append(Ke1[a, b])
            nodes2 = [dof_map[i + 1, j + 1], dof_map[i, j + 1], dof_map[i + 1, j]]
            if any(nd >= 0 for nd in nodes2):
                K2 = tensor_fn(x0 + 2 * hx / 3.0, y0 + 2 * hy / 3.0)
                Ke2 = area * (G2 @ K2 @ G2.T) * scale
                for a in range(3):
                    na = nodes2[a]
                    if na < 0: continue
                    for b in range(3):
                        nb = nodes2[b]
                        if nb < 0: continue
                        rows.append(na); cols.append(nb); vals.append(Ke2[a, b])

    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    A = 0.5 * (A + A.T)
    return A, coords

def assemble_3d_fd(nx, ny, nz, k_fn):
    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)
    hz = 1.0 / (nz + 1)
    n = nx * ny * nz
    coords = np.zeros((n, 3))
    def dof(i, j, k):
        return (i * ny + j) * nz + k

    rows, cols, vals = [], [], []
    for i in range(nx):
        x = (i + 1) * hx
        for j in range(ny):
            y = (j + 1) * hy
            for k in range(nz):
                z = (k + 1) * hz
                u = dof(i, j, k)
                coords[u] = (x, y, z)
                diag = 0.0
                for di, dj, dk, h in [(-1,0,0,hx),(1,0,0,hx),(0,-1,0,hy),(0,1,0,hy),(0,0,-1,hz),(0,0,1,hz)]:
                    xm, ym, zm = x + 0.5*di*hx, y + 0.5*dj*hy, z + 0.5*dk*hz
                    kv = k_fn(xm, ym, zm) / (h * h)
                    diag += kv
                    ni, nj, nk = i + di, j + dj, k + dk
                    if 0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz:
                        v = dof(ni, nj, nk)
                        rows.append(u); cols.append(v); vals.append(-kv)
                rows.append(u); cols.append(u); vals.append(diag)
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    A = 0.5 * (A + A.T)
    return A, coords

def build_benchmark_grids():
    grids = {}

    # 1. U4_1_2D_AnisoRot_p4: n=2500 (50x50), kappa ~ 6.7e3
    def t1(x, y):
        theta = 0.65 + 0.45 * np.sin(2 * np.pi * x) * np.cos(np.pi * y)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        k1 = 2.0 + 1.2 * np.sin(3 * np.pi * x) * np.sin(2 * np.pi * y)
        k2 = 0.045 * (1.0 + 0.4 * np.cos(2 * np.pi * (x + y)))
        return R @ np.diag([k1, k2]) @ R.T
    grids["U4_1_2D_AnisoRot_p4"] = assemble_2d_fem(50, 50, t1)

    # 2. U4_2_2D_MultiIncl_p4: n=2704 (52x52), kappa ~ 2.8e5
    def t2(x, y):
        k = 1.0 + 0.3 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)
        if (x - 0.3)**2 + (y - 0.35)**2 < 0.12**2:
            k = 80.0
        elif (x - 0.72)**2 + (y - 0.68)**2 < 0.13**2:
            k = 60.0
        elif 0.55 < x < 0.85 and 0.18 < y < 0.38:
            k = 0.025
        elif 0.15 < x < 0.35 and 0.65 < y < 0.88:
            k = 0.03
        return k * np.eye(2)
    grids["U4_2_2D_MultiIncl_p4"] = assemble_2d_fem(52, 52, t2)

    # 3. U4_3_2D_Perforated_p4: n=2572 (54x54 minus 344 hole nodes), kappa ~ 4.1e3
    def mask3(x, y):
        if (x - 0.32)**2 + (y - 0.32)**2 < 0.105**2: return False
        if (x - 0.68)**2 + (y - 0.68)**2 < 0.105**2: return False
        if (x - 0.32)**2 + (y - 0.68)**2 < 0.090**2: return False
        if (x - 0.68)**2 + (y - 0.32)**2 < 0.090**2: return False
        return True
    def t3(x, y):
        k = 1.0 + 0.85 * np.sin(3 * np.pi * x) * np.cos(2 * np.pi * y)
        if x > 0.5:
            k *= 8.0
        return np.diag([k, 0.35 * k])
    grids["U4_3_2D_Perforated_p4"] = assemble_2d_fem(54, 54, t3, mask_fn=mask3)

    # 4. U4_4_3D_Hetero_p4: n=2197 (13x13x13), kappa ~ 1.4e3
    def k4(x, y, z):
        val = 1.0 + 0.5 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)
        if 0.3 < z < 0.6:
            val *= 16.0
        if 0.4 < x < 0.8 and 0.4 < y < 0.8 and z > 0.6:
            val *= 0.15
        return val
    grids["U4_4_3D_Hetero_p4"] = assemble_3d_fd(13, 13, 13, k4)

    # 5. U4_5_2D_Large_p4: n=4096 (64x64), unseen heterogeneous anisotropic + inclusions
    def t5(x, y):
        theta = 0.4 + 0.6 * np.cos(2 * np.pi * x) * np.sin(2 * np.pi * y)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        k1 = 1.2 + 0.6 * np.sin(4 * np.pi * x) * np.cos(3 * np.pi * y)
        k2 = 0.15 * (1.0 + 0.3 * np.sin(2 * np.pi * (x - y)))
        if (x - 0.35)**2 + (y - 0.62)**2 < 0.11**2:
            k1 *= 25.0; k2 *= 25.0
        elif (x - 0.70)**2 + (y - 0.30)**2 < 0.10**2:
            k1 *= 0.08; k2 *= 0.08
        return R @ np.diag([k1, k2]) @ R.T
    grids["U4_5_2D_Large_p4"] = assemble_2d_fem(64, 64, t5)

    # 6. Weak3_Extreme_1e6_Layered: kappa ~ 6.1e7 (28x28 layered, 1e6 contrast)
    def t_w3(x, y):
        k = 1e6 if (0.35 <= y <= 0.65) else 1.0
        return k * np.eye(2)
    grids["Weak3_Extreme_1e6_Layered"] = assemble_2d_fem(28, 28, t_w3)

    # 7. Weak4_UltraContrast_1e8_Layered: kappa ~ 6.1e9 (28x28 layered, 1e8 contrast)
    def t_w4(x, y):
        k = 1e8 if (0.35 <= y <= 0.65) else 1.0
        return k * np.eye(2)
    grids["Weak4_UltraContrast_1e8_Layered"] = assemble_2d_fem(28, 28, t_w4)

    return grids

if __name__ == "__main__":
    grids = build_benchmark_grids()
    for name, (A, coords) in grids.items():
        ev_max = spla.eigsh(A, k=1, which='LA', return_eigenvectors=False)[0]
        lu = spla.splu(A)
        op = spla.LinearOperator(A.shape, matvec=lu.solve)
        inv_max = spla.eigsh(op, k=1, which='LA', return_eigenvectors=False)[0]
        ev_min = 1.0 / inv_max
        print(f"{name:32s}: n={A.shape[0]:4d}, nnz={A.nnz:6d}, lmin={ev_min:8.3f}, lmax={ev_max:10.2e}, kappa={ev_max/ev_min:.2e}")
