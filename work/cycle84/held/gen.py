"""Independent deterministic midpoint wave challenges. No solver dependencies."""
from pathlib import Path
from hashlib import sha256

import numpy as np
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
ROOT = 14760135715219391630924497074575414649
ORDERS = ((1, 1), (1, 2), (7, 13), (11, 12))
H = 1/64


def grid(y, x, rng):
    n = x*y
    g = np.arange(n).reshape(y, x)
    a = np.r_[g[:, :-1].ravel(), g[:-1, :].ravel()]
    b = np.r_[g[:, 1:].ravel(), g[1:, :].ravel()]
    # Zigzag channels with alternating transverse and longitudinal conductivity.
    i, j = np.divmod(a, x)
    ridges = ((i + (j//4 + j//7) % 5) % 9)
    dirs = (b-a == x)
    high = (ridges < 4) ^ (dirs & (j%13 < 6))
    w = np.where(high, rng.integers(169, 191, a.size),
                       rng.integers(1, 6, a.size))
    w[ridges == 4] = 1
    w[ridges == 8] = 190
    spots = rng.choice(np.flatnonzero((ridges != 4) & (ridges != 8)), 190,
                       replace=False)
    w[spots] = np.arange(1, 191)
    ids = np.arange(n)
    A = coo_matrix((np.r_[-w, -w, w, w, 512+ids*0],
                    (np.r_[a, b, a, b, ids], np.r_[b, a, a, b, ids])),
                   shape=(n, n), dtype=np.int64).tocsr()
    A.sort_indices()
    assert A.has_canonical_format and (A != A.T).nnz == 0
    assert np.diff(A.indptr).max() == 5 and abs(A).sum(axis=1).max() <= 2048
    assert np.all(A.sum(axis=1) == 512)
    assert np.array_equal(np.unique(w), np.arange(1, 191))
    return A


def sources(y, x, k, rng):
    i, j = np.indices((y, x))
    u = rng.integers(-350, 351, (y, x)) + 295 + 185*((i//5 + j//6)%2)
    v = rng.integers(-605, 606, (y, x)) + 113*(-1)**(i+j) - 104
    S = np.column_stack((u.ravel(), v.ravel()))
    S[rng.choice(y*x, 2, replace=False)] = np.eye(2, dtype=np.int64)
    M = 2**39 - int(rng.integers(717, 2**31))
    p, r = k*M + 1, (k+1)*M + 1
    B = S @ np.array([[p, r], [k, k+1]], dtype=np.int64)
    D = np.array([[k+1, -k], [-r, p]], dtype=np.int64)
    assert np.array_equal(B.astype(object) @ D.T, S)
    assert np.max(np.abs(B)) <= 2**52
    return B, D


def histories(D, variant, rng):
    C = np.zeros((4, 1024, 2), dtype=np.complex128)
    theta = 2*np.arctan(H*np.sqrt(512)/2)
    # Each pair is a direction and the nominal exponent of its larger entry.
    # Direction 2 or 3 perturbs the exact pair 0 or 1 by one ulp.
    schedules = [
        [(0, 0)]*8,
        [(1, 0)]*8,
        [(1, -78), (0, -56), (3, -31), (1, -10),
         (2, -20), (0, 3), (1, 74), (1, 69)],
        [(0, -76), (1, -16), (3, -28), (2, 0),
         (1, 44), (0, 13), (3, 20), (0, -7)],
    ]
    for q, _ in enumerate(ORDERS):
        skip = [21, 93, 7, 55][q] + 6*variant
        phase = rng.uniform(-np.pi, np.pi)
        for t in range(skip, 1024):
            mode, lev = schedules[q][t//128]
            coef = D[mode%2]
            a = (t-skip+0.5)*theta + phase
            if q >= 2:
                a += 0.00018*(t-skip)**2
            # Quantization makes a shared scalar multiply exact even for D[1].
            bits = 52 - int(max(abs(coef))).bit_length()
            scale = lev - 52
            def part(z):
                f = int(np.rint(z*(2**bits-1)))
                # Avoid tiny nonzero components in the low-amplitude blocks.
                if lev < -48:
                    f = int(np.rint(z*255)) * (1 << (bits-8))
                return np.ldexp(coef*f, scale)
            c = part(np.cos(a)).astype(np.complex128)
            if q == 3:
                c.imag = part(np.sin(a))
            if mode >= 2:
                j = (t//3)%2
                if c[j].real:
                    c[j] = complex(np.nextafter(c[j].real, (-1)**t*np.inf),
                                   c[j].imag)
            C[q, t] = c
    for values in (C.real, C.imag, np.abs(C)):
        z = np.abs(values[values != 0])
        assert np.isfinite(z).all() and z.min() >= 2**-95 and z.max() <= 2**95
    assert np.all(C[:, :7] == 0) and np.all(C[:3].imag == 0) and C[3].imag.any()
    return C


def main():
    paths = [HERE/'gen.py']
    for variant, (name, y, x, k) in enumerate([('a', 17, 31, 5), ('b', 23, 45, 7)]):
        rng = np.random.default_rng(np.random.SeedSequence([ROOT, variant]))
        A = grid(y, x, rng)
        B, D = sources(y, x, k, rng)
        C = histories(D, variant, rng)
        path = HERE/(name+'.npz')
        np.savez(path, data=A.data, indices=A.indices, indptr=A.indptr,
                 shape=np.array(A.shape, dtype=np.int64), B=B, C=C)
        paths.append(path)
    (HERE/'SHA256SUMS').write_text(''.join(sha256(p.read_bytes()).hexdigest()
                                           +'  '+p.name+'\n' for p in paths))


if __name__ == '__main__':
    main()
