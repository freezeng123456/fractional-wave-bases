"""Build the held-out nonuniform midpoint data. No solver imports."""
import hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

ROOT = Path(__file__).resolve().parent
NX, NY, M = 24, 19, 384
N = NX*NY


def graph():
    entries = [(i, i, 512) for i in range(N)]
    for i in range(N):
        r, c = divmod(i, NX)
        for dc, dr in [(1, 0), (0, 1)]:
            if c+dc == NX or r+dr == NY:
                continue
            j = i+dc+NX*dr
            x, y = 2*c+dc-23, 2*r+dr-18
            rho = 2*(x-y)**2 + 5*(x+y)**2
            if 630 <= rho <= 1150:
                w = 190
            elif 460 <= rho <= 1390:
                w = 1
            elif ((x+3*y+18)//9 - (x-y)//8) % 5 == 1:
                w = 145 + (x*x + 5*y + 17*dr) % 46
            else:
                w = 2 + (11*x + x*y + 7*y + 13*dc) % 21
            entries.extend([(i, i, w), (j, j, w), (i, j, -w), (j, i, -w)])
    row, col, val = np.asarray(entries).T
    a = coo_matrix((val.astype(np.float64), (row, col)), shape=(N, N)).tocsr()
    a.sum_duplicates()
    a.sort_indices()
    return a


def loads():
    y, x = np.divmod(np.arange(N, dtype=np.int64), NX)
    u = np.maximum(20-2*(x-12)**2-(y-8)**2, 0)**2 * 2**43
    d = np.maximum(5-(x-15)**2-(y-7)**2, 0)
    d -= np.maximum(5-(x-9)**2-(y-7)**2, 0)
    return np.column_stack((u, u+d))


def halfsteps():
    rng = np.random.Generator(np.random.PCG64(876509))
    # Use one dyadic alphabet for all three meshes.
    levels = np.ldexp(np.array([16, 17, 19, 21, 47, 90, 189, 411, 881,
                                1795, 3328, 3712, 4032, 4096], float), -18)
    first = np.repeat(levels, 10 + rng.multinomial(M - 10*len(levels),
                                                 np.ones(len(levels))/len(levels)))
    last = np.empty_like(first)
    last[0] = levels[0]
    last[2::2] = rng.choice(levels[1:4], M//2-1)
    last[1::2] = rng.choice(levels[-4:], M//2)
    return np.stack((first, first[::-1], last))


def histories(h):
    c = np.zeros((3, M, 2), dtype=np.complex128)
    k = np.arange(M)
    z = 0.75 + 0.22*np.cos(0.13*k + 0.0009*k*k)
    c[0,:,0] = z
    c[0,:,1] = -z + np.ldexp(np.where(k%3, 1., -1.), -52+(k%4))
    t = 2*np.cumsum(h[1]) - h[1]
    c[1,:,0] = np.exp(2j*np.pi*(0.137 + 0.31*t + 1.21*t*t))
    c[1,:,1] = 0.81*np.exp(2j*np.pi*(0.385 + 2.83*t - 0.27*t*t))
    c[2,57:307,:] = np.ldexp([1., -1.], -95)
    c[2,307:,:] = np.ldexp([1., -1.], 95)
    return c


def check(z):
    assert set(z.files) == {'data','indices','indptr','B','C','h'}
    a = csr_matrix((z['data'],z['indices'],z['indptr']), shape=(N,N))
    assert 400 <= N <= 490 and a.has_canonical_format
    assert a.nnz == N + 2*((NX-1)*NY + NX*(NY-1))
    assert a.dtype == np.float64 and np.array_equal(a.data, np.rint(a.data))
    assert (a-a.T).nnz == 0 and np.all(a.sum(axis=1) == 512)
    assert np.max(abs(a).sum(axis=1)) <= 2048
    i,j = a.nonzero()
    u,v = i[i<j], j[i<j]
    assert np.all(((v-u == 1) & (u//NX == v//NX)) | (v-u == NX))
    w = -np.asarray(a[u,v]).ravel()
    assert w.min() == 1 and w.max() == 190
    assert np.any(np.ptp(w[v-u == 1].reshape(NY,NX-1), axis=0))
    assert np.any(np.ptp(w[v-u == NX].reshape(NY-1,NX), axis=1))
    b, c, h = z['B'], z['C'], z['h']
    assert b.dtype == np.int64 and b.shape == (N,2)
    d = b[:,1]-b[:,0]
    assert 0 < np.max(abs(d)) <= 5 and np.any((b[:,0]==0) & (d!=0))
    assert np.linalg.norm(d) < 1e-14*np.linalg.norm(b[:,0])
    assert np.max(abs(b)) <= 2**52
    assert sum(int(x)*int(y) for x,y in zip(b[:,0],d)) == 0
    assert c.shape == (3,M,2) and c.dtype == np.complex128
    assert not c[[0,2]].imag.any() and c[1].imag.any()
    for p in (c.real, c.imag):
        mag = np.abs(p[p!=0])
        assert np.all((mag>=2.**-100) & (mag<=2.**100))
    rem = abs(c[0].sum(axis=1))
    assert 0 < rem.min() <= rem.max() <= 2.**-49
    assert not c[2,:57].any() and not c[2].sum(axis=1).any()
    assert np.all(c[2,57:307,0] == 2.**-95) and np.all(c[2,307:,0] == 2.**95)
    assert h.shape == (3,M) and h.dtype == np.float64
    assert h.min() == 2.**-14 and h.max() == 2.**-6
    assert 8 <= len(np.unique(h[0])) == len(np.unique(h)) <= 16
    assert np.all(np.diff(h[0]) >= 0) and np.array_equal(h[0],h[1,::-1])
    assert np.max(h[2,::2]) < 1.4*h.min() and np.min(h[2,1::2]) > .8*h.max()
    assert all(np.any(h[2,p:] != h[2,:-p]) for p in range(1,M))


if __name__ == '__main__':
    a, h = graph(), halfsteps()
    target = ROOT/'problem.npz'
    np.savez(target, data=a.data, indices=a.indices, indptr=a.indptr,
             B=loads(), C=histories(h), h=h)
    with np.load(target, allow_pickle=False) as z:
        check(z)
    manifest = ROOT/'SHA256SUMS'
    manifest.write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n'
                        for p in (ROOT/'gen.py', ROOT/'NOTE.md', target)), encoding='ascii')
    print(hashlib.sha256(manifest.read_bytes()).hexdigest())
