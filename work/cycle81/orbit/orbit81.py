"""Checked grouped real-pole orbit. Read ORBIT.md for the guaranteed quantities."""
import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from time import process_time_ns as clock
from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import splu


@lru_cache(maxsize=1)
def prepare():
    """Compile once before timing to exclude compiler startup."""
    src = Path(__file__).with_suffix(".c").resolve()
    with tempfile.TemporaryDirectory(prefix="orbit81-", dir=src.parent) as tmp:
        path = str(Path(tmp)/"orbit81.so")
        link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        subprocess.run(["cc", "-O3", "-std=c11", "-ffp-contract=off",
                        "-fno-fast-math", "-fPIC", link, str(src), "-o", path, "-lm"],
                       check=True)
        lib = ct.CDLL(path)
    i, d, p = ct.c_int, ct.c_double, ct.c_void_p
    lib.validate.argtypes = [i,i,i,d]+[p]*5
    lib.step.argtypes = [i,i,i,d,d,d,d]+[p]*10
    lib.validate.restype = lib.step.restype = i
    return lib


def _check(status):
    if status == -1:
        raise ArithmeticError("require round to nearest and gradual underflow")
    if status == -2:
        raise ValueError("invalid integer CSR, width > 5 or row norm exceeds upper")
    if status == -3:
        raise ValueError("require finite nonzero B of moderate norm")
    if status:
        raise ArithmeticError("oversized, nonfinite or inconsistent numerical data")


def fit(A, b, poles, l=1, upper=2**28, *, budget=7.5e-10):
    """Return grouped real-pole wave columns and absolute energy error bounds.

    A is an immutable symmetric CSR, A>=l I, integer entries, <=5 per row,
    max absolute row sum <=upper. Require a single binary64 load b.
    Set budget to 0 to always refine or math.inf to disable refinement.
    Only .err and the first-column norm interval [.low,.high] certify accuracy.
    """
    return _fit(A,b,poles,l,upper,budget,1)[0]


def fit_pair(A, B, poles, l=1, upper=2**28, *, budget=7.5e-10):
    """Two checked orbits for a binary64 load matrix of shape (n,2).

    Return a tuple. Both .stats attributes point to the same combined
    dictionary, including each factorization only once. The column errors
    and first-column norm intervals are independent.
    """
    return _fit(A,B,poles,l,upper,budget,2)


def _fit(A,b,poles,l,upper,budget,nrhs):
    start = clock()
    lib = prepare()
    l, upper, budget = map(float, (l, upper, budget))
    if not (1 <= l <= upper <= 2**28 and budget >= 0):
        raise ValueError("invalid l, upper or budget")
    if np.ma.isMaskedArray(b) or np.ma.isMaskedArray(poles):
        raise ValueError("expected unmasked arrays")
    poles = np.asarray(poles)
    if poles.dtype != np.float64 or poles.ndim != 1 or not 1 <= len(poles) <= 512:
        raise ValueError("expected 1..512 binary64 poles")
    M = len(poles)
    hmin, hmax = float(poles.min()), float(poles.max())
    if not (2.**-14 <= hmin <= hmax <= 2.**-3 and hmax <= 64*hmin):
        raise ValueError("halfsteps or ratio out of range")
    group = np.r_[0,1+np.flatnonzero(poles[1:] != poles[:-1]),M].tolist()
    if len(set(poles.tolist())) != len(group)-1:
        raise ValueError("equal poles must be consecutive")
    scale = math.sqrt(float(poles.sum())) * max(1/math.sqrt(hmin),math.sqrt(hmax)/poles[0])
    rate = budget/(M*scale)
    n = int(A.shape[0])
    if not (getattr(A, "format", None) == "csr" and A.shape == (n,n)
            and A.dtype == np.float64 and 1 <= n <= 8192
            and A.indptr.dtype == A.indices.dtype == np.int32
            and A.indptr.shape == (n+1,) and A.data.ndim == A.indices.ndim == 1
            and 0 < A.nnz <= 5*n and min(len(A.data),len(A.indices)) >= A.nnz):
        raise ValueError("require real binary64 square CSR with int32 indices, 1 <= n <= 8192")
    b = np.asarray(b)
    if b.dtype != np.float64 or (b.shape != (n,nrhs) and not (nrhs==1 and b.shape==(n,))):
        raise ValueError(f"require {nrhs} real binary64 column(s)")
    b = np.require(b.reshape(n,nrhs), requirements=("F","A"))
    ptr, ix, a = (np.require(x, requirements=("C","A")) for x in (A.indptr,A.indices,A.data))
    w = np.zeros((n,nrhs,6), order='F')
    w[:,:,4] = b
    r, rhs = w[:,:,0],w[:,:,1]
    u, v = (np.empty((n,M,nrhs), order='F') for _ in range(2))
    err = np.empty((M,nrhs),order='F')
    s = np.zeros((nrhs,18))
    args = []
    for k in range(nrhs):
        _check(lib.validate(n,A.nnz,s.shape[1],upper,ptr.ctypes.data,ix.ctypes.data,
                            a.ctypes.data,b[:,k].ctypes.data,s[k].ctypes.data))
        args.append(tuple(x.ctypes.data for x in
                          (ptr,ix,a,w[:,k,0],u[:,:,k],v[:,:,k],err[:,k],s[k])))
    solve_ns = correction_ns = ncorrect = nnz = peak_nnz = release_ns = 0
    solve_calls = correct_calls = 0
    corrected = [0]*nrhs
    stride = n*nrhs
    step = lib.step
    ts = clock()
    H = A.tocsc(copy=True)
    H.sum_duplicates()
    H.eliminate_zeros()
    H.sort_indices()
    coeff = H.data.copy()
    diagonal = np.flatnonzero(H.indices==np.repeat(np.arange(n),np.diff(H.indptr)))
    if len(diagonal) != n:
        raise ValueError("missing diagonal")
    hbytes = sum(x.nbytes for x in (H.indptr,H.indices,H.data,coeff,diagonal))
    factor_ns = clock()-ts
    for first, last in zip(group,group[1:]):
        h = float(poles[first])
        ts = clock()
        np.multiply(coeff,h*h,out=H.data)
        H.data[diagonal] += 1.
        lu = splu(H, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                  options={"SymmetricMode": True})
        nnz += int(lu.nnz)
        peak_nnz = max(peak_nnz,int(lu.nnz))
        solve = lu.solve
        factor_ns += clock()-ts
        for j in range(first,last):
            nxt = float(poles[last]) if j+1==last and last<M else h
            ts = clock()
            x = np.require(solve(rhs if j else b), requirements=("F","A"))
            solve_ns += clock()-ts
            solve_calls += 1
            xp = x.ctypes.data
            need = 0
            for k in range(nrhs):
                status = step(n,j,stride,h,nxt,upper,rate,*args[k],xp+8*n*k,None)
                if status == 1:
                    need |= 1<<k
                    corrected[k] += 1
                else:
                    _check(status)
            if need:
                ts = clock()
                z = np.require(solve(r if need==3 or nrhs==1 else r[:,need-1]), requirements=("F","A"))
                delta = clock()-ts
                solve_ns += delta
                solve_calls += 1
                correction_ns += delta
                correct_calls += 1
                zp = z.ctypes.data
                for k in range(nrhs):
                    if need & (1<<k):
                        ncorrect += 1
                        _check(step(n,j,stride,h,nxt,upper,rate,*args[k],xp+8*n*k,zp))
                        zp += 8*n
        ts = clock()
        del solve, lu
        delta = clock()-ts
        release_ns += delta
        factor_ns += delta
    ts = clock()
    del H, coeff, diagonal
    factor_ns += clock()-ts
    mx = s.max(axis=0)
    stats = dict(nfactor=len(group)-1, nsolve=M*nrhs+ncorrect, ncorrect=ncorrect,
                 solve_calls=solve_calls, correction_calls=correct_calls,
                 corrected_by_rhs=tuple(corrected), nrhs=nrhs,
                 factor_ns=factor_ns, release_ns=release_ns, solve_ns=solve_ns,
                 correction_ns=correction_ns, nnz_factor=nnz, peak_nnz_factor=peak_nnz,
                 factor_bytes=12*peak_nnz+40*n+16, csc_bytes=hbytes,
                 orbit_bytes=u.nbytes+v.nbytes+err.nbytes, work_bytes=w.nbytes+32*n*nrhs+s.nbytes,
                 budget=budget, max_trial=float(mx[11]), max_accepted=float(mx[12]),
                 max_step=float(mx[13]), max_output=float(mx[14]), max_z=float(mx[15]),
                 first_residual=float(mx[16]), dot_guard=float(mx[17]))
    stats['peak_bytes'] = sum(stats[k] for k in ('factor_bytes','csc_bytes','orbit_bytes','work_bytes'))
    result = tuple(SimpleNamespace(u=u[:,:,k],v=v[:,:,k],err=err[:,k],
                                   low=float(s[k,0]),high=float(s[k,1]),stats=stats)
                   for k in range(nrhs))
    stats['total_ns'] = clock()-start
    stats['cert_ns'] = stats['total_ns']-factor_ns-solve_ns
    return result
