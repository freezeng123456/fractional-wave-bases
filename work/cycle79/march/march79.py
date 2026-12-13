"""Checked real wave march and a common per-history certificate. See MARCH.md.

Call prepare() to compile once before timing. fit(...,cache=False) snapshots
the inputs and does no LU until evaluate(c). check(plan,c,u,v) uses no LU.
The caller guarantees SPD and the stated eigenvalue bounds. The check needs
only SPD. Keep the plan intact and use one evaluate call at a time.
"""
import ctypes
import functools
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from time import process_time_ns as clock
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu


@functools.lru_cache(maxsize=1)
def prepare():
    source = Path(__file__).resolve().with_suffix(".c")
    link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    with tempfile.TemporaryDirectory(prefix="march79-") as tmp:
        target = str(Path(tmp) / "march79.so")
        subprocess.run(["cc", "-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off",
                        "-fPIC", link, str(source), "-o", target, "-lm"], check=True)
        lib = ctypes.CDLL(target)
    arg = np.ctypeslib.ndpointer
    index = arg(np.int32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    vec = arg(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    field = arg(np.float64, ndim=2, flags=("F_CONTIGUOUS", "ALIGNED"))
    I, D = ctypes.c_int, ctypes.c_double
    lib.check79.argtypes = [I, I, index, index, vec, vec, vec, vec, field, field, vec]
    lib.check79.restype = D
    lib.correct79.argtypes = [I, index, index, vec, vec, D, D, vec, vec, vec, vec]
    lib.correct79.restype = None
    return lib


def _vector(x, n, name):
    x = np.asarray(x)
    if x.shape not in ((n,), (n, 1)) or x.dtype != np.float64:
        raise ValueError(f"{name} must be a binary64 vector of length {n}")
    return np.require(x.reshape(n), requirements=["C", "A"])


def _field(x, shape):
    x = np.asarray(x)
    if x.shape != shape or x.dtype != np.float64:
        raise ValueError(f"expected a real binary64 field of shape {shape}")
    return np.require(x, requirements=["F", "A"])


def _stiffness(A):
    n = A.shape[0]
    if (getattr(A, "format", "") != "csr" or A.shape != (n,n) or not 1 <= n <= 8192
            or A.data.dtype.kind not in "iuf" or A.data.dtype.itemsize>8
            or A.indptr.dtype.kind != "i" or A.indices.dtype.kind != "i"
            or A.indptr.shape != (n+1,) or A.data.ndim != 1 or A.indices.ndim != 1):
        raise ValueError("expected a square real CSR of order 1..8192")
    ptr = A.indptr
    nnz = int(ptr[-1])
    if (ptr[0] != 0 or not n <= nnz <= min(n*5,len(A.indices),len(A.data))
            or np.any(ptr<0) or np.any(ptr>nnz) or np.any(np.diff(ptr)<1)
            or np.any(np.diff(ptr)>5) or np.any(A.indices[:nnz]<0)
            or np.any(A.indices[:nnz]>=n)):
        raise ValueError("require valid CSR with one to five stored entries per row")
    a = np.array(A.data[:nnz],dtype=np.float64,copy=True)
    if (not np.all(np.abs(a)<=2.**28) or not np.all(a==np.rint(a))
            or np.any(np.add.reduceat(np.abs(a),ptr[:-1])>2.**28)):
        raise ValueError("require integer entries and absolute row sums <=2**28")
    S = csr_matrix((a, np.array(A.indices[:nnz],dtype=np.int32,copy=True),
                    np.array(ptr,dtype=np.int32,copy=True)),shape=(n,n))
    S.sum_duplicates()
    S.eliminate_zeros()  # symmetric values must imply a symmetric stored pattern
    S.sort_indices()
    if (S!=S.T).nnz or np.any(S.diagonal()<=0.):
        raise ValueError("require symmetric SPD input")
    return S


def check(plan, c, u, v):
    """Upper bound on the relative error against the exact history, every prefix.

    Returns +inf for an invalid numerical candidate or an inconclusive check.
    Structural errors (wrong dtype or shape) raise ValueError. Non-F-order
    inputs incur a layout copy here. The caller may use a plan from fit() or
    any object exposing .A, .B, .h, .l, .upper (then revalidated each call).
    """
    if not isinstance(plan, _Plan):
        plan = fit(plan.A,plan.B,plan.h,plan.l,plan.upper)
    n,N = plan._shape
    z = _vector(c,N,"c")
    U,V = _field(u,(n,N)), _field(v,(n,N))
    return plan._lib.check79(n,N,*plan._csr,plan.B,plan.h,z,U,V,np.empty(n))


class Result(NamedTuple):
    u: np.ndarray
    v: np.ndarray
    bound: float
    stats: dict


def _stats():
    return dict(total_ns=0, factor_ns=0, solve_ns=0, cert_ns=0, correction_ns=0,
                other_ns=0, nfactor=0, nsolve=0, ncheck=0, ncorrection=0, nfailed=0,
                nnz_factor=0, factor_bytes=0, peak_bytes=0, accepted=False)


def _finish(stats,t0):
    stats["total_ns"] = clock()-t0
    stats["other_ns"] = (stats["total_ns"]-stats["factor_ns"]
                         -stats["solve_ns"]-stats["cert_ns"])


class _Plan:
    def __init__(self,A,B,h,l,upper,cache):
        t0 = clock()
        self._lib = prepare()
        stats = self.stats = _stats()
        self.cache = bool(cache)
        self.A = _stiffness(A)
        self.l,self.upper = float(l),float(upper)
        if not 0.<self.l<=self.upper<math.inf:
            raise ValueError("require positive finite spectral bounds")
        n,N = self._shape = self.A.shape[0], len(h)
        if not 1<=N<=256:
            raise ValueError("require 1..256 halfsteps")
        self.h,self.B = _vector(h,N,"h").copy(),_vector(B,n,"B").copy()
        if (not np.all((2.**-20<=self.h)&(self.h<=16.))
                or not np.all(np.abs(self.B)<=2.**40)):
            raise ValueError("require 2**-20 <= h <= 16 and |B| <= 2**40")
        self._csr = self.A.indptr,self.A.indices,self.A.data
        for x in (*self._csr,self.B,self.h):
            x.flags.writeable=False
        self._base_bytes = sum(x.nbytes for x in (*self._csr,self.B,self.h))
        self._closed = False
        self._lu = []
        if self.cache:
            t1 = clock()
            H,d = self._template()
            for step in self.h:
                self._lu.append(self._factor(H,d,float(step),stats))
            del H,d
            stats["factor_ns"] = clock()-t1
        stats["peak_bytes"] = (3*self._base_bytes + 24*n + stats["factor_bytes"])
        stats["retained_bytes"] = self._base_bytes + stats["factor_bytes"]
        stats["accepted"] = True
        _finish(stats,t0)

    def _template(self):
        H = self.A.tocsc()
        d = np.flatnonzero(H.indices==np.repeat(np.arange(H.shape[0]),np.diff(H.indptr)))
        return H,d

    def _factor(self,H,d,t,stats):
        H.data[d] = self.A.data[d]+1./(t*t)  # canonical symmetric pattern
        lu = splu(H,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,
                  options={"SymmetricMode":True})
        stats["nfactor"]+=1
        stats["nnz_factor"]+=lu.nnz
        size = 12*lu.nnz+40*H.shape[0]+16
        stats["factor_bytes"] = ((stats["factor_bytes"]+size) if self.cache
                                 else max(size,stats["factor_bytes"]))
        return lu

    def _march(self,c,U,V,first,stats,correct):
        n,N = self._shape
        u=v=np.zeros(n)
        U[:,:first]=V[:,:first]=0.
        if first==N:
            return
        if correct:
            r=np.empty(n)
        if not self.cache:
            t1=clock()
            H,d=self._template()
            stats["factor_ns"]+=clock()-t1
        for j in range(first,N):
            t,z = float(self.h[j]),float(c[j])
            if self.cache:
                lu=self._lu[j]
            else:
                t1=clock()
                lu=self._factor(H,d,t,stats)
                stats["factor_ns"]+=clock()-t1
            t1=clock()
            p=lu.solve((u+t*v)*(1./(t*t))+z*self.B)
            stats["nsolve"]+=1
            if correct:
                t2=clock()
                self._lib.correct79(n,*self._csr,self.B,t,z,u,v,p,r)
                p+=lu.solve(r)
                stats["nsolve"]+=1
                stats["ncorrection"]+=1
                stats["correction_ns"]+=clock()-t2
            U[:,j]=2.*p-u
            V[:,j]=(2./t)*(p-u)-v
            u,v=U[:,j],V[:,j]
            del p
            stats["solve_ns"]+=clock()-t1
            if not self.cache:
                t1=clock()
                del lu
                stats["factor_ns"]+=clock()-t1
        if not self.cache:
            t1=clock()
            del H,d
            stats["factor_ns"]+=clock()-t1

    def evaluate(self,c):
        """Accept only when stats['accepted']. Failed histories are diagnostic."""
        t0=clock()
        if self._closed:
            raise RuntimeError("plan is closed")
        n,N=self._shape
        stats=_stats()
        c=_vector(c,N,"c")
        U=np.empty((n,N),order="F")
        V=np.empty_like(U)
        bound=math.inf
        stats["factor_bytes"]=self.stats["factor_bytes"]
        if np.all(np.abs(c)<=2.**160):
            first=next((j for j,z in enumerate(c) if z!=0.),N) if np.any(self.B) else N
            for correct in (False,True):
                self._march(c,U,V,first,stats,correct)
                t1=clock()
                bound=check(self,c,U,V)
                stats["cert_ns"]+=clock()-t1
                stats["ncheck"]+=1
                if bound<=1e-6:
                    stats["accepted"]=True
                    break
                stats["nfailed"]+=1
        else:
            stats["nfailed"]=1
            U.fill(0.)
            V.fill(0.)
        stats["peak_bytes"]=(self.stats["retained_bytes"]+U.nbytes+V.nbytes+64*n
                            +(0 if self.cache else self._base_bytes+stats["factor_bytes"]))
        _finish(stats,t0)
        return Result(U,V,bound,stats)

    def close(self):
        """Release factors. Returns additional CPU nanoseconds."""
        t=clock()
        self._closed=True
        self._lu.clear()
        return clock()-t


def fit(A,B,h,l,upper,cache=False):
    return _Plan(A,B,h,l,upper,cache)
