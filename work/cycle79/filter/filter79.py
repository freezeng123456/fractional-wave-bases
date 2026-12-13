"""Checked scalar interpolation of nonuniform midpoint wave histories.

Use prepare() before timing. fit(halfsteps,h,M) returns a reusable plan.
plan.evaluate(c).coef is a real (M,N) polynomial coefficient array.
plan.bound and plan.serial_bound are filter-error upper bounds in the
weighted-prefix norm defined in FILTER.md. No spatial or aliasing charge.
"""
import ctypes as ct
from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import process_time_ns as clock
from typing import NamedTuple

import numpy as np
_HERE = Path(__file__).resolve().parent
_DEPS = str(_HERE.parents[1]/"cycle63"/"deps")
if _DEPS not in sys.path:
    sys.path.insert(0,_DEPS)
from flint import arb, ctx

_Q=1<<61


@lru_cache(maxsize=1)
def prepare():
    """Build and load once. C11, binary64, __int128, FP contraction disabled."""
    with tempfile.TemporaryDirectory(prefix="filter79-", dir=_HERE) as tmp:
        link="-dynamiclib" if sys.platform=="darwin" else "-shared"
        path=str(Path(tmp)/"filter79.so")
        subprocess.run(["cc","-std=c11","-O3","-fno-fast-math","-ffp-contract=off",
                        "-fPIC",link,str(_HERE/"filter79.c"),"-lm","-o",path],
                       env=dict(os.environ, TMPDIR=tmp), check=True)
        lib=ct.CDLL(path)
    i,p=ct.c_int,ct.c_void_p
    lib.f79_environment.argtypes=[]
    lib.f79_environment.restype=i
    lib.f79_setup.argtypes=[i,i]+[p]*6
    lib.f79_query.argtypes=[i]*4+[p]*7
    lib.f79_setup.restype=lib.f79_query.restype=None
    return lib


def _roots(M):
    """Nearest Q61 integers for the upper half-circle, verified by Arb."""
    tab=np.empty((M//2+1,2),np.int64)
    old_prec=ctx.prec
    try:
        ctx.prec=160
        for k in range(len(tab)):
            sine,cosine=(arb(2*k)/M).sin_cos_pi()
            for j,v in enumerate((cosine,sine)):
                ball=(v*_Q+0.5).floor()
                x=ball.unique_fmpz()
                if x is None or abs(int(x))>_Q:
                    raise ArithmeticError("root not certified in Q61")
                tab[k,j]=int(x)
    finally:
        ctx.prec=old_prec
    return tab


def _schedule(steps,h,M,odd):
    """Nearest Q61 beta, upper bounds on the weighted gain and both errors."""
    # h and every h_j are exact integer multiples of 2**-64 on this domain.
    ref=int(h*2.**64)
    beta=np.empty(len(steps),np.int64)
    mass=acc=0
    for j,v in enumerate(steps):
        a=int(float(v)*2.**64)
        beta[j]=((a-ref)*_Q+(a+ref)//2)//(a+ref)
        acc+=((ref<<128)+a*a-1)//(a*a)
        mass+=a*acc
    p=5**M
    q=3**M
    # mass/2**128 covers sum_t tau_t sum_{j<=t} h / (tau_j h_j).
    # Integer square root plus one encloses the gain in units of 2**-32.
    z=1+math.isqrt((mass*(p+q))//((p-q)<<64))
    N=len(steps)
    scan=2*(N-1).bit_length()
    radix=(M//odd).bit_length()-1
    core=0 if odd==1 else (1+math.isqrt(odd))*((odd-1).bit_length()+7)
    count=(108*N+255)//256+16+8*radix+core
    def upper(k):
        return math.nextafter(float(k*z)*2.**-85,math.inf)
    return beta,upper(count+scan),upper(count+N-1),z*2.**-32


def _perm(M,odd):
    # Decimation in time. Consecutive odd cores are grouped by the
    # reversed radix-2 low bits of their source indices.
    L=M//odd
    rev=[0]
    while len(rev)<L:
        rev=[2*i+j for j in (0,1) for i in rev]
    return np.array([j+L*i for j in rev for i in range(odd)],np.int32)


class Result(NamedTuple):
    coef: np.ndarray
    bound: float
    stats: dict


class _Plan:
    def __init__(self,steps,h,M):
        start=clock()
        lib=self._lib=prepare()
        if not lib.f79_environment():
            raise ArithmeticError("require round-to-nearest binary64, gradual underflow")
        v=np.asarray(steps)
        N=v.size
        if (v.shape not in ((N,), (N,1)) or v.dtype!=np.float64 or not 1<=N<=256
                or np.asarray(h).shape!=() or np.asarray(h).dtype!=np.float64):
            raise ValueError("require binary64 halfsteps and reference, 1..256 steps")
        h=float(h)
        steps=np.require(v.reshape(N),requirements=["C","A"])
        if (not 2.**-12<=h<=2.**-3 or not np.all((steps>=max(2.**-12,h*0.25))&
                                                (steps<=min(2.**-3,h*4)))):
            raise ValueError("halfstep out of range or ratio to h exceeds 4")
        if int(M)!=M or not 2<=M<=512 or M%2:
            raise ValueError("M must be even, 2..512")
        self.N=N
        self.M=M=int(M)
        self._odd=odd=M//(M&-M)
        self._perm=_perm(M,odd)
        before=clock()
        roots=_roots(M)
        root_ns=clock()-before
        before=clock()
        beta,self.bound,self.serial_bound,self.gain=_schedule(steps,h,M,odd)
        cert_ns=clock()-before
        before=clock()
        self._P=np.empty((N,M//2+1),np.complex128)
        self._W=np.empty_like(self._P)
        self._tw=np.empty(M,np.complex128)
        arrays=(self._P,self._W,self._tw,self._perm)
        self._ptr=tuple(a.ctypes.data for a in arrays)
        lib.f79_setup(N,M,roots.ctypes.data,beta.ctypes.data,steps.ctypes.data,
                      *self._ptr[:3])
        for a in arrays:
            a.flags.writeable=False
        table_ns=clock()-before
        retained=sum(a.nbytes for a in arrays)
        work=roots.nbytes+beta.nbytes+steps.nbytes+257*16
        stats=self.stats=dict(root_ns=root_ns, cert_ns=cert_ns, table_ns=table_ns,
                              retained_bytes=retained, work_bytes=work,
                              peak_bytes=retained+work, odd=odd, gain=self.gain)
        stats["total_ns"]=clock()-start

    def evaluate(self,c,serial=False):
        start=clock()
        if not self._lib.f79_environment():
            raise ArithmeticError("require round-to-nearest binary64, gradual underflow")
        N,M=self.N,self.M
        v=np.asarray(c)
        if v.shape not in ((N,),(N,1)) or v.dtype!=np.float64:
            raise ValueError("expected a real binary64 load of length N")
        v=np.require(v.reshape(N),requirements=["C","A"])
        mag=np.abs(v)
        if not np.all(((mag>=2.**-100)|(mag==0.))&(mag<=2.**100)):
            raise ValueError("nonzero loads must have magnitude in [2**-100, 2**100]")
        tmp=np.empty_like(self._P)
        coef=np.empty((M,N),order="F")
        serial=bool(serial)
        before=clock()
        self._lib.f79_query(N,M,self._odd,int(serial),v.ctypes.data,*self._ptr,
                            tmp.ctypes.data,coef.ctypes.data)
        kernel_ns=clock()-before
        work=tmp.nbytes+v.nbytes+mag.nbytes+16*(512+256)
        stats=dict(kernel_ns=kernel_ns, serial=serial, work_bytes=work,
                   output_bytes=coef.nbytes,
                   peak_bytes=self.stats["retained_bytes"]+work+coef.nbytes)
        stats["total_ns"]=clock()-start
        return Result(coef,self.serial_bound if serial else self.bound,stats)


def fit(steps,h,M):
    """Create a plan. steps are h_t, not tau_t=2 h_t. Keep the plan intact."""
    return _Plan(steps,h,M)
