"""Causal real wave decoder. Every prefix uses ||(err_v,sigma*err_u)||_F
<= rel*||P||_F + floor. Assumptions and proof in DECODE.md.
"""
import ctypes as ct
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent


def _build(*extra):
    flag = '-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='decode86-') as tmp:
        path = str(Path(tmp)/'decode86.so')
        subprocess.run(['cc','-std=c11','-O3','-fno-fast-math','-ffp-contract=off',
                        *extra,'-fPIC',flag,str(HERE/'decode86.c'),'-o',path,'-lm'],check=True)
        lib = ct.CDLL(path)
    lib.decode86.argtypes = [ct.c_int]*2+[ct.c_double]*3+[ct.c_void_p]*3
    lib.decode86.restype = ct.c_int
    return lib


@lru_cache(maxsize=1)
def prepare():
    """Compile and load once. Repeated calls are cached."""
    return _build()


@lru_cache(maxsize=128)
def _numbers(N,sigma):
    t = Fraction(sigma) / 64
    r = (1-t)/(1+t)
    negb = r*r-1
    w = Fraction(1,2)/Fraction(sigma)
    rel = (12+3*min(N,max(t,1/t)/2)) / 2**53
    return float(r),float(negb),float(w),float(rel),2.**-1022


def _checked(N,sigma):
    if (not isinstance(N,(int,np.integer)) or isinstance(N,bool)
            or not 1<=N<=1536):
        raise ValueError('expected 1 <= N <= 1536')
    if not (type(sigma) in (float,int) or isinstance(sigma,(np.integer,np.float64))):
        raise TypeError('expected a real binary64 sigma or a small integer')
    if not 1<=sigma<=16384:
        raise ValueError('expected 1 <= sigma <= 16384')
    return _numbers(int(N),float(sigma))


def coeff(N,sigma):
    """Prefix error coefficients valid before evaluation. See module docstring."""
    *_,rel,floor = _checked(N,sigma)
    return SimpleNamespace(rel=rel,floor=floor)


def solve(P,sigma):
    """Decode real binary64 P (n,N), with h=1/64, from zero initial data.
    Returned arrays are read-only. The result and its stats include the charge.
    """
    wall = perf_counter_ns()
    cpu = process_time_ns()
    if np.ma.isMaskedArray(P):
        raise TypeError('masked P unsupported')
    P = np.asarray(P)
    if P.dtype!=np.float64 or P.ndim!=2 or not 1<=P.shape[0]<=8192:
        raise ValueError('expected binary64 P of shape (n,N) with 1 <= n <= 8192')
    n,N = P.shape
    r,negb,w,rel,floor = _checked(N,sigma)
    P = np.require(P,requirements=['C','A'])
    kernel = prepare().decode86
    u,v = np.empty_like(P),np.empty_like(P)
    start = process_time_ns()
    code = kernel(n,N,r,negb,w,P.ctypes.data,u.ctypes.data,v.ctypes.data)
    kernel_ns = process_time_ns()-start
    if code==1:
        raise ArithmeticError('requires round-to-nearest and gradual underflow')
    if code:
        raise ValueError('requires finite P with abs(P) <= 2^200')
    u.flags.writeable = v.flags.writeable = False
    stats = dict(kernel_ns=kernel_ns,rel=rel,floor=floor,nupdates=n*N,
                 retained_bytes=u.nbytes+v.nbytes,peak_bytes=P.nbytes+u.nbytes+v.nbytes)
    stats['total_ns'] = process_time_ns()-cpu
    stats['other_ns'] = stats['total_ns']-kernel_ns
    stats['wall_ns'] = perf_counter_ns()-wall
    return SimpleNamespace(u=u,v=v,stats=stats,rel=rel,floor=floor)
