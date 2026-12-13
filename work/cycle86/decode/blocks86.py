"""Optional logarithmic-depth affine scan. See BLOCKS.md."""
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
import decode86

HERE=Path(__file__).resolve().parent


def _build(*extra):
    flag = '-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='blocks86-') as tmp:
        path = str(Path(tmp)/'blocks86.so')
        subprocess.run(['cc','-std=c11','-O3','-fno-fast-math','-ffp-contract=off',
                        *extra,'-fPIC',flag,str(HERE/'blocks86.c'),'-o',path,'-lm'],check=True)
        lib = ct.CDLL(path)
    lib.blocks86.argtypes = [ct.c_int]*2+[ct.c_double]*3+[ct.c_void_p]*4
    lib.blocks86.restype = ct.c_int
    return lib


@lru_cache(maxsize=1)
def prepare():
    return _build()


@lru_cache(maxsize=128)
def _table(sigma):
    t = Fraction(sigma)/64
    r = (1-t)/(1+t)
    nb = r*r-1
    A = np.array([float(nb*r**j) for j in range(15,-1,-1)] +
                 [float(r**(16<<k)) for k in range(6)])
    A.flags.writeable = False
    return A


def coeff(N,sigma):
    decode86._checked(N,sigma)
    return SimpleNamespace(rel=112.*2.**-53,floor=2.**-1022)


def solve(P,sigma):
    """Same contract as decode86.solve, using the separate blocks86.coeff."""
    wall = perf_counter_ns()
    cpu = process_time_ns()
    if np.ma.isMaskedArray(P):
        raise TypeError('masked P unsupported')
    P = np.asarray(P)
    if P.dtype!=np.float64 or P.ndim!=2 or not 1<=P.shape[0]<=8192:
        raise ValueError('expected binary64 P of shape (n,N) with 1 <= n <= 8192')
    n,N = P.shape
    r,negb,w,_,_ = decode86._checked(N,sigma)
    c = coeff(N,sigma)
    a = _table(float(sigma))
    P = np.require(P,requirements=['C','A'])
    kernel = prepare().blocks86
    u,v = np.empty_like(P),np.empty_like(P)
    start = process_time_ns()
    code = kernel(n,N,r,negb,w,a.ctypes.data,P.ctypes.data,u.ctypes.data,v.ctypes.data)
    kernel_ns = process_time_ns()-start
    if code==1:
        raise ArithmeticError('requires round-to-nearest and gradual underflow')
    if code:
        raise ValueError('requires finite P with abs(P) <= 2^200')
    u.flags.writeable = v.flags.writeable = False
    stats = dict(kernel_ns=kernel_ns,rel=c.rel,floor=c.floor,nupdates=n*N,
                 retained_bytes=u.nbytes+v.nbytes,
                 peak_bytes=P.nbytes+u.nbytes+v.nbytes+a.nbytes+96*8)
    stats['total_ns'] = process_time_ns()-cpu
    stats['other_ns'] = stats['total_ns']-kernel_ns
    stats['wall_ns'] = perf_counter_ns()-wall
    return SimpleNamespace(u=u,v=v,stats=stats,rel=c.rel,floor=c.floor)
