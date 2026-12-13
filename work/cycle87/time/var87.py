"""Variable midpoint halfsteps 2^-14 through 1/64. See VAR.md."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess, sys, tempfile
from time import process_time_ns as clock
from types import SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent

@lru_cache(maxsize=1)
def prepare():
    """Compile once, outside repeated solver measurements."""
    flag='-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='var87-') as tmp:
        target=str(Path(tmp)/'var87.so')
        subprocess.run(['cc','-std=c11','-O3','-fno-fast-math','-ffp-contract=off',
                        '-fPIC',flag,str(HERE/'var87.c'),'-o',target,'-lm'],check=True)
        lib=ct.CDLL(target)
    lib.rotate87.argtypes=[ct.c_int]*3+[ct.c_void_p]*5+[ct.POINTER(ct.c_int)]
    lib.rotate87.restype=ct.c_int
    return lib

def _input(x):
    if np.ma.isMaskedArray(x):
        raise ValueError('masked arrays unsupported')
    x=np.asarray(x)
    if x.dtype!=np.float64:
        raise ValueError('binary64 inputs required')
    return np.require(x,requirements=['C','A'])

def solve(h,omega,c):
    """Return .u,.v (r,K,N) and .stats. Caller certifies true frequencies
    1 <= w <= 32768, |omega[:,0]+omega[:,1]-w| <= 2^-96 w in real arithmetic.
    Accept binary64 halfsteps in [2^-14, 1/64]. See VAR.md for the prefix bound.
    """
    t0=clock()
    kernel=prepare().rotate87
    h,omega,c=map(_input,(h,omega,c))
    if not (h.ndim==1 and 1<=h.size<=768 and omega.ndim==2 and
            omega.shape[1]==2 and 1<=len(omega)<=513 and c.ndim==2 and
            c.shape[1]==h.size and len(c) in (2,4)):
        raise ValueError('expected h (N,), omega (K,2), c (r,N), '
                         '1<=N<=768, 1<=K<=513, r in {2,4}')
    n,k,r=h.size,len(omega),len(c)
    u=np.empty((r,k,n))
    v=np.empty_like(u)
    distinct=ct.c_int()
    t=clock()
    code=kernel(n,k,r,*(a.ctypes.data for a in (h,omega,c,u,v)),ct.byref(distinct))
    dt=clock()-t
    if code==1:
        raise ArithmeticError('requires round-to-nearest and gradual underflow')
    if code:
        raise ValueError('invalid '+{2:'halfstep',3:'forcing',4:'frequency',5:'shape'}[code])
    if not (np.isfinite(u).all() and np.isfinite(v).all()):
        raise ArithmeticError('nonfinite modal response')
    u.flags.writeable=v.flags.writeable=False
    retained=u.nbytes+v.nbytes
    # Stack arrays (upper bound for scalar and SIMD) die before the finite check.
    stack=2*(2048+2*768)+64*768
    stats=dict(kernel_ns=dt,retained_bytes=retained,nrotations=k*n,
               nunique_h=distinct.value,ncoefficients=k*distinct.value,
               nupdates=k*n*r,cache_bytes=stack,
               peak_bytes=retained+max(u.size,stack)+h.nbytes+omega.nbytes+c.nbytes)
    stats['total_ns']=clock()-t0
    stats['other_ns']=stats['total_ns']-dt
    return SimpleNamespace(u=u,v=v,stats=stats)
