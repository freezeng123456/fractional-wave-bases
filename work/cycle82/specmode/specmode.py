"""Physical-coordinate spectral baseline. See SPECMODE.md for the contract."""
import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path
import subprocess, sys, tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
ABS_FLOOR=2.**-1000

@lru_cache(maxsize=1)
def prepare():
    flag='-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='specmode82-') as tmp:
        target=str(Path(tmp)/'specmode.so')
        subprocess.run(['cc','-O3','-std=c11','-fno-fast-math','-fno-math-errno',
                        '-ffp-contract=off','-fPIC',flag,str(HERE/'specmode.c'),
                        '-o',target,'-lm'],check=True)
        lib=ct.CDLL(target)
    lib.specmode82.argtypes=[ct.c_int]*2+[ct.c_void_p]*5
    lib.specmode82.restype=ct.c_int
    return lib

def _array(x):
    if np.ma.isMaskedArray(x):
        raise ValueError('masked arrays unsupported')
    x=np.asarray(x)
    if x.dtype!=np.float64:
        raise ValueError('binary64 inputs required')
    return np.require(x,requirements=['F','A'])

def solve(f,h,lam):
    """Return u,v F-order (n,N) arrays. Inputs f and h taken as exact.
    Caller certifies |lam-L| <= 8*2^-53 L for true stiffness eigenvalues L.
    """
    kernel=prepare().specmode82
    f,h,lam=map(_array,(f,h,lam))
    if not (h.ndim==lam.ndim==1 and 1<=h.size<=128 and 1<=lam.size<=8192
            and f.shape==(lam.size,h.size)):
        raise ValueError('expected f(n,N), h(N,), lam(n,), 1<=N<=128, 1<=n<=8192')
    u=np.empty_like(f,order='F')
    v=np.empty_like(u,order='F')
    code=kernel(lam.size,h.size,*(a.ctypes.data for a in (f,h,lam,u,v)))
    if code==1:
        raise ArithmeticError('requires nearest-even and gradual underflow')
    if code:
        raise ValueError('invalid '+{2:'halfstep',3:'eigenvalue',4:'forcing'}[code])
    return u,v

def bound(h):
    """Each prefix error norm <= bound(h)*exact history norm + ABS_FLOOR.
    Time weights h or 2*h and physical energy L*u**2 + v**2.
    """
    h=_array(h)
    if h.ndim!=1 or not 1<=h.size<=128 or not np.all((h>=2.**-14)&(h<=.125)):
        raise ValueError('invalid halfsteps')
    return 2.**-45*math.sqrt(sum(map(float,h))*sum(1./float(x) for x in h))
