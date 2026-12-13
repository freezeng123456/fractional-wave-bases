"""Checked two-source real convolution. See FFT.md for the binary64 contract."""
from functools import lru_cache
import ctypes
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from time import process_time_ns as clock, perf_counter_ns as wall

import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'cycle63'/'deps'))
from flint import arb, ctx

U = 2.**-53
FLOOR = 2.**-460

@lru_cache(None)
def prepare():
    """Compile once. prepare().compile_wall_ns reports wall time."""
    t = wall()
    link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='fft85-') as tmp:
        target = str(Path(tmp)/'fft85.so')
        subprocess.run(['cc','-O3','-std=c11','-fno-fast-math','-ffp-contract=off',
                        '-fPIC',link,str(HERE/'fft85.c'),'-lm','-o',target], check=True)
        lib = ctypes.CDLL(target)
    I, P = ctypes.c_int, ctypes.c_void_p
    lib.fft85_fit.argtypes = [I,I,P,P,P,P]
    lib.fft85_fit.restype = I
    lib.fft85_apply.argtypes = [I,I,P,P,P,P,P]
    lib.fft85_apply.restype = I
    lib.compile_wall_ns = wall()-t
    return lib


def _depth(N):
    if not isinstance(N,(int,np.integer)) or not 128<=N<=4096 or N&(N-1):
        raise ValueError('length must be a power of two in [128,4096]')
    return int(N).bit_length()


def _up2(a,shape):
    if np.ma.isMaskedArray(a) or np.iscomplexobj(a):
        raise ValueError('unmasked real norms required')
    a=np.asarray(a,dtype=np.float64)
    if a.shape!=shape or not np.all((a>=0.) & (a<=2.**240)):
        raise ValueError('invalid finite nonnegative upper bounds')
    return a


def coefficients(N,ynorm):
    """Given componentwise Frobenius upper norms [field,source]. Add FLOOR."""
    d=_depth(N)
    return ((3*d+1.1+8.13*((d-1)//2))*U*math.sqrt(N))*_up2(ynorm,(2,2))


@lru_cache(None)
def _twiddles(N):
    """All radix-4 stages in the vector kernel's order, smallest leaves excluded."""
    _depth(N)
    eighth=N//4
    root=np.empty((eighth+1,2))
    old=ctx.prec
    try:
        ctx.prec=128
        for j in range(eighth+1):
            s,c=(arb(j)/N).sin_cos_pi()
            a,b=float(c),-float(s)
            if not (abs(c-a)<2.**-54 and abs(s+b)<2.**-54):
                raise ArithmeticError('twiddle enclosure')
            root[j]=a,b
    finally:
        ctx.prec=old
    quarter=np.concatenate((root,-root[-2::-1,::-1]))
    first=quarter[:-1]
    table=np.concatenate((first, first[:,::-1]*[1.,-1.], -first))
    stages=[]
    width=N
    while width>2:
        m=width//4
        idx=(np.arange(2*m)[:,None]*np.arange(1,4))*(N//width)
        stages.append(table[idx].reshape(m,2,3,2).transpose(0,2,3,1))
        width=m
    w=np.ascontiguousarray(np.concatenate(stages))
    w.flags.writeable=False
    return w


def _input(a):
    if np.ma.isMaskedArray(a):
        raise ValueError('masked inputs unsupported')
    a=np.asarray(a)
    if a.dtype!=np.float64:
        raise ValueError('real binary64 inputs required')
    return np.require(a, requirements=('C','A'))


def _checked(rc):
    if rc==-1:
        raise ArithmeticError('require nearest-even, gradual underflow and supported sizes')
    if rc:
        raise ValueError('require finite components of magnitude at most 2^200')


class Plan:
    floor = FLOOR

    def __init__(self,Y):
        start=clock()
        Y=_input(Y)
        if Y.ndim!=4 or Y.shape[1:3]!=(2,2) or not 1<=Y.shape[0]<=8192:
            raise ValueError('Y must have shape (n,2,2,N), 1<=n<=8192')
        n,_,_,N=Y.shape
        d=_depth(N)
        self.n,self.N=n,N
        lib=prepare()
        self._apply=lib.fft85_apply
        t0=clock()
        self._w=w=_twiddles(N)
        t1=clock()
        self._bank=bank=np.empty(((n+1)//2,2,2,N,2,2))
        self.ynorm=yn=np.empty((2,2))
        _checked(lib.fft85_fit(n,N,w.ctypes.data,Y.ctypes.data,bank.ctypes.data,yn.ctypes.data))
        self.coeff=coefficients(N,yn)
        a=(d-.99+2.71*((d-1)//2))*U*math.sqrt(2*N)
        self.spectral_err=a*yn+2.**-900
        for arr in (yn,bank,self.coeff,self.spectral_err):
            arr.flags.writeable=False
        retained=w.nbytes+bank.nbytes+96
        work=3*N*32
        output=2*n*N*8
        self.stats=dict(n=n,N=N,setup_ns=clock()-start,twiddle_ns=t1-t0,
                        compile_wall_ns=lib.compile_wall_ns,retained_bytes=retained,
                        peak_bytes=max(retained+Y.nbytes,retained+work+output+16*N,
                                       Y.nbytes+512*N),work_bytes=work,output_bytes=output)

    def apply(self,C):
        """Return (n,2,N) binary64 for source coefficients (2,N)."""
        C=_input(C)
        if C.shape!=(2,self.N):
            raise ValueError('C must have shape (2,N)')
        out=np.empty((self.n,2,self.N))
        work=np.empty((3,self.N,2,2))
        _checked(self._apply(self.n,self.N,self._w.ctypes.data,self._bank.ctypes.data,
                             C.ctypes.data,work.ctypes.data,out.ctypes.data))
        return out

    def err(self,fnorms):
        """Absolute per-field bound using true upper norms of the two input rows."""
        b=_up2(fnorms,(2,))
        return (1.+2.**-40)*(self.coeff[:,0]*b[0]+self.coeff[:,1]*b[1]+self.floor)


def fit(Y):
    """Y axis order [site,field,source,time]."""
    return Plan(Y)
