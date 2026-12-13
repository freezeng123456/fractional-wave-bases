"""Variable-step real midpoint codec. See CODEC.md for assumptions and proof."""
import ctypes as ct
import math
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace as NS
import subprocess
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
EPS=2.**-53
FLOOR=2.**-1022


def _build(*extra):
    flag='-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='codec87-') as tmp:
        path=str(Path(tmp)/'codec87.so')
        subprocess.run(['cc','-std=c11','-O3','-fno-fast-math','-ffp-contract=off',
                        *extra,'-fPIC',flag,str(HERE/'codec87.c'),'-o',path,'-lm'],check=True)
        lib=ct.CDLL(path)
    I,D,V=ct.c_int,ct.c_double,ct.c_void_p
    lib.factors87.argtypes=[I,V,D,V,V,V,V]
    lib.factors87.restype=I
    lib.encode87.argtypes=lib.decode87.argtypes=[I,I,I,V,V,V,V,V]
    lib.encode87.restype=lib.decode87.restype=I
    lib.amp87.argtypes=[I,V,V,D]
    lib.amp87.restype=D
    return lib


@lru_cache(maxsize=1)
def prepare():
    """Compile and load the CPU kernel once."""
    return _build()


def _check(code):
    if code==1:
        raise ArithmeticError('requires round-to-nearest, gradual underflow')
    if code:
        raise ValueError('requires finite data of magnitude <= 2^200')


def _array(A):
    if np.ma.isMaskedArray(A):
        raise TypeError('masked arrays unsupported')
    X=np.asarray(A)
    if X.dtype!=np.float64 or X.ndim<1 or not 1<=X.shape[-1]<=4096:
        raise ValueError('expected binary64 array of histories on the last axis')
    n=X.size//X.shape[-1]
    if not 1<=n<=8192:
        raise ValueError('expected 1..8192 histories')
    return np.require(X,requirements=['C','A']),n


def _freq(x):
    if not (type(x) in (float,int) or isinstance(x,(np.integer,np.float64))):
        raise TypeError('expected binary64 frequency or small integer')
    if not 1<=x<=16384:
        raise ValueError('expected frequency in [1,16384]')
    return float(x)


def _seal(x):
    return np.frombuffer(x.tobytes(order='C'),x.dtype).reshape(x.shape)


@dataclass(frozen=True,eq=False)
class Plan:
    h:np.ndarray
    b:float
    reset:np.ndarray
    idx:np.ndarray
    slots:np.ndarray
    enc:np.ndarray
    dec:np.ndarray
    H:float
    encode_rel:float
    decode_rel:float
    floor:float
    stats:dict

    @property
    def N(self):
        return self.h.size

    @property
    def nr(self):
        return self.idx.size

    def amp(self,a):
        """Upper bound for abs-encoder amplification in the input E_a norm."""
        a=_freq(a)
        if a>self.b:
            raise ValueError('a exceeds b')
        g=prepare().amp87(self.N,self.h.ctypes.data,self.enc.ctypes.data,a)
        if not 0.<g<2.**40:
            raise ArithmeticError('invalid amplification bound or arithmetic mode')
        return g

    def encode(self,u,v,start=0):
        """u,v real arrays in physical units. Return mains then extras of slice."""
        u,n=_array(u)
        v,_=_array(v)
        if u.shape!=v.shape or not (type(start) is int or isinstance(start,np.integer)):
            raise ValueError('expected equally shaped inputs and integer start')
        start=int(start)
        N=u.shape[-1]
        if not 0<=start<=self.N-N:
            raise ValueError('time slice outside grid')
        if N==self.N:
            idx=self.idx
        else:
            l,r=self.idx.searchsorted([start,start+N])
            idx=self.idx[l:r]-np.int32(start)
        nr=idx.size
        y=np.empty(u.shape[:-1]+(N+nr,),np.float64)
        _check(prepare().encode87(n,N,nr,idx.ctypes.data,self.enc.ctypes.data+32*start,
                                  u.ctypes.data,v.ctypes.data,y.ctypes.data))
        return y

    def decode(self,Y):
        """Arbitrary real code. The prefix error bound uses E_b on the output."""
        wall=perf_counter_ns()
        cpu=process_time_ns()
        Y,n=_array(Y)
        N,nr=self.N,self.nr
        if Y.shape[-1]!=N+nr:
            raise ValueError('expected N+nr columns')
        u=np.empty(Y.shape[:-1]+(N,),np.float64)
        v=np.empty_like(u)
        before=process_time_ns()
        _check(prepare().decode87(n,N,nr,self.slots.ctypes.data,self.dec.ctypes.data,
                                  Y.ctypes.data,u.ctypes.data,v.ctypes.data))
        kernel=process_time_ns()-before
        u.flags.writeable=v.flags.writeable=False
        stats=dict(kernel_ns=kernel,rel=self.decode_rel,floor=self.floor,nupdates=n*N,
                   retained_bytes=u.nbytes+v.nbytes,peak_bytes=Y.nbytes+u.nbytes+v.nbytes)
        stats.update(total_ns=process_time_ns()-cpu,wall_ns=perf_counter_ns()-wall)
        return NS(u=u,v=v,rel=self.decode_rel,floor=self.floor,stats=stats)


def fit(h,b,reset):
    """Half-step vector, upper frequency and Boolean reset vector indexed from 0."""
    wall=perf_counter_ns()
    cpu=process_time_ns()
    if np.ma.isMaskedArray(h) or np.ma.isMaskedArray(reset):
        raise TypeError('masked arrays unsupported')
    h=_seal(np.asarray(h)) if np.asarray(h).dtype==np.float64 else None
    reset=np.asarray(reset)
    if h is None or h.ndim!=1 or not 1<=h.size<=2048 or not np.all((h>=2.**-14)&(h<=.125)):
        raise ValueError('expected 1..2048 binary64 half-steps in [2^-14,1/8]')
    if reset.dtype!=np.bool_ or h.shape!=reset.shape:
        raise ValueError('expected matching boolean reset vector')
    reset=_seal(reset)
    b=_freq(b)
    N=h.size
    idx=_seal(np.flatnonzero(reset).astype(np.int32))
    slots=np.full(N,-1,np.int32)
    slots[idx]=np.arange(idx.size,dtype=np.int32)
    slots=_seal(slots)
    enc=np.empty((N,4))
    dec=np.empty((N,6))
    H=ct.c_double()
    _check(prepare().factors87(N,h.ctypes.data,b,slots.ctypes.data,enc.ctypes.data,
                               dec.ctypes.data,ct.byref(H)))
    H=H.value
    if not (1.<=H<=2050 and np.isfinite(enc).all() and np.isfinite(dec).all()):
        raise ArithmeticError('invalid factors')
    enc,dec=_seal(enc),_seal(dec)
    rel=EPS*math.sqrt(1.+H)*(3.1+2.1*math.sqrt(H))
    stats=dict(retained_bytes=sum(x.nbytes for x in (h,reset,idx,slots,enc,dec)),
               N=N,nr=idx.size,H=H,encode_rel=3.1*EPS,decode_rel=rel,floor=FLOOR)
    stats.update(total_ns=process_time_ns()-cpu,wall_ns=perf_counter_ns()-wall)
    return Plan(h,b,reset,idx,slots,enc,dec,H,3.1*EPS,rel,FLOOR,stats)
