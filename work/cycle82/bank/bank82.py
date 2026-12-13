"""Q192-checked site and interpolation table. See BANK.md."""
from functools import lru_cache
from pathlib import Path
from time import process_time_ns as clock
from types import SimpleNamespace as NS
import ctypes as ct
import subprocess,sys,tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'outputs'/'FracWave'))
from sites82 import A0,B0,starts,precision,require,arb

@lru_cache(maxsize=1)
def prepare():
    target_ext='-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='bank82-') as tmp:
        path=str(Path(tmp)/'bank82.so')
        subprocess.run(['cc','-std=c11','-O3','-ffp-contract=off','-fno-fast-math',
                        '-fPIC',target_ext,str(HERE/'bank82.c'),'-o',path,'-lm'],check=True)
        lib=ct.CDLL(path)
    lib.bank82.argtypes=[ct.c_int]+[ct.c_void_p]*5
    lib.bank82.restype=ct.c_int
    return lib

def prepare_sites(P):
    t0=clock()
    require(type(P) is np.ndarray and P.ndim==1 and P.dtype==np.float64 and
            1<=len(P)<=512 and np.all((1.<P)&(P<=8192.)),'scales')
    p=P.copy()
    seed=np.ascontiguousarray(starts(p),dtype=np.float64)
    k=1+len(p)
    require(seed.shape==(k,),'seed length')
    words=np.empty((k,4),np.uint64)
    C=np.empty((k,k),order='F')
    E=np.empty_like(C)
    ts=clock()
    code=prepare().bank82(k,*(a.ctypes.data for a in (p,seed,words,C,E)))
    require(code==0,('Q192 guard',code))
    tt=clock()
    nodes=[]
    with precision(192):
        unit=arb(2)**-192
        eta=arb(2)**-120
        for a,b,c,d in words.tolist():
            t=arb(a+(b<<64)+(c<<128)+(d<<192))*unit
            require(t>0,'positive root')
            t=t*(1-eta).union(1+eta)
            x=(A0+B0*t*t)/(1+t*t)
            require(A0<x and x<B0 and (not nodes or x>nodes[-1]),'site separation')
            nodes.append(x)
    C.flags.writeable=E.flags.writeable=False
    return NS(nodes=tuple(nodes),L=C,lo=E,stats=dict(seeds_ns=ts-t0,kernel_ns=tt-ts,
                nodes_ns=clock()-tt,total_ns=clock()-t0))
