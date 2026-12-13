"""Time-block parallel C87 decoder for codes without resets. See SCAN.md."""
import ctypes as ct
from concurrent.futures import wait
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns as wall, process_time_ns as cpu
from types import SimpleNamespace as NS
import subprocess
import sys
import tempfile
import numpy as np

HERE=Path(__file__).resolve().parent
EPS=2.**-53
FLOOR=2.**-970

def _build(*extra):
    flag='-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='scan89-') as tmp:
        path=str(Path(tmp)/'scan89.so')
        subprocess.run(['cc','-std=c11','-O3','-fno-fast-math','-ffp-contract=off',
                        *extra,'-fPIC',flag,str(HERE/'scan89.c'),'-o',path,'-lm'],check=True)
        lib=ct.CDLL(path)
    I,V=ct.c_int,ct.c_void_p
    lib.terminal89.argtypes=[I]*4+[V]*4
    lib.fold89.argtypes=[I]*2+[V]*2
    lib.output89.argtypes=[I]*4+[V]*5
    lib.terminal89.restype=lib.fold89.restype=lib.output89.restype=I
    return lib

@lru_cache(maxsize=1)
def prepare():
    return _build()

def coeff(N):
    if type(N) is not int or not 1<=N<=768:
        raise ValueError('invalid length')
    return NS(rel=24*N*EPS,floor=FLOOR)

def _check(code):
    if code==1:
        raise ArithmeticError('round to nearest and gradual underflow required')
    if code:
        raise ValueError('requires finite code with magnitude <=2^200')

def _run(pool,B,fn):
    if B==1:
        _check(fn(0))
        return
    jobs=[]
    try:
        for r in range(B):
            jobs.append(pool.submit(fn,r))
    finally:
        if jobs:
            wait(jobs)
    for job in jobs:
        _check(job.result())

def decode(plan,Y,pool,workers):
    """C87 Plan without resets, code (n,N), caller-owned ThreadPoolExecutor.
    The calling thread must not exhaust the pool while awaiting its own jobs.
    """
    t0=wall()
    start=cpu()
    if type(workers) is not int or workers<1:
        raise ValueError('positive number of workers required')
    if (type(Y) is not np.ndarray or Y.ndim!=2 or Y.dtype!=np.float64 or
            not Y.flags.c_contiguous or not Y.flags.aligned or
            not 1<=Y.shape[0]<=8192 or not 1<=Y.shape[1]<=768):
        raise ValueError('expected aligned C-order binary64 codes (n,N)')
    n,N=Y.shape
    if (plan.N!=N or plan.nr or plan.dec.shape!=(N,6) or
            plan.dec.dtype!=np.float64 or not plan.dec.flags.c_contiguous or
            not plan.dec.flags.aligned or not 1<=plan.b<=16384 or
            not np.all((2.**-14<=plan.h)&(plan.h<=1./64))):
        raise ValueError('expected a C87 Plan without resets on the C89 grid')
    B=min(workers,N)
    ends=[r*N//B for r in range(B+1)]
    lib=prepare()
    bounds=coeff(N)
    alpha=np.empty(B,np.float64)
    states=np.empty((B,n),np.float64)
    states[0]=0.
    A,S=alpha.ctypes.data,states.ctypes.data
    d,y=plan.dec.ctypes.data,Y.ctypes.data
    def terminal(r):
        return lib.terminal89(n,N,ends[r],ends[r+1],d,y,A+8*r,S+8*(r+1)*n)
    t1=wall()
    _run(pool,B,terminal)
    t2=wall()
    _check(lib.fold89(n,B,A,S))
    t3=wall()
    u,v=np.empty_like(Y),np.empty_like(Y)
    U,V=u.ctypes.data,v.ctypes.data
    def output(r):
        return lib.output89(n,N,ends[r],ends[r+1],d,y,S+8*r*n,U,V)
    _run(pool,B,output)
    t4=wall()
    u.flags.writeable=v.flags.writeable=False
    aux=alpha.nbytes+states.nbytes+8*768*B
    stats=dict(blocks=B,rel=bounds.rel,floor=bounds.floor,nupdates=n*N,
               setup_wall_ns=t1-t0,terminal_wall_ns=t2-t1,fold_wall_ns=t3-t2,
               output_wall_ns=t4-t3,kernel_wall_ns=t4-t1,
               retained_bytes=u.nbytes+v.nbytes,aux_bytes=aux,
               peak_bytes=Y.nbytes+u.nbytes+v.nbytes+aux,
               total_ns=cpu()-start,wall_ns=wall()-t0)
    return NS(u=u,v=v,stats=stats,rel=bounds.rel,floor=bounds.floor)
