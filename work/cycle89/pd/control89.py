"""C89. Causal ParaDiag candidates, accepted only by the direct81 check.

Use one caller-owned executor. Set BLAS threads to one before import. A is
already scaled, SPD, spec(A) in 65536*[512,2048]. See PD.md.
"""
import ctypes as ct
from concurrent.futures import wait
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns as wall, process_time_ns as cpu
from types import SimpleNamespace as NS

import numpy as np
from scipy.sparse.linalg import splu
from scipy.fft import rfft,irfft

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
for p in (ROOT/'outputs'/'WaveBlock',ROOT/'outputs'/'WaveShift',ROOT/'work'/'cycle81'/'direct'):
    sys.path.insert(0,str(p))
import direct81,pd80,march79
from chart81 import lift,map_history,require

@lru_cache(None)
def prepare():
    direct81.prepare()
    link='-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='ldl89-') as tmp:
        so=str(Path(tmp)/'ldl89.so')
        subprocess.run(['cc','-std=c11','-O3','-ffp-contract=fast','-fPIC',link,
                        str(HERE/'ldl89.c'),'-o',so,'-lm'],check=True)
        lib=ct.CDLL(so)
    i,p=ct.c_int,ct.c_void_p
    lib.symbolic89.argtypes=[i]+[p]*3
    lib.symbolic89.restype=ct.c_int64
    lib.pattern89.argtypes=[i]+[p]*7
    lib.modes89.argtypes=[i,i]+[p]*9
    lib.pattern89.restype=lib.modes89.restype=i
    lib.causal89.argtypes=[i]*4+[p]*4
    lib.causal89.restype=None
    return lib

def ptr(*arrays):
    return tuple(x.ctypes.data for x in arrays)

def _parallel(pool,workers,count,fn):
    k=min(workers,count)
    if k==1:
        fn(0,count)
        return
    jobs=[]
    try:
        for r in range(k):
            jobs.append(pool.submit(fn,r*count//k,(r+1)*count//k))
    finally:
        if jobs:wait(jobs)
    for j in jobs:j.result()

def _pattern(A,B):
    """One real MMD factor supplies only the permutation."""
    n=len(B)
    lib=prepare()
    seed=splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,
              options={'SymmetricMode':True})
    perm=np.argsort(seed.perm_c).astype(np.int32)
    order_bytes=12*seed.nnz+40*n+16
    del seed
    H=A[perm,:][:,perm].tocsr()
    H.sort_indices()
    p,i,a=H.indptr,H.indices,H.data
    require(p.dtype==i.dtype==np.int32 and a.dtype==np.float64,'bad index')
    v=np.ascontiguousarray(B[perm,:])
    P=np.empty(n+1,dtype=np.int32)
    m=lib.symbolic89(n,*ptr(p,i,P))
    require(0<=m<=100000000,'fill cap')
    R=np.empty(P[-1],dtype=np.int32)
    Z=np.empty(P[-1],dtype=np.float64)
    D=np.empty(m,dtype=np.int32)
    require(lib.pattern89(n,*ptr(p,i,a,P,R,Z,D))==0,'symbolic mismatch')
    arrays=P,R,Z,D,perm,v
    size=sum(x.nbytes for x in arrays)
    peak=max(order_bytes,size+p.nbytes+i.nbytes+a.nbytes+n*((n+63)//64)*8)
    return arrays,size,peak

def _uniform(N,h,alpha):
    # q_k are the eigenvalues of the damped circulant backward shift.
    # The last conjugate endpoint needs to be exactly real.
    j=np.arange(N//2+1)
    rho=alpha**(1./N)
    q=rho*np.exp((-2j*np.pi/N)*j)
    if N%2==0:q[-1]=-rho
    a=1./(1+q)
    mu=(1-q)*a/h
    d=1./h-mu
    # X=(mu I-J)^-1, S=(I-qG)^-1=a(I+dX),
    # F=2h(I-hJ)^-1 B; these weights give S F, S^2 F, S^3 F.
    W=np.zeros((len(j),3,3),dtype=complex)
    W[:,0,0]=2*a
    W[:,1,0]=2*a*a
    W[:,1,1]=W[:,1,0]*d
    W[:,2,0]=2*a**3
    W[:,2,1]=W[:,2,0]*(2*d)
    W[:,2,2]=W[:,2,0]*(d*d)
    l=np.arange(1,N+1,dtype=float)
    t=(rho**(1-l))/(2*N*N)
    weights=np.array([(l+N)*(l+2*N)*t,-(2*l+3*N+1)*t,2*t])
    return mu,W,weights

def _roots(h,alpha):
    """Positive-imaginary half of the conjugate spectrum.

    Fit the unit-circle phase first, then damp with Newton steps in log(q).
    Fallback to C80's general pencil if the proposal fails quality gates.
    """
    N=len(h)
    if N<32 or h.max()>5*h.min():return (*pd80.spectrum(h,alpha),True)
    u,k=np.unique(h,return_counts=True)
    g=np.sqrt(h.min()*h.max())
    b=(g-u)/(g+u)
    target=2*np.pi*np.arange(N//2+1)
    phi=target/N
    for _ in range(7):
        c=np.cos(phi)[:,None]*b
        v=np.sin(phi)[:,None]*b
        angle=N*phi-2*np.sum(k*np.arctan2(v,1+c),axis=1)
        d=np.sum((1-b*b)*k/(1+2*c+b*b),axis=1)
        phi-=(angle-target)/d
    z=1j*phi-np.log(alpha)/d
    # q=exp(z). Each Cayley factor is (q+b)/(1+b*q).
    for _ in range(4):
        q=np.exp(z[:,None])
        t=(q+b)/(1+b*q)
        f=alpha*np.prod(t**k,axis=1)
        d=np.sum((1-b*b)*k/((1+b/q)*(1+b*q)),axis=1)
        z-=(1-1/f)/d
    mu=np.tanh(.5*z)/g
    mu[0]=mu[0].real
    if N%2==0:mu[-1]=mu[-1].real
    w=1.+(mu.imag>0)
    x=mu[:,None]*h
    res=1-alpha*np.prod((1+x)/(1-x),axis=1)
    d=np.sum(2*h/(1-x*x),axis=1)
    if not (np.all(mu.real>0) and np.all(mu.imag>=0) and w.sum()==N and
            np.max(abs(res))<1.e-10 and np.min(np.diff(phi))>0 and
            np.min(abs(mu[:,None]-mu)+np.eye(len(mu)))>1.e-8):
        return (*pd80.spectrum(h,alpha),True)
    return mu,d,w,False

def _variable(h,alpha):
    mu,d,w,retry=_roots(h,alpha)
    a=pd80.laurent(h,mu,d,3)*w
    W=np.zeros((len(mu),3,3),dtype=complex)
    for k in range(3):
        W[:,k,:3-k]=a[k:].T
    x=h[:,None]*mu
    return mu,W,((1+x)/(1-x),h[:,None]/(1-x)),retry

def _runs(c):
    """Split at large increases in source amplitude, keeping zero prefixes exact."""
    peak=0.
    start=None
    for j,a in enumerate(np.max(np.abs(c),axis=0)):
        if a>128.*peak:
            if start is not None:yield start,j
            start=j
            peak=a
    if start is not None:yield start,len(c[0])

class _Plan:
    def __init__(self,A,B,h,pool,workers):
        t0,c0=wall(),cpu()
        require(type(workers) is int and workers>0 and (workers==1 or pool is not None),'workers')
        self.pool,self.workers=pool,workers
        self.lib=prepare()
        A=march79._stiffness(A)
        V,self.chart,_,_=lift(A,B)
        self.checker=p=direct81.fit(A,V,h,512.*65536,2048.*65536,cache=False)
        n,N=self.n,self.N=len(B),len(h)
        self.uniform=bool(np.all(p.h==p.h[0]))
        self.alpha=2.**-13
        t1=wall()
        retry=False
        if self.uniform:mu,W,weights=_uniform(N,p.h[0],self.alpha)
        else:mu,W,(self.g,self.q),retry=_variable(p.h,self.alpha)
        mu=np.ascontiguousarray(mu,np.complex128)
        m=self.m=len(mu)
        require(W.flags.c_contiguous and W.shape==(m,3,3) and W.dtype==np.complex128,'weights')
        t2=wall()
        pattern,ps,peak=_pattern(A,V)
        nnz=len(pattern[1])
        t3=wall()
        raw=np.empty((m,3,2,2,n),np.complex128)
        def modes(l,e):
            require(self.lib.modes89(n,e-l,*ptr(*pattern,mu[l:],W[l:],raw[l:]))==0,'mode solve')
        self.run(m,modes)
        del pattern
        t4=wall()
        if self.uniform:
            self.table=table=np.empty((2,2,n,N+1),np.complex128)
            def transfer(l,e):
                for j in range(l,e,48):
                    k=min(e,j+48)
                    q=np.ascontiguousarray(raw[:,:,:,:,j:k].transpose(1,2,3,4,0))
                    y=irfft(q,n=N,axis=-1,workers=1)
                    y*=weights[:,None,None,None,:]
                    y[0]+=y[1]
                    y[0]+=y[2]
                    table[:,:,j:k,:]=rfft(y[0],n=2*N,axis=-1,workers=1)
            self.run(n,transfer)
            aux=min(n,48*workers)*(12*m*16+12*N*8+4*(N+1)*16)
            retained=table.nbytes
        else:
            self.table=table=np.empty((12*m,2*n))
            view=table.reshape(m,3,2,2,2,n)
            def pack(l,e):
                f=raw[l:e].transpose(0,1,3,2,4)
                view[l:e,:,:,0]=f.real
                view[l:e,:,:,1]=f.imag
            self.run(m,pack)
            aux=self.q.nbytes+self.g.nbytes
            retained=table.nbytes+aux
        mode_bytes=raw.nbytes
        del raw
        require(np.isfinite(table).all(),'invalid table')
        t5=wall()
        base=p.stats['retained_bytes']
        proposal_bytes=mu.nbytes+W.nbytes+(weights.nbytes if self.uniform else aux)
        peak=base+proposal_bytes+max(peak,mode_bytes+ps+16*workers*(nnz+6*n),
                                    mode_bytes+table.nbytes+aux,table.nbytes+table.size)
        self.stats=dict(workers=workers,n=n,N=N,uniform=self.uniform,alpha=self.alpha,
                        pencil_retry=retry,
                        nfactor=m+1,complex_factors=m,mmd_seed_factors=1,nsolve=6*m,nnzL=nnz,
                        chart_wall_ns=t1-t0,design_wall_ns=t2-t1,symbolic_wall_ns=t3-t2,
                        modes_wall_ns=t4-t3,transfer_wall_ns=t5-t4,retained_bytes=base+retained,
                        peak_bytes=peak,wall_ns=t5-t0,total_ns=cpu()-c0)

    def run(self,count,fn):
        _parallel(self.pool,self.workers,count,fn)

    def _fft(self,c):
        n,N=self.n,self.N
        runs=[(l,rfft(c[:,l:e],n=2*N,axis=-1,workers=1)) for l,e in _runs(c)]
        out=np.zeros((2,N,n))
        def inverse(l,e):
            for a in range(2):
                for i in range(l,e,96):
                    j=min(e,i+96)
                    x,y=self.table[a,:,i:j,:]
                    for z,(k,d) in enumerate(runs):
                        f=x*d[0]
                        f+=y*d[1]
                        block=irfft(f,n=2*N,axis=-1,workers=1)[:,:N-k].T
                        if z:out[a,k:,i:j]+=block
                        else:out[a,k:,i:j]=block
        self.run(n,inverse)
        aux=min(n,96*self.workers)*(2*(N+1)*16+2*N*8)+32*(N+1)*len(runs)
        return out,len(runs),aux

    def _var(self,c):
        m,n,N=self.m,self.n,self.N
        Y=np.empty((N,12*m))
        def causal(l,e):
            self.lib.causal89(N,m,l,e,*ptr(c,self.g,self.q,Y))
        self.run(m,causal)
        out=np.empty((2,N,n))
        def synth(l,e):
            for j in range(2):np.matmul(Y[l:e],self.table[:,j*n:(j+1)*n],out=out[j,l:e])
        self.run(N,synth)
        return out,1,Y.nbytes

    def evaluate(self,C):
        t0,c0=wall(),cpu()
        require(type(C) is np.ndarray and C.dtype==np.float64,'real histories')
        c,scale=map_history(self.chart,C,self.N)
        t1=wall()
        out,runs,aux=self._fft(c) if self.uniform else self._var(c)
        u,v=out[0].T,out[1].T
        t2=wall()
        st=direct81._stats()
        bound=direct81._check(self.checker,c.T,u,v,st)
        t3=wall()
        ok=bool(0<=bound<=1.e-6)
        require(ok,('ParaDiag direct81 refusal',bound))
        out*=scale
        require(np.isfinite(out).all(),'field')
        t4=wall()
        stats=dict(accepted=ok,nfailed=int(not ok),ncheck=st['ncheck'],nretry=st['nretry'],
                   primary_bound=st['primary_bound'],runs=runs,chart_wall_ns=t1-t0,
                   assembly_wall_ns=t2-t1,cert_wall_ns=t3-t2,scale_wall_ns=t4-t3,
                   output_bytes=out.nbytes,work_bytes=aux+c.nbytes,
                   peak_bytes=self.stats['retained_bytes']+out.nbytes+c.nbytes+max(aux,self.n*32),
                   wall_ns=t4-t0,total_ns=cpu()-c0)
        return NS(u=u,v=v,bound=bound,stats=stats)

def fit(A,B,h,pool=None,workers=1):
    return _Plan(A,B,h,pool,workers)
