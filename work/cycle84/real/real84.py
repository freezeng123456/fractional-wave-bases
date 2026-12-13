"""Checked real constant-scale comparator on the supplied [512,2048] interval."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess,sys,tempfile
from time import process_time_ns as clock
from types import SimpleNamespace as NS

import numpy as np
from scipy.sparse.linalg import splu

HERE=Path(__file__).resolve().parent
BASE=next(x for x in HERE.parents if (x/'outputs/FracWave/sites82.py').is_file())
for path in [BASE/'outputs/FracWave',BASE/'work/cycle82/bank']:
    sys.path.insert(0,str(path))
from sites82 import arb,precision,require,split,frequencies,make_table
import basis82,bank82

A0=512
B0=2048


@lru_cache(None)
def prepare_poly():
    ext='-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='real84-') as tmp:
        path=str(Path(tmp)/'poly84.so')
        subprocess.run(['cc','-std=c11','-O3','-ffp-contract=off','-fno-fast-math',
                        '-fPIC',ext,str(HERE/'poly84.c'),'-o',path,'-lm'],check=True)
        lib=ct.CDLL(path)
    lib.poly84.argtypes=[ct.c_int]*2+[ct.c_void_p]*5
    lib.poly84.restype=ct.c_int
    return lib

def prepare():
    basis82.prepare()
    bank82.prepare()
    return prepare_poly()


def _scale(p):
    require(type(p) is np.ndarray and p.ndim==1 and p.dtype==np.float64 and
            1<=len(p)<=512 and 1.<=p[0]<2. and np.all(p==p[0]),'constant real scales')
    return float(p[0])


def prepare_sites(p):
    start=clock()
    scale=_scale(p)
    if scale>1.:
        # bank82 checks the same t and cardinal coefficients on any interval.
        core=bank82.prepare_sites(p)
        t=clock()
        with precision(192):
            nodes=tuple(A0+(B0-A0)*(x-bank82.A0)/(bank82.B0-bank82.A0)
                        for x in core.nodes)
            require(A0<nodes[0] and nodes[-1]<B0 and
                    all(x<y for x,y in zip(nodes,nodes[1:])),'site order')
        stats=dict(core.stats,remap_ns=clock()-t,total_ns=clock()-start)
        return NS(nodes=nodes,L=core.L,lo=core.lo,stats=stats)

    k=len(p)+1
    with precision(192):
        theta=arb.pi()/(2*k)
        # Reduced angles on [0,pi/2]. Odd ones and their reflections
        # give the sites. Use the exact zero at pi/2.
        c=[(theta*j).cos() for j in range(k)]+[arb(0)]
        c=c+[-x for x in c[-2::-1]]
        nodes=tuple(1280-768*x for x in c[1::2])
        require(A0<nodes[0] and nodes[-1]<B0 and
                all(x<y for x,y in zip(nodes,nodes[1:])),'site order')
        t=clock()
        first=split(arb(1)/k)
        col=np.array([split(2*x/k) for x in c])
    # DCT-II inverse table, with indices reduced modulo 4k.
    ix=(np.arange(k,dtype=np.int32)[:,None]*np.arange(1,2*k,2,dtype=np.int32))%(4*k)
    ix=np.minimum(ix,4*k-ix)
    L,E=col[ix,0],col[ix,1]
    L[0],E[0]=first
    L.flags.writeable=E.flags.writeable=False
    return NS(nodes=nodes,L=L,lo=E,stats=dict(roots_ns=t-start,
               transform_ns=clock()-t,total_ns=clock()-start))


def pair(A,V,p):
    """A was checked for symmetry, integer five-point rows and [512,2048].
    The caller supplies the spectral inclusion, also for repeated poles.
    """
    begin=clock()
    scale=_scale(p)
    require(type(V) is np.ndarray and V.dtype==np.float64 and V.ndim==2 and
            1<=len(V)<=8192 and V.shape==(len(V),2) and np.all(abs(V)<=1.),'real input')
    n,m=len(V),len(p)
    require(getattr(A,'format','')=='csr' and A.shape==(n,n) and
            A.has_canonical_format and A.dtype==np.float64 and
            A.indices.dtype==A.indptr.dtype==np.int32 and A.indptr.shape==(n+1,)
            and A.indices.shape==A.data.shape==(int(A.indptr[-1]),) and
            all(x.flags.c_contiguous and x.flags.aligned for x in
                (A.data,A.indices,A.indptr)),'canonical real CSR')
    C=np.empty((n,2,m+1),order='F')
    C[:,:,0]=V
    raw=tuple(v.ctypes.data for v in (A.indptr,A.indices,A.data))
    if scale>1.:
        return _shift(A,C,p,scale,raw,begin)
    radii=np.empty((2,m+1))
    t=clock()
    code=prepare_poly().poly84(n,m,*raw,C.ctypes.data,radii.ctypes.data)
    require(code==0,('Q94 guard',code))
    elapsed=clock()-t
    C.flags.writeable=radii.flags.writeable=False
    out=[NS(C=C[:,j,:],radius=radii[j]) for j in range(2)]
    stats=dict(nfactor=0,nnz_factor=0,factor_bytes=0,nsolve=0,ncorrect=0,
               ncheck=2*m,solve_calls=0,factor_ns=0,solve_ns=0,cert_ns=elapsed,
               correction_ns=0,basis_bytes=C.nbytes,total_ns=clock()-begin,
               integer_work_bytes=32*n+4*A.nnz,integer_matvecs=2*m)
    return out,stats


def _shift(A,C,p,scale,raw,begin):
    # Constant-scale specialization of pair82, including its checked correction.
    n,m=len(C),len(p)
    a,b=float(A0),float(B0)
    check=basis82.prepare().check82
    low,u,ul=(np.zeros((n,2),order='F') for _ in range(3))
    r=np.empty_like(u)
    data=np.empty((2,m,4))
    H=A.tocsc()
    diag=np.flatnonzero(H.indices==np.repeat(np.arange(n),np.diff(H.indptr)))
    require(len(diag)==n,'diagonal')
    z=(b-a)/((scale-1.)*(scale+1.))
    H.data[diag]+=z-a
    lu=splu(H,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,
            options={'SymmetricMode':True})
    nnz=int(lu.nnz)
    factor_ns=clock()-begin
    solve_ns=check_ns=correct_ns=0
    for i in range(m):
        t=clock()
        X=np.require(lu.solve(z*(scale*C[:,:,i]+u)),requirements=('F','A'))
        require(X.shape==(n,2) and X.dtype==np.float64,'trial storage')
        solve_ns+=clock()-t
        t=clock()
        args=[]
        for j in range(2):
            off=8*n*j
            head=(n,*raw,a,b,scale,C[:,:,i].ctypes.data+off,low.ctypes.data+off,
                  u.ctypes.data+off,ul.ctypes.data+off,X.ctypes.data+off)
            tail=(r.ctypes.data+off,C[:,:,i+1].ctypes.data+off,data[j,i].ctypes.data)
            args.append((head,tail))
            require(check(*head,None,*tail,0)==0,'first pass')
        check_ns+=clock()-t
        t=clock()
        Y=np.require(lu.solve(z*r),requirements=('F','A'))
        require(Y.shape==(n,2) and Y.dtype==np.float64 and
                not np.shares_memory(X,Y),'correction storage')
        dt=clock()-t
        solve_ns+=dt
        correct_ns+=dt
        t=clock()
        for j,(head,tail) in enumerate(args):
            require(check(*head,Y.ctypes.data+8*n*j,*tail,1)==0,'corrected pass')
        check_ns+=clock()-t
        del X,Y
    t=clock()
    del lu
    factor_ns+=clock()-t
    C.flags.writeable=False
    out=[]
    for j in range(2):
        inj,dc,du,cast=data[j].T
        driven=np.cumsum(inj+dc+(2./p)*np.r_[0.,np.cumsum(du)[:-1]])
        radius=np.r_[0.,(1.+2.**-26)*(cast+driven+2.**-400)]
        require(np.isfinite(C[:,j,:]).all() and np.isfinite(radius).all(),'spatial range')
        radius.flags.writeable=False
        out.append(NS(C=C[:,j,:],radius=radius))
    stats=dict(nfactor=1,nnz_factor=nnz,factor_bytes=12*nnz+40*n+16,
               nsolve=4*m,ncorrect=2*m,ncheck=4*m,solve_calls=2*m,
               factor_ns=factor_ns,solve_ns=solve_ns,cert_ns=check_ns,
               correction_ns=correct_ns,basis_bytes=C.nbytes,total_ns=clock()-begin)
    return out,stats
