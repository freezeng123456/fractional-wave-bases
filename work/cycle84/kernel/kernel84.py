"""Checked real spatial columns for complex-conjugate pole pairs.

Call prepare() before timing. A must be a validated C81 float64 canonical
CSR with certified 512 I <= A <= 2048 I and absolute row sums <= 2048.
The pole array contains just the upper-half-plane member of each pair.
Columns and radii are for B, V1, Z1, ... without normalization. See KERNEL.md.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile
from time import process_time_ns as clock
from types import SimpleNamespace as NS
import numpy as np
from scipy.sparse.linalg import splu


def require(ok,msg):
    if not ok:
        raise ArithmeticError(msg)


@lru_cache(maxsize=1)
def prepare():
    src=Path(__file__).resolve().with_suffix('.c')
    link='-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='kernel84-') as tmp:
        target=str(Path(tmp)/'kernel84.so')
        subprocess.run(['cc','-std=c11','-O3','-fno-fast-math','-ffp-contract=off',
                        '-fPIC',link,str(src),'-o',target,'-lm'],check=True)
        lib=ct.CDLL(target)
    i,p,d=ct.c_int,ct.c_void_p,ct.c_double
    lib.check84.argtypes=[i]+[p]*3+[d]*2+[p]*10
    lib.check84.restype=i
    return lib


def _radii(p,data):
    u,v=p.real,p.imag
    h=np.sqrt(u*u+v*v)
    rr,ri,dc,du,castV,castZ=data.T
    rc=ri/v
    ru=rr+u*rc
    inj=2.*rc+4.*ru/h
    priorU=np.r_[0.,np.cumsum(du)[:-1]]
    priorE=np.r_[0.,np.cumsum(inj+dc+4.*priorU/h)[:-1]]
    G=np.maximum(h,1.)/u
    H=(1.+2./h)/u
    cost=G*(priorE+rc)+H*(priorU+ru)
    radius=np.zeros(2*len(p)+1)
    radius[1::2]=(1.+2.**-26)*(castV+cost+2.**-380)
    radius[2::2]=(1.+2.**-26)*(castZ+cost/h+2.**-380)
    require(np.isfinite(radius).all(),'nonfinite radii')
    radius.flags.writeable=False
    return radius


def _solution(z,n):
    z=np.require(z,requirements=('F','A'))
    require(z.shape==(n,2) and z.dtype==np.complex128,'complex solve storage')
    return z


def pair(A,V,p):
    """Return two orbits with absolute Euclidean column radii and combined costs."""
    start=clock()
    check=prepare().check84
    n=A.shape[0]
    require(getattr(A,'format',None)=='csr' and 1<=n<=8192 and A.shape==(n,n)
            and A.has_canonical_format and A.dtype==np.float64
            and A.indptr.dtype==A.indices.dtype==np.int32
            and all(x.flags.c_contiguous and x.flags.aligned for x in
                    (A.indptr,A.indices,A.data)),'canonical C81 CSR required')
    require(type(V) is np.ndarray and V.dtype==np.float64 and V.shape==(n,2)
            and np.all(abs(V)<=1.),'real source pair')
    require(type(p) is np.ndarray and p.dtype==np.complex128 and p.ndim==1
            and 1<=len(p)<=256 and np.all((.01<=p.real)&(p.real<=16.))
            and np.all((.01<=p.imag)&(p.imag<=16.)),'pole pair range')
    p=p.copy()
    m=len(p)
    rows=np.diff(A.indptr)
    require(np.all((1<=rows)&(rows<=5)) and
            np.all(np.add.reduceat(abs(A.data),A.indptr[:-1])<=2048.),'row bound')
    val=A.data.copy()
    diag=np.flatnonzero(A.indices==np.repeat(np.arange(n),rows))
    require(len(diag)==n and np.all(val[diag]>=512.),'diagonal')
    val[diag]-=512.
    raw=tuple(x.ctypes.data for x in (A.indptr,A.indices,val))
    table=np.empty((n,2,2*m+1),order='F')
    table[:,:,0]=V
    c=table[:,:,0].copy(order='F')
    cl,a,al=(np.zeros_like(c) for _ in range(3))
    r=np.empty_like(c,dtype=np.complex128)
    data=np.empty((2,m,6))
    H=A.tocsc().astype(np.complex128)
    # Symmetric, sorted, zero-free C81 CSR has the identical CSC pattern.
    require(np.array_equal(H.indices,A.indices) and np.array_equal(H.indptr,A.indptr),
            'symmetric CSC pattern')
    groups=np.r_[0,1+np.flatnonzero(p[:-1]!=p[1:]),m]
    factor_ns=clock()-start
    solve_ns=cert_ns=correct_ns=nnz=peak=0
    for first,last in zip(groups,groups[1:]):
        t=clock()
        s=complex(p[first])
        scale=1536./((s-1.)*(s+1.))
        H.data[diag]=val[diag]+scale
        lu=splu(H,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,
                options={'SymmetricMode':True})
        nnz+=int(lu.nnz)
        peak=max(peak,int(lu.nnz))
        factor_ns+=clock()-t
        for i in range(first,last):
            t=clock()
            x=_solution(lu.solve(scale*(a+s*c)),n)
            solve_ns+=clock()-t
            t=clock()
            args=[]
            for j in range(2):
                d=8*n*j
                head=(n,*raw,s.real,s.imag,c.ctypes.data+d,cl.ctypes.data+d,
                      a.ctypes.data+d,al.ctypes.data+d,x.ctypes.data+2*d)
                tail=(r.ctypes.data+2*d,table[:,:,2*i+1].ctypes.data+d,
                      table[:,:,2*i+2].ctypes.data+d,data[j,i].ctypes.data)
                args.append((head,tail))
                require(check(*head,None,*tail)==0,'complex residual')
            cert_ns+=clock()-t
            t=clock()
            y=_solution(lu.solve(scale*r),n)
            require(not np.shares_memory(x,y),'correction storage')
            dt=clock()-t
            solve_ns+=dt
            correct_ns+=dt
            t=clock()
            for j,(head,tail) in enumerate(args):
                require(check(*head,y.ctypes.data+16*n*j,*tail)==0,'checked correction')
            del x,y
            cert_ns+=clock()-t
        t=clock()
        del lu
        factor_ns+=clock()-t
    t=clock()
    require(np.isfinite(table).all(),'nonfinite spatial columns')
    table.flags.writeable=False
    out=[NS(C=table[:,j,:],radius=_radii(p,data[j])) for j in range(2)]
    cert_ns+=clock()-t
    stats=dict(nfactor=len(groups)-1,nnz_factor=nnz,factor_bytes=20*peak+40*n+16,
               nsolve=4*m,ncorrect=2*m,ncheck=4*m,solve_calls=2*m,
               factor_ns=factor_ns,solve_ns=solve_ns,cert_ns=cert_ns,
               correction_ns=correct_ns,basis_bytes=table.nbytes,total_ns=clock()-start)
    return out,stats
