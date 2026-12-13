"""Two simultaneous real cosine trajectories with one factor per group."""
from sites82 import *
import basis82
from scipy.sparse.linalg import splu


def pair(A,V,p):
    """A is the validated C81 CSR, V the exact dyadic pair. No eigenvectors."""
    begin=clock()
    a,b=float(A0),float(B0)
    n,m=len(V),len(p)
    require(V.shape==(A.shape[0],2) and V.dtype==np.float64 and
            np.all(abs(V)<=1.) and 1<=m<=512 and np.all((p>1)&(p<=8192.)),'basis input')
    require(A.has_canonical_format and A.dtype==np.float64 and
            A.indices.dtype==A.indptr.dtype==np.int32,'canonical CSR')
    check=basis82.prepare().check82
    C=np.empty((n,2,m+1),order='F')
    C[:,:,0]=V
    low,u,ul=(np.zeros((n,2),order='F') for _ in range(3))
    r=np.empty_like(u)
    data=np.empty((2,m,4))
    H=A.tocsc()
    diag=np.flatnonzero(H.indices==np.repeat(np.arange(n),np.diff(H.indptr)))
    require(len(diag)==n,'diagonal')
    original=H.data[diag]
    groups=np.r_[0,1+np.flatnonzero(p[1:]!=p[:-1]),m]
    raw=tuple(v.ctypes.data for v in (A.indptr,A.indices,A.data))
    factor_ns=clock()-begin
    solve_ns=check_ns=correct_ns=nnz=peak=0
    for first,last in zip(groups,groups[1:]):
        t=clock()
        scale=float(p[first])
        z=(b-a)/((scale-1.)*(scale+1.))
        H.data[diag]=original+(z-a)
        lu=splu(H,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,
                options={'SymmetricMode':True})
        nnz+=int(lu.nnz)
        peak=max(peak,int(lu.nnz))
        factor_ns+=clock()-t
        for i in range(first,last):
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
            require(Y.shape==(n,2) and Y.dtype==np.float64 and not np.shares_memory(X,Y),'correction storage')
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
        out.append(NS(C=C[:,j,:],radius=radius))
    stats=dict(nfactor=len(groups)-1,nnz_factor=nnz,factor_bytes=12*peak+40*n+16,
               nsolve=4*m,ncorrect=2*m,ncheck=4*m,solve_calls=2*m,
               factor_ns=factor_ns,solve_ns=solve_ns,cert_ns=check_ns,
               correction_ns=correct_ns,basis_bytes=C.nbytes,total_ns=clock()-begin)
    return out,stats

