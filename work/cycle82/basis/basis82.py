"""Checked real cosine table for repeated poles. See BASIS.md."""
from functools import lru_cache
from pathlib import Path
from time import process_time_ns as clock
from types import SimpleNamespace
import ctypes as ct
import subprocess, sys, tempfile
import numpy as np
from scipy.sparse.linalg import splu

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'cycle79'/'march'))
import march79

@lru_cache(maxsize=1)
def prepare():
    target_ext = '-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='cosine82-') as tmp:
        target = str(Path(tmp)/'basis82.so')
        subprocess.run(['cc','-O3','-std=c11','-ffp-contract=off','-fno-fast-math',
                         '-fPIC',target_ext,str(HERE/'basis82.c'),'-o',target,'-lm'],
                         check=True)
        lib = ct.CDLL(target)
    i, p, d = ct.c_int, ct.c_void_p, ct.c_double
    lib.check82.argtypes = [i]+[p]*3+[d]*3+[p]*9+[i]
    lib.check82.restype = i
    return lib

def _pointer(x):
    return None if x is None else x.ctypes.data

def _solution(x,n,protected):
    if (not isinstance(x,np.ndarray) or x.dtype!=np.float64 or x.shape!=(n,)
        or not x.flags.c_contiguous or not x.flags.aligned
        or any(np.shares_memory(x,y) for y in protected)):
        raise ArithmeticError('invalid solve storage')
    return x

def fit(A,B,p,a=17,b=2**28,refine=True):
    """Caller certifies aI <= A <= bI. p is the exact array of phase scales.
    Returns C[:,i] and absolute 2-norm error radius[i], i=0..M.
    Repeated p's should be grouped to minimize factorizations.
    """
    t0 = clock()
    check = prepare().check82
    if np.ma.isMaskedArray(B) or np.ma.isMaskedArray(p):
        raise ValueError('masked arrays unsupported')
    S = march79._stiffness(A)
    n = S.shape[0]
    B = march79._vector(B,n,'B').copy()
    p = np.array(p,copy=True)
    a,b = float(a),float(b)
    if (not (0.<=a<=17. and 2**28<=b<=2**29 and a.is_integer() and b.is_integer())
           or not np.all(np.abs(B)<=2.**40) or p.dtype!=np.float64
           or p.ndim!=1 or not 1<=len(p)<=512 or not np.all((p>=1.)&(p<=8192.))):
        raise ValueError('outside cosine contract')
    m = len(p)
    st = dict(nfactor=0,nsolve=0,ncorrect=0,ncheck=0,nnz_factor=0,factor_ns=0,
              solve_ns=0,cert_ns=0,correction_ns=0,factor_bytes=0)
    C=np.empty((n,m+1),order='F')
    C[:,0]=B
    cl,u,ul = np.zeros((3,n))
    r = np.empty(n)
    data = np.empty((m,4))
    first = np.empty(m)
    raw = tuple(map(_pointer,(S.indptr,S.indices,S.data)))
    t = clock()
    H = S.tocsc()
    diag = np.flatnonzero(H.indices==np.repeat(np.arange(n),np.diff(H.indptr)))
    original = H.data[diag]
    st['factor_ns']+=clock()-t
    groups = np.r_[0,1+np.flatnonzero(p[1:]!=p[:-1]),m]
    for j,k in zip(groups[:-1],groups[1:]):
        scale = float(p[j])
        t = clock()
        if scale>1.:
            z = (b-a)/((scale-1.)*(scale+1.))
            H.data[diag] = original+(z-a)
            lu = splu(H,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,
                      options={'SymmetricMode':True})
            st['nfactor']+=1
            st['nnz_factor']+=lu.nnz
            st['factor_bytes']=max(st['factor_bytes'],12*lu.nnz+40*n+16)
        else:
            lu = None
        st['factor_ns']+=clock()-t
        for i in range(j,k):
            c = C[:,i]
            t = clock()
            g = scale*c+u
            x = g if lu is None else _solution(lu.solve(z*g),n,[c,u])
            st['nsolve']+=int(lu is not None)
            st['solve_ns']+=clock()-t
            head = (n,*raw,a,b,scale,*map(_pointer,(c,cl,u,ul,x)))
            tail = tuple(map(_pointer,(r,C[:,i+1],data[i])))
            t = clock()
            if check(*head,None,*tail,int(not refine)):
                raise ArithmeticError('invalid uncorrected state')
            st['cert_ns']+=clock()-t
            st['ncheck']+=1
            first[i] = data[i,0]
            if refine:
                t = clock()
                y = r.copy() if lu is None else _solution(lu.solve(z*r),n,[c,u,x])
                dt = clock()-t
                st['solve_ns']+=dt
                st['correction_ns']+=dt
                st['nsolve']+=int(lu is not None)
                st['ncorrect']+=1
                t = clock()
                if check(*head,_pointer(y),*tail,1):
                    raise ArithmeticError('invalid corrected state')
                st['cert_ns']+=clock()-t
                st['ncheck']+=1
                del y
            del x,g
        t=clock()
        del lu
        st['factor_ns']+=clock()-t
    inj,dc,du,low = data.T
    cast = np.r_[0.,low]
    # t |sin(sum_future 2 atan(p_k t))| <= sum_future 2/p_k
    driven = np.cumsum(inj+dc+(2./p)*np.r_[0.,np.cumsum(du)[:-1]])
    radius = np.r_[0.,(1.+2.**-26)*(low+driven+2.**-400)]
    if not (np.isfinite(C).all() and np.isfinite(radius).all()):
        raise ArithmeticError('nonfinite table')
    base = sum(v.nbytes for v in (S.indptr,S.indices,S.data,H.indptr,H.indices,
                                  H.data,diag,original))
    for v in (C,p,data,inj,dc,du,cast,radius,first):
        v.flags.writeable=False
    st['retained_bytes']=sum(v.nbytes for v in (C,p,data,cast,radius,first))
    st['peak_bytes']=st['retained_bytes']+base+st['factor_bytes']+112*n+96*(m+1)
    st['total_ns']=clock()-t0
    st['other_ns']=st['total_ns']-st['solve_ns']-st['cert_ns']-st['factor_ns']
    return SimpleNamespace(C=C,p=p,a=a,b=b,inject=inj,roundC=dc,roundU=du,
                           cast=cast,radius=radius,first=first,stats=st)
