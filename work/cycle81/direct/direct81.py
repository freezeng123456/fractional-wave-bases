"""One checked direct midpoint march for two simultaneous real sources.

See DIRECT.md.  The chart coefficients may each have one binary64 rounding.
The returned bound includes 1.e-30 additional slack on active histories.
"""
import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from time import process_time_ns as clock

import numpy as np
from scipy.sparse.linalg import splu

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'cycle79'/'march'))
import march79

TOL = 1.e-6
Result = march79.Result


@lru_cache(maxsize=1)
def prepare():
    link = '-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='direct81-') as tmp:
        target = str(Path(tmp)/'direct81.so')
        subprocess.run(['cc','-O3','-std=c11','-ffp-contract=off','-fno-fast-math',
                        '-fPIC',link,str(HERE/'direct81.c'),str(HERE/'sharper81.c'),
                        '-o',target,'-lm'],check=True)
        lib = ct.CDLL(target)
    i, p, d = ct.c_int, ct.c_void_p, ct.c_double
    lib.primary81.argtypes = [i,i]+[p]*9
    lib.sharper81.argtypes = [i,i]+[p]*9+[i]
    lib.primary81.restype = lib.sharper81.restype = d
    lib.correct81.argtypes = [i]+[p]*4+[d]*3+[p]*4
    lib.advance81.argtypes = [i]*3+[p]*8
    lib.correct81.restype = lib.advance81.restype = None
    return lib


def _field(x,shape):
    if np.ma.isMaskedArray(x):
        raise ValueError('expected unmasked binary64 data')
    return march79._field(x,shape)


def _pad(bound):
    return math.nextafter(bound+1.e-30,math.inf) if bound>0. else bound


def _check(plan,c,u,v,stats):
    n,N = plan._shape
    arg = (n,N,*plan._raw,c.ctypes.data,u.ctypes.data,v.ctypes.data)
    t0 = clock()
    w = np.empty(n)
    first = bound = _pad(plan._lib.primary81(*arg,w.ctypes.data))
    t1 = clock()
    retry = not 0.<=bound<=TOL
    if retry:
        del w
        w = np.empty(4*n)
        bound = min(first,_pad(plan._lib.sharper81(*arg,w.ctypes.data,8)))
    t2 = clock()
    if stats is not None:
        stats['ncheck'] += 1+int(retry)
        stats['nretry'] += int(retry)
        stats['primary_ns'] += t1-t0
        stats['fallback_ns'] += t2-t1 if retry else 0
        stats['primary_bound'] = first if math.isfinite(first) else None
    return bound


def check(plan,c,u,v):
    """Return the prefix upper bound, with compensated retry if needed."""
    if not isinstance(plan,_Plan):
        raise TypeError('use a direct81.fit plan')
    n,N = plan._shape
    return _check(plan,_field(c,(N,2)),_field(u,(n,N)),_field(v,(n,N)),None)


def _stats():
    return dict(total_ns=0,factor_ns=0,solve_ns=0,cert_ns=0,correction_ns=0,
                other_ns=0,nfactor=0,nsolve=0,ncheck=0,ncorrect=0,ncorrection=0,
                nfailed=0,nretry=0,nremarch=0,nnz_factor=0,factor_bytes=0,
                peak_bytes=0,primary_ns=0,fallback_ns=0,accepted=False)


def _finish(st,t):
    st['total_ns'] = clock()-t
    st['other_ns'] = st['total_ns']-st['factor_ns']-st['solve_ns']-st['cert_ns']


class _Plan:
    def __init__(self,A,B,h,l,upper,cache):
        t = clock()
        self._lib = prepare()
        st = self.stats = _stats()
        self.cache = bool(cache)
        self.A = march79._stiffness(A)
        self.l,self.upper = float(l),float(upper)
        if not 0.<self.l<=self.upper<math.inf:
            raise ValueError('require positive ordered spectral bounds')
        n,N = self._shape = self.A.shape[0],len(h)
        if not 1<=N<=256 or np.ma.isMaskedArray(h):
            raise ValueError('expected 1..256 unmasked halfsteps')
        self.h = march79._vector(h,N,'h').copy()
        self.B = _field(B,(n,2)).copy(order='F')
        if not (np.all((2.**-20<=self.h)&(self.h<=16.)) and np.all(np.abs(self.B)<=1.)):
            raise ValueError('require halfsteps in [2**-20,16] and reduced |B|<=1')
        self._csr = self.A.indptr,self.A.indices,self.A.data
        arrays = (*self._csr,self.B,self.h)
        for x in arrays:
            x.flags.writeable = False
        self._raw = tuple(x.ctypes.data for x in arrays)
        self._base_bytes = sum(x.nbytes for x in arrays)
        self._closed = False
        self._lu = {}
        if self.cache:
            ts = clock()
            H,d = self._template()
            for h in dict.fromkeys(self.h.tolist()):
                self._lu[h] = self._factor(H,d,h,st)
            del H,d
            st['factor_ns'] = clock()-ts
        st['peak_bytes'] = 3*self._base_bytes+24*n+st['factor_bytes']
        st['retained_bytes'] = self._base_bytes+st['factor_bytes']
        st['accepted'] = True
        _finish(st,t)

    def _template(self):
        return march79._Plan._template(self)

    def _factor(self,H,d,h,st):
        # A is symmetric with the same canonical ordering in CSR and CSC.
        H.data[d] = self.A.data[d]+1./(h*h)
        lu = splu(H,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0.,
                  options={'SymmetricMode':True})
        st['nfactor'] += 1
        st['nnz_factor'] += int(lu.nnz)
        size = 12*int(lu.nnz)+40*H.shape[0]+16
        st['factor_bytes'] = st['factor_bytes']+size if self.cache else max(size,st['factor_bytes'])
        return lu

    def _march(self,c,U,V,first,st,correct):
        n,N = self._shape
        U[:,:first] = V[:,:first] = 0.
        if first==N:
            return
        if not self.cache:
            ts = clock()
            H,d = self._template()
            st['factor_ns'] += clock()-ts
        ts = clock()
        B,h = self.B,self.h
        rhs = c[first,0]*B[:,0]+c[first,1]*B[:,1]
        up,vp = U.ctypes.data,V.ctypes.data
        adv = (*self._raw[3:],c.ctypes.data,up,vp,rhs.ctypes.data)
        advance = self._lib.advance81
        if correct:
            correction = self._lib.correct81
            r = np.empty(n)
            rp = r.ctypes.data
            zero = np.zeros(n)
            zp = zero.ctypes.data
        st['solve_ns'] += clock()-ts
        for j in range(first,N):
            step = float(h[j])
            if self.cache:
                lu = self._lu[step]
            elif j==first or step!=h[j-1]:
                ts = clock()
                lu = self._factor(H,d,step,st)
                st['factor_ns'] += clock()-ts
            ts = clock()
            p = lu.solve(rhs)
            pp = p.ctypes.data
            st['nsolve'] += 1
            if correct:
                tc = clock()
                off = 8*(j-1)*n
                correction(n,*self._raw[:4],step,float(c[j,0]),float(c[j,1]),
                           up+off if j else zp,vp+off if j else zp,pp,rp)
                z = lu.solve(r)
                advance(n,N,j,*adv,pp,z.ctypes.data)
                st['nsolve'] += 1
                st['ncorrect'] += 1
                st['ncorrection'] += 1
                st['correction_ns'] += clock()-tc
            else:
                advance(n,N,j,*adv,pp,None)
            st['solve_ns'] += clock()-ts
            if not self.cache and (j+1==N or step!=h[j+1]):
                ts = clock()
                del lu
                st['factor_ns'] += clock()-ts
        if not self.cache:
            ts = clock()
            del H,d
            st['factor_ns'] += clock()-ts

    def evaluate(self,c):
        t = clock()
        if self._closed:
            raise RuntimeError('plan is closed')
        n,N = self._shape
        st = _stats()
        c = _field(c,(N,2))
        U = np.empty((n,N),order='F')
        V = np.empty_like(U)
        bound = math.inf
        st['factor_bytes'] = self.stats['factor_bytes']
        if np.all(np.abs(c)<=1.):
            active = np.flatnonzero((c[:,0]!=0.)|(c[:,1]!=0.))
            first = int(active[0]) if len(active) and np.any(self.B) else N
            for refine in (False,True):
                st['nremarch'] = int(refine)
                self._march(c,U,V,first,st,refine)
                ts = clock()
                bound = _check(self,c,U,V,st)
                st['cert_ns'] += clock()-ts
                if 0.<=bound<=TOL:
                    st['accepted'] = True
                    break
        else:
            U.fill(0.)
            V.fill(0.)
        st['nfailed'] = int(not st['accepted'])
        st['output_bytes'] = U.nbytes+V.nbytes
        st['work_bytes'] = 64*n+24*N
        st['peak_bytes'] = (self.stats['retained_bytes']+st['output_bytes']+st['work_bytes']
                            +(0 if self.cache else self._base_bytes+st['factor_bytes']))
        _finish(st,t)
        return Result(U,V,bound,st)

    def close(self):
        t = clock()
        self._closed = True
        self._lu.clear()
        return clock()-t


def fit(A,B,h,l,upper,cache=True):
    """Retain one LU per distinct halfstep or stream consecutive groups."""
    return _Plan(A,B,h,l,upper,cache)
