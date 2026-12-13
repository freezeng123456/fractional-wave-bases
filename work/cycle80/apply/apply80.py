"""Variable-pole projection of the zero-start midpoint wave history.

See APPLY.md for the contract. Every assembled candidate is submitted to
march79.check. Accept only result.stats['accepted'].
"""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile
from time import process_time_ns as clock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'cycle79' / 'march'))
import march79

TOL = 1.e-6


@lru_cache(maxsize=1)
def prepare():
    """Compile the coefficient kernel and common residual checker once."""
    march79.prepare()
    link = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='apply80-') as tmp:
        target = str(Path(tmp) / 'apply80.so')
        subprocess.run(['cc', '-O3', '-std=c11', '-ffp-contract=off',
                        '-fno-fast-math', '-fPIC', link, str(HERE/'apply80.c'),
                        str(HERE/'sharper80.c'), '-lm', '-o', target], check=True)
        lib = ctypes.CDLL(target)
    f = lib.coeff80
    vec = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=('C_CONTIGUOUS','ALIGNED'))
    mat = np.ctypeslib.ndpointer(np.float64, ndim=2, flags=('C_CONTIGUOUS','ALIGNED','WRITEABLE'))
    f.argtypes = [ctypes.c_int, ctypes.c_int, vec, vec, vec, mat]
    f.restype = ctypes.c_int
    index = np.ctypeslib.ndpointer(np.int32, ndim=1, flags=('C_CONTIGUOUS','ALIGNED'))
    field = np.ctypeslib.ndpointer(np.float64, ndim=2, flags=('F_CONTIGUOUS','ALIGNED'))
    I = ctypes.c_int
    lib.sharper80.argtypes = [I,I,index,index,vec,vec,vec,vec,field,field,vec,I]
    lib.sharper80.restype = ctypes.c_double
    return lib


def sharper(plan,c,u,v,*,iterations=8):
    """Compensated prefix certificate for a candidate, using a march79 plan."""
    if not isinstance(plan,march79._Plan):
        plan = march79.fit(plan.A,plan.B,plan.h,plan.l,plan.upper)
    n,N = plan._shape
    z = _vector(c,'forcing')
    if (len(z) != N or np.ma.isMaskedArray(u) or np.ma.isMaskedArray(v) or
            not isinstance(iterations,int) or not 0 <= iterations <= 32):
        raise ValueError('invalid history or iteration count')
    U,V = march79._field(u,(n,N)),march79._field(v,(n,N))
    return prepare().sharper80(n,N,*plan._csr,plan.B,plan.h,z,U,V,np.empty(4*n),iterations)


def _vector(a, name):
    if np.ma.isMaskedArray(a):
        raise ValueError(f'{name} must be unmasked')
    a = np.asarray(a)
    if a.ndim != 1 or a.dtype != np.float64:
        raise ValueError(f'{name} must be a binary64 vector')
    return np.require(a, requirements=('C','A'))


def _groups(p):
    k = np.r_[0, 1+np.flatnonzero(p[1:] != p[:-1]), len(p)]
    if len(set(p[k[:-1]].tolist())) != len(k)-1:
        raise ValueError('group equal replacement halfsteps consecutively')
    return k.tolist()


def _generate(base, p, groups, stats):
    """Filtered states, one solve per emitted column. Release LU group by group."""
    n, M = len(base.B), len(p)
    U, V = (np.empty((n,M), order='F') for _ in range(2))
    t = clock()
    H, diag = base._template()
    stats['factor_ns'] += clock()-t
    for first, last in zip(groups, groups[1:]):
        h = float(p[first])
        ih = 1./h
        ih2 = 1./(h*h)
        t = clock()
        lu = base._factor(H, diag, h, stats)
        stats['factor_ns'] += clock()-t
        t = clock()
        for i in range(first,last):
            if i == 0:
                V[:,0] = lu.solve(ih2*base.B)
                U[:,0] = h*V[:,0]
            else:
                u, v = U[:,i-1], V[:,i-1]
                x = lu.solve(ih2*(u+h*v))
                if i == first:
                    r = float(p[i-1])/h
                    U[:,i] = (1.+r)*x-r*u
                    V[:,i] = ((1.+r)*ih)*(x-u)-r*v
                else:
                    U[:,i] = 2.*x-u
                    V[:,i] = (2.*ih)*(x-u)-v
        stats['solve_ns'] += clock()-t
        stats['nsolve'] += last-first
        t = clock()
        del lu
        stats['factor_ns'] += clock()-t
    stats['template_bytes'] = sum(a.nbytes for a in (H.data,H.indices,H.indptr,diag))
    if not (np.isfinite(U).all() and np.isfinite(V).all()):
        raise ArithmeticError('nonfinite basis')
    U.flags.writeable = V.flags.writeable = False
    return U,V


class _Plan:
    def __init__(self, A, b, steps, ref, poles, l, upper, fallback):
        t = clock()
        self._kernel = prepare().coeff80
        self.fallback = bool(fallback)
        h = _vector(steps,'steps')
        b = _vector(b,'b')
        p = _vector(poles,'poles').copy()
        if (not 1 <= len(h) <= 256 or not 1 <= len(p) <= 512 or
                not (2.**-14 <= h.min() and h.max() <= 2.**-3 and
                     h.max() <= 64.*h.min())):
            raise ValueError('halfstep or dimension out of range')
        self.ref = float(ref)
        if not (0. < self.ref < np.inf and np.all((p>=2.**-14)&(p<=2.**-3))):
            raise ValueError('require positive finite reference and halfsteps in range')
        groups = _groups(p)
        p.flags.writeable = False
        self.poles = p
        self.checker = base = march79.fit(A,b,h,l,upper,cache=False)
        self.stats = st = dict(nfactor=0,nsolve=0,ncorrect=0,nnz_factor=0,
                               factor_ns=0,solve_ns=0,factor_bytes=0,correction_ns=0,
                               M=len(p),N=len(h),check_setup_ns=base.stats['total_ns'])
        self.u, self.v = _generate(base,p,groups,st)
        st['basis_bytes'] = self.u.nbytes+self.v.nbytes
        st['retained_bytes'] = st['basis_bytes']+p.nbytes+base.stats['retained_bytes']
        st['peak_bytes'] = max(base.stats['peak_bytes']+p.nbytes,
                               st['retained_bytes']+st['template_bytes']+st['factor_bytes']
                               +max(64*len(b),self.u.size+8*len(b)))
        st['setup_ns'] = st['total_ns'] = clock()-t
        st['other_ns'] = st['setup_ns']-st['solve_ns']-st['factor_ns']

    def evaluate(self, c):
        t = clock()
        z = _vector(c,'c')
        h, p = self.checker.h, self.poles
        if len(z) != len(h) or not np.all(np.abs(z) <= 2.**160):
            raise ValueError('forcing out of range')
        k = np.empty((len(p),len(h)))
        t1 = clock()
        if self._kernel(len(p),len(h),h,p,z,k):
            raise ArithmeticError('require nearest-even and gradual underflow')
        t2 = clock()
        # Write Fortran-contiguous histories directly for the common checker.
        u = (k.T @ self.u.T).T
        v = (k.T @ self.v.T).T
        t3 = clock()
        first = bound = march79.check(self.checker,z,u,v)
        mid = clock()
        retry = self.fallback and not (0. <= first <= TOL)
        if retry:
            bound = min(first,sharper(self.checker,z,u,v))
        t4 = clock()
        ok = 0. <= bound <= TOL
        out = u.nbytes+v.nbytes
        work = k.nbytes+max(4096,(32 if retry else 8)*len(u))+z.nbytes
        st = dict(construction_ns=t3-t,kernel_ns=t2-t1,assembly_ns=t3-t2,
                  cert_ns=t4-t3,ncheck=1+int(retry),nfailed=int(not ok),accepted=ok,
                  primary_ns=mid-t3,fallback_ns=t4-mid if retry else 0,
                  nretry=int(retry),primary_bound=first if np.isfinite(first) else None,
                  nfactor=0,nsolve=0,ncorrect=0,output_bytes=out,work_bytes=work,
                  peak_bytes=self.stats['retained_bytes']+out+work,total_ns=clock()-t)
        return march79.Result(u,v,bound,st)


def fit(A,b,steps,ref,poles,l,upper,*,fallback=True):
    """poles are grouped replacement halfsteps. ref cancels analytically."""
    return _Plan(A,b,steps,ref,poles,l,upper,fallback)
