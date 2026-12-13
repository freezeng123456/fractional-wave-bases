"""Tiny exact comparisons and a small constant-mode timing diagnostic."""
from fractions import Fraction as F
from math import inf
from statistics import median

import numpy as np

from ref79 import Oracle


def lap(w):
    n = len(w)+1
    L = np.zeros((n,n),dtype=int)
    for j,e in enumerate(w):
        L[j,j] += e
        L[j+1,j+1] += e
        L[j+1,j] = L[j,j+1] = -e
    return L


def rational(a):
    return np.vectorize(lambda x:F(float(x)),otypes=[object])(a)


def exact(A,B,h,c):
    # Dense rational elimination for midpoint displacement in physical space.
    n = len(B)
    I = np.eye(n,dtype=int)
    u = v = np.full(n,F(0))
    states = []
    for t,z in zip(h,c):
        M = I + (t*t)*A
        p = u + t*v + (t*t*z)*B
        for i in range(n):
            for j in range(i+1,n):
                f = M[j,i]/M[i,i]
                M[j,i:] -= f*M[i,i:]
                p[j] -= f*p[i]
        for i in reversed(range(n)):
            p[i] = (p[i]-M[i,i+1:]@p[i+1:])/M[i,i]
        u,v = 2*p-u,2*(p-u)/t-v
        states.append((u,v))
    return (np.array(a).T for a in zip(*states))


def verify(interval,A,h,U,V,x,y):
    num = den = F(0)
    for t,u,v,a,b,(lo,hi) in zip(h,U.T,V.T,rational(x).T,rational(y).T,interval):
        num += t*((a-u)@A@(a-u)+(b-v)@(b-v))
        den += t*(u@A@u+v@v)
        if not den:
            val = inf if num else 0.
            assert lo == hi == val
        elif hi == inf:
            assert lo == 0 and num > den*F(np.finfo(float).max)**2
        else:
            assert lo >= 0 and F(lo)**2*den <= num <= F(hi)**2*den,(lo,hi)
    return len(h)


def tiny():
    rng = np.random.default_rng(1079)
    none = np.array([],dtype=int)
    count = 0
    cases = [(none,none,np.ones(1),np.ones(3),[np.array([9.,16.,9.])])]
    h = np.array([2.**-20,16.,.017,2.**-20,.021,16.])
    hist = [np.zeros(6),np.r_[np.zeros(5),1.],(-1.)**np.arange(6)/h,
            rng.normal(size=6), np.r_[2.**-1074,np.zeros(4),1.]]
    for w0,w1 in (([1],[2**24-1,7]),([5,31],[17]),([2**22],none)):
        n = (len(w0)+1)*(len(w1)+1)
        for B in (np.zeros(n),rng.normal(size=n),np.ones(n)):
            cases.append((w0,w1,B,h,hist))
    for w0,w1,B,h,cs in cases:
        n = len(B)
        A = 17*np.eye(n,dtype=int)+np.kron(lap(w0),np.eye(len(w1)+1,dtype=int))
        A += np.kron(np.eye(len(w0)+1,dtype=int),lap(w1))
        A, b, t = map(rational,(A,B,h))
        o = Oracle(w0,w1,B,h)
        old = None
        for c in cs:
            U,V = exact(A,b,t,rational(c))
            x,y = U.astype(float),V.astype(float)
            if n == 1:
                assert U.tolist()==[[1,1,0]] and V.tolist()==[[1,-1,0]]
            for i in range(4):
                u,v = x.copy(order='F'),y.copy()
                if i == 1:
                    u[-1,-1] += 2.**-26
                if i == 2:
                    v[0,0] += .25
                if i == 3:
                    u[0,0] += 2.**-1074
                z = o.check(c.copy(),u,v)
                assert np.array_equal(z,o.last_interval[:,1])
                assert (o.last_target_seconds == 0) == (c.tobytes()==old)
                old = c.tobytes()
                count += verify(o.last_interval,A,t,U,V,u,v)
                if n==1 and not i:
                    assert max(z) < 1.e-46
                    print('exact terminal cancellation, max upper',max(z))
        o.clear_cache()
        assert o._key is None and o._cache is None
        for invalid in (c[:,None],np.full(c.shape,np.nan),c.astype('f')):
            try:
                o.check(invalid,x,y)
            except ValueError:
                continue
            raise AssertionError('invalid data accepted')
    print('exact physical prefix enclosures',count)


def timing():
    rng = np.random.default_rng(1179)
    n0,n1,N = 16,20,32
    n = n0*n1
    w0 = 2**rng.integers(0,23,n0-1)
    w1 = 2**rng.integers(0,23,n1-1)
    h = rng.integers(16,32,N).astype(float)/4096
    c = (-1.)**np.arange(N)/h
    B = np.ones(n)
    # Every weighted path has a constant null mode.
    A = rational([[17]])
    U,V = exact(A,rational([1]),rational(h),rational(c))
    results = []
    print('small constant mode',n0,n1,N)
    for j in range(3):
        o = Oracle(w0,w1,B,h)
        hits = []
        for factor in (1.+.999e-6,1.+1.001e-6,1.):
            u,v = (np.repeat(a.astype(float)*factor,n,axis=0) for a in (U,V))
            bounds = o.check(c,u,v)
            verify(o.last_interval,A,rational(h),U,V,u[:1],v[:1])
            assert (max(bounds)<1.e-6)==(factor<1.+1.e-6)
            hits.append(o.last_seconds-o.last_target_seconds)
            if o.last_target_seconds:
                target = o.last_target_seconds
            print(j,factor,'max upper',max(bounds),'new',o.last_target_seconds,
                  'comparison',hits[-1])
        results.append((o.setup_seconds,target,median(hits)))
    print('median seconds setup,target,comparison',np.median(results,axis=0))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    tiny()
    timing()
