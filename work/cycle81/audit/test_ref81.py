"""Independent tiny rational checks plus a synthetic speed test. No external data."""
from fractions import Fraction as Q
from math import inf
from time import perf_counter
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from ref81 import check, intervals


def _dense(A,B,t,C):
    """Exact dense midpoint solve in one real component by elimination."""
    A,B = A.toarray().tolist(),B.tolist()
    n = len(A)
    x = y = [Q(0)]*n
    for step,(a,b) in zip(t.tolist(),C.tolist()):
        h = Q(step)/2
        M = [[(i == j)+h*h*Q(d) for j,d in enumerate(row)]
             for i,row in enumerate(A)]
        for i, row in enumerate(M):
            f = Q(a)*B[i][0] + Q(b)*B[i][1]
            row.append(y[i]+h*(f-sum(Q(p)*q for p,q in zip(A[i],x))))
        for i in range(n):
            M[i] = [z/M[i][i] for z in M[i]]
            for k in range(n):
                if k != i:
                    M[k] = [c-M[k][i]*d for c,d in zip(M[k],M[i])]
        x = [a+2*h*r[-1] for a,r in zip(x,M)]
        y = [2*r[-1]-b for b,r in zip(y,M)]
        yield x,y


def _squares(A,U,V):
    return (sum(Q(a)*U[i]*U[j] for i,row in enumerate(A.toarray().tolist())
                for j,a in enumerate(row)) + sum(y*y for y in V))


def _case(complex_case):
    A = sp.csr_matrix([[12,-5,2],[-5,7,-2],[2,-2,6]])
    B = np.array([[2**59-1,2**59-2],[-2**59,-2**59+3],[42,41]],np.int64)
    t = np.array([1.0,.00003,.50003,.5,1.,2.,.0625])
    C = np.array([[0.,0.],[.25,-.25],[1.,-1.],[1.,-np.nextafter(1.,2.)],
                  [-.3,.3],[.5,-.5],[.5,1.]])
    if complex_case:
        C = C+1j*C*np.array([[.333],[-1],[.5],[17],[-.25],[1.5],[2.]])
    exact = [list(_dense(A,B,t,c)) for c in (C.real,C.imag)]
    u,v = [np.array([[complex(float(x[k][i]),float(y[k][i])) for x,y in zip(*exact)]
                     for i in range(3)]) for k in (0,1)]
    if not complex_case:
        u,v = u.real,v.real
    base = u.copy()
    for fault in (0.,2.e-5,2.e-4,2.e-3):
        u = base.copy()
        u[1,3] += fault
        iv = intervals(A,B,t,C,u,v)
        assert check(A,B,t,C,u,v) == (max(iv[:,1]),len(t))
        den = err = Q(0)
        for j,(lo,hi) in enumerate(iv.tolist()):
            for z,X,Y in zip(exact,(u.real,u.imag),(v.real,v.imag)):
                x,y = z[j]
                dx = [Q(a)-b for a,b in zip(X[:,j].tolist(),x)]
                dy = [Q(a)-b for a,b in zip(Y[:,j].tolist(),y)]
                den += Q(t[j])*_squares(A,x,y)
                err += Q(t[j])*_squares(A,dx,dy)
            assert Q(lo)**2*den <= err <= Q(hi)**2*den, (j,lo,hi)
            assert hi-lo <= 1.e-10*hi,(lo,hi,iv)
        print('complex',complex_case,'fault',fault,'max',max(iv[:,1]))
        if fault == 0.:
            assert max(iv[:,1]) < 2.e-16
        else:
            assert max(iv[:,0]) > 1.e-3*fault
        if fault == 2.e-3:
            assert max(iv[:,0]) > 1.e-6


def _limits():
    I = sp.eye(1,format='csr')
    b = np.array([[2**60-1,2**60-2]],np.int64)
    t,c = np.array([2.]),np.array([[1.,-1.]])
    for x in (1.,np.nextafter(0.,1.),np.finfo(float).max,1.+3j):
        y = np.array([[x]])
        assert check(I,b,t,c*x,y,y) == (0.,1)
        assert check(I,b,t,c*0,y,y) == (inf,1)
    a = 1.+1.e-6
    for d in (a,np.nextafter(a,inf)):
        y = np.array([[d]])
        assert check(I,b,t,c,y,y) == (d-1.,1)
    assert a-1 < 1.e-6 < np.nextafter(a,inf)-1
    z = np.zeros((1,1))
    assert check(I,b,t,c,z,z) == (1.,1)
    assert check(I,np.repeat(b[:,:1],2,axis=1),t,c,z,z) == (0.,1)
    with patch('ref81.splu',side_effect=RuntimeError('mock failure')):
        assert check(I,b,t,c,z,z) == (inf,1)
    for A,B,T,C,u,v in [
        (I,b.astype(float),t,c,z,z),
        (I,b,t,c,z,z+inf),
        (I,b,t*0,c,z,z),
        (I*0,b,t,c,z,z),
        (I*.5,b,t,c,z,z),
        (I*(-1),b,t,c,z,z),
        (sp.csr_matrix([[1,1],[0,1]]),b,t,c,z,z),
        (sp.csr_matrix([[1,1],[1,1]]),b,t,c,z,z)]:
        try:
            check(A,B,T,C,u,v)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid data accepted')
    print('limits and refusals OK')


def speed(m=36,N=96):
    rng = np.random.default_rng(81)
    n = m*m
    I = sp.eye(n,format='csr')
    D = sp.diags([1.,-1.],[0,1],shape=(m-1,m))
    G = sp.vstack([sp.kron(D,sp.eye(m)),sp.kron(sp.eye(m),D)])
    W = sp.diags(2.**rng.integers(0,23,G.shape[0]))
    A = (G.T@W@G+17*I).tocsr()
    a = rng.integers(2**58,2**59,n)
    b = rng.integers(-20,21,n)
    B = np.column_stack((a+b,a))
    t = np.exp2(rng.uniform(-14,-8,N))
    z = rng.normal(size=N)
    C = np.column_stack((z,-z))
    x = y = np.zeros(n)
    U = np.zeros((n,N))
    V = np.zeros_like(U)
    for j,h in enumerate(t/2):
        w = spsolve(I+h*h*A,y+h*(z[j]*b-A@x))
        x,y = x+2*h*w,2*w-y
        U[:,j],V[:,j] = x,y
    for w in (1.,1.-.5j):
        for rep in range(2):
            start = perf_counter()
            r = intervals(A,B,t,C*w,U*w,V*w)
            sec = perf_counter()-start
            print(n,N,w,rep,'seconds',round(sec,4),'max',max(r[:,1]),
                  'width',max(r[:,1]-r[:,0]),flush=True)
            assert max(r[:,1]) < 1.e-10


if __name__ == '__main__':
    _limits()
    _case(False)
    _case(True)
    speed()
