"""Public development controls, exact full-state elimination and setup costs."""
from fractions import Fraction as Q
from math import inf, isfinite, isqrt, sqrt
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
import direct81 as solver
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'outputs'/'WaveBlock'))
import chart81


def rational(x):
    return np.vectorize(lambda z: Q(float(z)),otypes=[object])(x)


def solve(M,y):
    M,y=M.copy(),y.copy()
    n=len(y)
    for k in range(n):
        for j in range(k+1,n):
            r=M[j,k]/M[k,k]
            M[j,k:]-=r*M[k,k:]
            y[j]-=r*y[k]
    for j in reversed(range(n)):
        y[j]=(y[j]-M[j,j+1:]@y[j+1:])/M[j,j]
    return y


def exact(A,f,h):
    n=len(A)
    I=np.eye(2*n,dtype=int)
    L=np.block([[0*A,I[:n,:n]],[-A,0*A]])
    y=np.full(2*n,Q(0))
    out=[]
    for t,g in zip(h,f):
        rhs=y+t*(L@y)
        rhs[n:]+=2*t*g
        y=solve(I-t*L,rhs)
        out.append(y)
    return np.array(out).T,L


def sq(y,A):
    n=len(A)
    return y[:n]@(A@y[:n])+y[n:]@y[n:]


def root(x,up=True):
    s=1<<640
    k=isqrt((x*(s*s))//1)
    return Q(k+int(up and k*k<x*s*s),s)


def compare(A,L,h,f,X,U,V,bound):
    # Compare against the exact prefix error and a tight dyadic upper
    # enclosure of the ideal test using the optimum local injected energy.
    n=len(A)
    I=np.eye(2*n,dtype=int)
    err=den=local=accum=field=ratio2=cap=Q(0)
    prev=np.full(2*n,Q(0))
    for j,t in enumerate(h):
        y=rational(np.r_[U[:,j],V[:,j]])
        err+=t*sq(y-X[:,j],A)
        den+=t*sq(X[:,j],A)
        if den:
            ratio2=max(ratio2,err/den)
        elif err:
            assert not isfinite(bound)
            return inf,inf
        r=(y-prev)-t*(L@(y+prev))
        r[n:]-=2*t*f[j]
        local+=root(sq(solve(I-t*L,r),A))
        accum+=t*local**2
        field+=t*sq(y,A)
        if accum:
            a=root(accum)
            d=root(field,False)-a
            cap=max(cap,a/d if d>0 else inf)
        prev=y
    if isfinite(bound):
        assert ratio2<=Q(bound)**2,(float(ratio2),bound)
        assert cap<=Q(bound),(float(cap),bound)
    return sqrt(float(ratio2)),float(cap)


def exact_controls():
    h=np.array([.015625,.0015,.0015,.01637,.00031,.015625])
    g=2**26-9
    A=np.array([[g+1,-g],[-g,g+1]])
    d=np.array([5000,-4100,1400])
    m=2**40-29
    cases=[(A,np.array([[1,0],[0,1]],np.int64)),
           (A,np.array([[m,m+1],[m-1,m]],np.int64)),
           (A,np.array([[m,m+1],[m,m-1]],np.int64)),
           (17*np.eye(3,dtype=int)+np.outer(d,d),
            np.array([[5,-1],[2,4],[-2,9]],np.int64))]
    rng=np.random.default_rng(81022)
    total=passes=rounded=finite=direct=retry=0
    maxratio=maxideal=maxactual=maxbound=0.
    for A,B in cases:
        basis,D,_,_=chart81.lattice(B)
        plan=solver.fit(sp.csr_matrix(A),basis,h,1,2**28,False)
        a,t=map(rational,(A,h))
        for C in (np.zeros((6,2)),np.r_[np.zeros((5,2)),[[1.,-1.]]],
                  np.column_stack(((-1.)**np.arange(6)/h,np.ones(6))),
                  rng.standard_normal((6,2)),np.array([[2.**-100,0.],[0.,2.**90]]*3),
                  np.tile([1.,np.nextafter(-1.,0.)],(6,1))):
            mapped,scale=chart81.map_history(D,C,len(h))
            c=mapped.T
            # The reference uses the original integer columns and exact binary inputs.
            f=(rational(C)@B.astype(object).T)/Q(scale)
            rounded+=int(np.any(rational(c)@rational(basis).T!=f))
            X,L=exact(a,f,t)
            q=plan.evaluate(c)
            assert q.stats['accepted'] and q.bound<=solver.TOL
            assert q.u.flags.f_contiguous and q.v.flags.f_contiguous
            direct+=1
            maxbound=max(maxbound,q.bound)
            for k in [0.,2.**-32,2.**-21,2.**-14]:
                U,V=q.u.copy(),q.v.copy()
                j=0 if k==2.**-14 else 4
                V[0,j]+=k*np.max(np.abs(V))
                U[-1,j]+=k*np.max(np.abs(U))
                st=solver._stats()
                bound=solver._check(plan,np.asfortranarray(c),np.asfortranarray(U),
                                    np.asfortranarray(V),st)
                assert solver.check(plan,c,U,V)==bound
                retry+=st['nretry']
                actual,ideal=compare(a,L,t,f,X,U,V,bound)
                total+=1
                if bound<=solver.TOL:
                    passes+=1
                    maxactual=max(maxactual,actual)
                if isfinite(bound):
                    finite+=1
                    if bound:
                        maxratio=max(maxratio,actual/bound)
                        maxideal=max(maxideal,ideal/bound)
        plan.close()
    print('direct',direct,'rounded histories',rounded,'max bound',maxbound)
    print('submitted',total,'accepted',passes,'finite',finite,'retries',retry,
          'max accepted actual',maxactual,'actual/bound',maxratio,'ideal/bound',maxideal)


def edge_controls():
    A=sp.csr_matrix(np.array([[18,-1],[-1,18]]))
    B=np.eye(2)
    h=np.array([.01,.02,.02,.01,.01])
    c=np.array([[0.,0.],[0.,1.],[1.,0.],[1.,-1.],[0.,0.]])
    for cache in [False,True]:
        p=solver.fit(A,B,h,17,19,cache)
        assert p.stats['nfactor']==(2 if cache else 0)
        q=p.evaluate(c)
        assert q.stats['accepted'] and q.stats['nfactor']==(0 if cache else 2)
        assert q.stats['nsolve']==4
        for bad in (np.nan,np.inf,2.**-1074):
            q.u[0,0]=bad
            assert solver.check(p,c,q.u,q.v)==inf
        tiny=p.evaluate(c*2.**-500)
        st=tiny.stats
        assert not st['accepted'] and st['nfailed']==1
        assert st['ncheck']==4 and st['ncorrect']==4 and st['nremarch']==1
        assert st['nsolve']==12 and st['nfactor']==(0 if cache else 4)
        print('tiny refused',cache,st['nsolve'],st['nfactor'])
        p.close()
    # The unresolved relative effect of a single input round must force refusal.
    B=np.array([[1.,1.],[1.,np.nextafter(1.,0.)]])
    p=solver.fit(A,B,h,17,19,False)
    q=p.evaluate(np.tile([1.,-1.],(len(h),1)))
    assert not q.stats['accepted']
    print('unreduced cancellation refused',q.bound)
    p.close()
    real=solver.splu
    class Fault:
        def __init__(self,*args,**kwargs):
            self.lu=real(*args,**kwargs)
            self.nnz=self.lu.nnz
            self.i=0
        def solve(self,rhs):
            self.i+=1
            x=self.lu.solve(rhs)
            if self.i==1:
                x[1]+=1.e-3
            return x
    with patch.object(solver,'splu',Fault):
        p=solver.fit(A,np.eye(2),h,17,19)
        q=p.evaluate(c)
        assert q.stats['accepted'] and q.stats['nremarch']==1 and q.stats['nsolve']==12
        print('one-shot fault remarch accepted',q.bound)
        p.close()


def projected():
    # Mode-one example with extreme cancellation of large stiffness entries.
    n,N=32,256
    g=2**26-1
    a=np.full(n-1,g,dtype=float)
    A=sp.diags([-a,np.r_[0,a]+np.r_[a,0]+1,-a],[-1,0,1],format='csr')
    B=np.column_stack((np.ones(n)/np.sqrt(n),(-1.)**np.arange(n)))
    h=np.full(N,.125)
    c=np.column_stack((np.ones(N),np.zeros(N)))
    p=solver.fit(A,B,h,1,2**28)
    q=p.evaluate(c)
    assert q.stats['accepted'] and q.stats['nretry']
    print('extreme path primary',q.stats['primary_bound'],'final',q.bound,
          'checks',q.stats['ncheck'],'remarches',q.stats['nremarch'])
    p.close()


def timing():
    rng=np.random.default_rng(812781)
    m,N=16,32
    n=m**2
    i=np.arange(n).reshape(m,m)
    row,col=np.r_[i[:-1,:].ravel(),i[:,:-1].ravel()],np.r_[i[1:,:].ravel(),i[:,1:].ravel()]
    w=2.**rng.integers(0,23,len(row))
    H=sp.csr_matrix((w,(row,col)),shape=(n,n))
    H=(H+H.T).tocsr()
    A=(sp.diags(17.+np.asarray(H.sum(axis=1)).ravel())-H).tocsr()
    upper=np.abs(A).sum(axis=1).max()
    h=rng.uniform(.003,.020,N)
    B=rng.uniform(-1.,1.,(n,2))
    c=rng.uniform(-1.,1.,(N,2))
    print('timing n=256 N=32 rep cache setup_ns query_ns factor_ns solve_ns cert_ns release_ns peak_bytes bound')
    data={False:[],True:[]}
    for j in range(6):
        for cache in ((False,True) if j%2 else (True,False)):
            p=solver.fit(A,B,h,17,upper,cache)
            q=p.evaluate(c)
            release=p.close()
            assert q.stats['accepted']
            if j:
                st=q.stats
                row=[p.stats['total_ns'],st['total_ns'],st['factor_ns'],st['solve_ns'],
                     st['cert_ns'],release,st['peak_bytes'],q.bound]
                print(j,cache,*row)
                data[cache].append(row)
    for cache,rows in data.items():
        print('medians',cache,*[statistics.median(x) for x in zip(*rows)])


if __name__=='__main__':
    solver.prepare()
    exact_controls()
    edge_controls()
    projected()
    timing()
