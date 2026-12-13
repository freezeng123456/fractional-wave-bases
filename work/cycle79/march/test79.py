"""Tiny exact and engineering checks only. No held-out inputs."""
from fractions import Fraction as Q
from math import inf, isfinite, isqrt, sqrt
from pathlib import Path
import csv
import statistics
import numpy as np
import scipy.sparse as sp
import march79 as m


def rational(x):
    return np.vectorize(lambda z: Q(float(z)),otypes=[object])(x)


def exact_history(A,B,h,c):
    # Direct Gaussian elimination of the 2n-dimensional first-order system.
    n=len(B)
    I=np.eye(2*n,dtype=int)
    J=np.block([[0*A,I[:n,:n]],[-A,0*A]])
    x=np.full(2*n,Q(0))
    answer=[]
    for t,z in zip(h,c):
        M=I-t*J
        y=x+t*(J@x)
        y[n:]+=2*t*z*B
        for k in range(2*n):
            for j in range(k+1,2*n):
                r=M[j,k]/M[k,k]
                M[j,k:]-=r*M[k,k:]
                y[j]-=r*y[k]
        for j in reversed(range(2*n)):
            x[j]=(y[j]-M[j,j+1:]@x[j+1:])/M[j,j]
        answer.append(x.copy())
    y=np.array(answer).T
    return y[:n],y[n:]


def sq(x,y,A):
    return x@(A@x)+y@y


def rt(f,up=True):
    s=1<<512
    k=isqrt((f*(s*s))//1)
    return Q(k+int(up and k*k<f*s*s),s)


def exact_checks(A,B,h,c,U,V,u,v,bound):
    # Rational comparisons for true squared error and a dyadic upper bound
    # for the ideal (exact-residual, triangle inequality) certificate.
    ratio2=cap=Q(0)
    E=L=R=D=p=Q(0)
    x0=y0=0*B
    for j,t in enumerate(h):
        x,y=U[:,j],V[:,j]
        R+=t*sq(x-u[:,j],y-v[:,j],A)
        E+=t*sq(u[:,j],v[:,j],A)
        if not E and R:
            assert not isfinite(bound)
            return inf,inf
        if E:
            ratio2=max(ratio2,R/E)
        a=(x-x0)-t*(y+y0)
        b=(y-y0)+t*(A@(x+x0)-2*c[j]*B)
        p+=rt((a@a)/(t*t)+b@b)
        D+=t*p*p
        L+=t*sq(x,y,A)
        x0,y0=x,y
        if D:
            q=rt(D)
            lower=rt(L,False)-q
            cap=max(cap,q/lower if lower>0 else inf)
    if isfinite(bound):
        assert ratio2<=Q(bound)**2,(float(ratio2),bound)
        assert cap<=Q(bound),(float(cap),bound)
    return sqrt(float(ratio2)),float(cap)


def exact():
    rng=np.random.default_rng(2026121379)
    count=accepted=0
    worst=worstCap=worstActual=worstDirect=0.
    h=np.array([.0061,.0199,.003,.0144,.0039,.012])
    g=2**26-9
    cases=[(np.array([[17]]), np.ones(1)),(np.array([[2**28]]),np.ones(1))]
    A=17*np.eye(2,dtype=int)+g*np.array([[1,-1],[-1,1]])
    cases.extend((A,b) for b in (np.array([.75,-.75]), np.array([1.,1.-2.**-51])))
    # SPD with no diagonal dominance in the last row.
    d=np.array([5000,-4100,1400])
    cases.append((17*np.eye(3,dtype=int)+np.outer(d,d),rng.standard_normal(3)))
    for A,B in cases:
        P=m.fit(sp.csr_matrix(A),B,h,17,2.**28,False)
        a,b,t=map(rational,(A,B,h))
        for c in (np.zeros(6),np.r_[np.zeros(5),1.],(-1.)**np.arange(6)/h,
                  rng.standard_normal(6),np.r_[2.**-88,np.zeros(4),1.]):
            ans=P.evaluate(c)
            assert ans.stats["accepted"] and ans.bound<=1.e-6
            worstDirect=max(worstDirect,ans.bound)
            z=rational(c)
            u,v=exact_history(a,b,t,z)
            for k in [0.,2.**-32,2.**-21,2.**-14]:
                U,V=ans.u.copy(),ans.v.copy()
                j=0 if k==2.**-14 else 4
                V[0,j]+=k*np.max(np.abs(V))
                U[-1,j]+=k*np.max(np.abs(U))
                bound=m.check(P,c,U,V)
                actual,ideal=exact_checks(a,b,t,z,rational(U),rational(V),u,v,bound)
                count+=1
                if bound<=1.e-6:
                    accepted+=1
                    worstActual=max(worstActual,actual)
                if isfinite(bound) and bound:
                    worst=max(worst,actual/bound)
                    worstCap=max(worstCap,ideal/bound)
    print("exact candidates",count,"accepted",accepted,"direct max bound",worstDirect)
    print("max accepted actual",worstActual,"max actual/bound",worst,"ideal certificate/bound",worstCap)


def gates():
    h=np.array([.003,.012,.019])
    B=np.array([.5,-.5])
    # Stored zero above the diagonal alone must not change diagonal lookup.
    X=sp.csr_matrix(([19.,0.,21.],[0,1,1],[0,2,3]),shape=(2,2))
    assert m.fit(X,B,h,17,21).evaluate(np.ones(3)).stats["accepted"]
    for cache in (False,True):
        A=sp.csr_matrix(np.array([[18,-1],[-1,18]]))
        P=m.fit(A,B,h,17,19,cache=cache)
        A.data[:]=0
        c=np.array([0.,1.,0.])
        q=P.evaluate(c)
        assert q.stats["accepted"] and q.stats["nfactor"]==(0 if cache else 2)
        assert P.stats["nfactor"]==(3 if cache else 0)
        for bad in (np.nan, np.inf, 2.**-1074):
            q.u[0,0]=bad
            assert m.check(P,c,q.u,q.v)==inf
        tiny=P.evaluate(c*2.**-500)
        assert not tiny.stats["accepted"] and tiny.stats["nfailed"]==2
        assert tiny.stats["ncheck"]==2 and tiny.stats["ncorrection"]==2
        assert tiny.stats["nsolve"]==6 and tiny.stats["nfactor"]==(0 if cache else 4)
        print("tiny refusal cache",cache, tiny.stats)
        P.close()


def timing():
    rng=np.random.default_rng(810079)
    mside,N=12,16
    n=mside**2
    i=np.arange(n).reshape(mside,mside)
    row,col=np.r_[i[:-1,:].ravel(),i[:,:-1].ravel()],np.r_[i[1:,:].ravel(),i[:,1:].ravel()]
    w=2.**rng.integers(0,23,len(row))
    H=sp.csr_matrix((w,(row,col)),shape=(n,n))
    H=(H+H.T).tocsr()
    A=(sp.diags(17.+np.asarray(H.sum(axis=1)).ravel())-H).tocsr()
    upper=np.abs(A).sum(axis=1).max()
    h=rng.uniform(.003,.020,N)
    B=rng.standard_normal(n)/np.sqrt(n)
    forcings=(rng.standard_normal(N),(-1.)**np.arange(N)/h)
    data=[]
    for j in range(6):
        for cache in ((False,True) if j%2 else (True,False)):
            p=m.fit(A,B,h,17,upper,cache)
            runs=[p.evaluate(c) for c in forcings]
            release=p.close()
            if not j:
                continue
            for k,q in enumerate(runs):
                assert q.stats["accepted"]
                row=dict(rep=j,cache=cache,history=k,bound=q.bound,release_ns=release,
                         **{'setup_'+key:v for key,v in p.stats.items()},**q.stats)
                data.append(row)
    with Path(__file__).with_name("small79.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    summary=[]
    for cache in (False,True):
        rows=[r for r in data if r["cache"]==cache]
        keys=['setup_total_ns','total_ns','factor_ns','solve_ns','cert_ns','release_ns','peak_bytes','factor_bytes']
        med={k:statistics.median(r[k] for r in rows) for k in keys}
        summary.append(med)
        print("timing n,N,cache",n,N,cache,"max bound",max(r['bound'] for r in rows),med)
    a,b=summary
    print("small diagnostic cache/stream crossing",
          ((b['setup_total_ns']+b['release_ns'])-(a['setup_total_ns']+a['release_ns']))/
          (a['total_ns']-b['total_ns']))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    m.prepare()
    exact()
    gates()
    timing()
