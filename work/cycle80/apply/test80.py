"""Small independent rational residual and projection regressions."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from math import inf,isfinite

import numpy as np
from scipy.sparse import csr_matrix,diags
import apply80
import test79


def inv(M):
    """Tiny exact inverse, SPD input."""
    n=len(M)
    X=np.concatenate((M,np.eye(n,dtype=int)),axis=1)
    for j in range(n):
        X[j]=X[j]/X[j,j]
        for i in range(n):
            if i!=j:
                X[i]-=X[i,j]*X[j]
    return X[:,n:]


def exact_limits(A,b,h,c,U,V,u,v,R):
    """All exact rational except sqrt endpoints, enclosed to 512 binary places."""
    rt,sq=test79.rt,test79.sq
    exact=err=delivered=bad=ideal=cent=refined=Q(0)
    xp=yp=0*b
    for j,t in enumerate(h):
        x,y=U[:,j],V[:,j]
        exact+=t*sq(u[:,j],v[:,j],A)
        err+=t*sq(x-u[:,j],y-v[:,j],A)
        if not exact and err:
            return inf,inf
        if exact:
            bad=max(bad,err/exact)
        delivered+=t*sq(x,y,A)
        a=x-xp-t*(y+yp)
        d=y-yp+t*(A@(x+xp)-2*c[j]*b)
        xp,yp=x,y
        # Exact energy after inverting the local midpoint implicit matrix.
        cent+=rt((A@a)@(R[j]@a)+d@(R[j]@d))
        refined+=t*cent**2
        if refined:
            ratio=rt(refined)
            lower=rt(delivered,False)-ratio
            ideal=max(ideal,ratio/lower if lower>0 else inf)
    return bad,ideal


def tiny():
    rng=np.random.default_rng(48395)
    h=np.array([2.**-9,.0041,.125,.125,.0038581,.03])
    h0=test79.rational(h)
    g=2**26-1
    stiff=np.array([[g+1,-g],[-g,g+1]])
    w=np.array([7000,2201,-7170,11])
    cases=[([[1]],np.ones(1)),([[2**28]],np.ones(1)),
           (stiff,np.array([1.,1.-2.**-51])),
           (stiff,np.array([1.,-1.])),
           (17*np.eye(4,dtype=int)+np.outer(w,w),rng.normal(size=4))]
    count=finite=accept=0
    largest=tight=0.
    for mat,B in cases:
        A=csr_matrix(mat)
        A0,B0=map(test79.rational,(A.toarray(),B))
        I=np.eye(len(B),dtype=int)
        R=[inv(I+t*t*A0) for t in h0]
        p=apply80.fit(A,B,h,h[0],np.sort(h),1,2**28)
        assert p.stats['nfactor']==len(set(h)) and p.stats['nsolve']==len(h)
        for c in (np.zeros(6),np.r_[0.,0.,0.,0.,0.,1.],(-1.)**np.arange(6)/h,
                  rng.normal(size=6),np.r_[2.**-100,np.zeros(4),1.]):
            ans=p.evaluate(c)
            assert ans.stats['accepted'] and ans.bound<=1.e-6
            assert ans.u.flags.f_contiguous and ans.v.flags.f_contiguous
            z=test79.rational(c)
            u,v=test79.exact_history(A0,B0,h0,z)
            for k in [0.,2.**-35,2.**-20,2.**-5]:
                U,V=ans.u.copy(),ans.v.copy()
                j=0 if k==2.**-5 else 4
                V[0,j]+=k*np.max(np.abs(V))
                U[-1,j]+=k*np.max(np.abs(U))
                X,Y=map(test79.rational,(U,V))
                actual2,ideal=exact_limits(A0,B0,h0,z,X,Y,u,v,R)
                if not k:assert actual2<=Q(ans.bound)**2
                for steps in (0,1,8):
                    bound=apply80.sharper(p.checker,c,U,V,iterations=steps)
                    count+=1
                    if not isfinite(bound):continue
                    finite+=1
                    cap=Q(bound)
                    assert actual2<=cap*cap and ideal<=cap,(bound,float(ideal))
                    if not steps:
                        test79.exact_checks(A0,B0,h0,z,X,Y,u,v,bound)
                    if bound:
                        largest=max(largest,float(actual2/(cap*cap))**.5)
                        tight=max(tight,float(ideal/cap))
                    accept+=int(bound<=1.e-6)
    print('tiny results, finite, accepted, maximum true/bound, ideal/bound',
          count,finite,accept,largest,tight)


def partial():
    """Check the separated error with an independent complex R formula."""
    h=np.array([.0031,.023,.002,.101,.03,.075])
    p=np.array([.10,.10,.002,.008])
    c=np.array([0.,0.,.5,-.125,.01,.03])
    lam=np.array([1.,541.,2.**28])
    B=np.array([.2,-.4,.6])
    A=diags(lam,format='csr')
    ref=.013
    plan=apply80.fit(A,B,h,ref,p,1,2**28)
    r=plan.evaluate(c)
    assert not r.stats['accepted'] and r.stats['ncheck']==2
    I=np.eye(len(h))
    S=np.eye(len(h),k=-1)
    D=np.diag((h-ref)/(h+ref))
    R=np.linalg.solve(I+D@S,D+S)
    s=(p-ref)/(p+ref)
    C=I
    for z in s:
        C=np.linalg.solve(I-z*R,(R-z*I)@C)
    worst=0.
    for omega,b,u,v in zip(np.sqrt(lam),B,r.u,r.v):
        a=1j*h*omega
        rhs=2*h*c*b
        x=np.linalg.solve(np.diag(1-a)-np.diag(1+a)@S,rhs)
        J=(1+1j*p*omega)/(1-1j*p*omega)
        err=x-np.prod(J)*(C@x)-(v+1j*omega*u)
        worst=max(worst,np.max(abs(err)))
    assert worst<1.e-11
    b=apply80.fit(A,B,h,.1,p,1,2**28).evaluate(c)
    assert np.array_equal(b.u,r.u) and np.array_equal(b.v,r.v)
    print('partial refusal',r.bound,'separated history mismatch',worst)


def flat():
    N=256
    n=32
    a=2.**26-1
    w=a*np.ones(n-1)
    A=diags([-w,np.r_[w,0]+np.r_[0,w]+1.,-w],[-1,0,1],format='csr')
    b=np.ones(n)/np.sqrt(n)
    h=np.full(N,.125)
    c=np.ones(N)
    p=apply80.fit(A,b,h,h[0],h,1,2**28)
    r=p.evaluate(c)
    assert r.stats['accepted'] and r.stats['nretry']==1
    u=np.empty_like(r.u)
    v=np.empty_like(r.v)
    with localcontext() as ctx:
        ctx.prec=100
        t=D(1)/8
        f=D(float(b[0]))
        x=y=D(0)
        for j in range(N):
            z=(x+t*y+t*t*f)/(1+t*t)
            y=2*(z-x)/t-y
            x=2*z-x
            u[:,j]=float(x)
            v[:,j]=float(y)
    du,dv=r.u-u,r.v-v
    ratio=np.sqrt(np.cumsum((du*(A@du)+dv*dv).sum(axis=0))/np.cumsum((u*u+v*v).sum(axis=0)))
    print('flat observed max vs rounded scalar reference',ratio.max())
    for name,x,y in [('rounded',u,v),('basis',r.u,r.v)]:
        first=apply80.march79.check(p.checker,c,x,y)
        sharp=[apply80.sharper(p.checker,c,x,y,iterations=j) for j in (0,1,8)]
        assert first>1.e-6 and sharp[-1]<=1.e-6
        print('flat',name,'first, compensated, one and eight projection iterations',first,*sharp)
    print('timing diagnostic',r.stats)
    tiny=p.evaluate(c*2.**-500)
    assert not tiny.stats['accepted']
    q=apply80.fit(A,b,h,.1,np.repeat(h[0],512),1,2**28)
    assert q.evaluate(np.zeros_like(c)).bound==0.
    for v in (np.nan,np.inf,2.**-1074):
        z=np.zeros_like(r.u)
        z[-1,0]=v
        assert apply80.sharper(p.checker,np.r_[0.,c[1:]],z,z)==inf
    print('masked and invalid input checks')
    try:p.evaluate(np.ma.array(c,mask=True))
    except ValueError:pass
    else:raise AssertionError('masked input should fail')
    try:apply80.fit(A,b,h,.1,np.array([.1,.05,.1]),1,2**28)
    except ValueError:pass
    else:raise AssertionError('ungrouped poles should fail')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    apply80.prepare()
    partial()
    flat()
    tiny()
