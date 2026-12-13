"""Tiny exact prefix checker for real binary64 SPD midpoint data. No speed claim."""
from fractions import Fraction
from math import isqrt
from pathlib import Path
import sys
import numpy as np
from scipy import sparse
from pd79 import Causal,Stationary


def _dyadic(*args):
    if any(np.iscomplexobj(x) for x in args):
        raise ValueError("real inputs only")
    X = [np.asarray(x,dtype=float) for x in args]
    ratios = [[float(w).as_integer_ratio() for w in x.flat] for x in X]
    S = max(1<<80, max(d for t in ratios for n,d in t))
    return [S]+[np.array([n*(S//d) for n,d in t],dtype=object).reshape(x.shape)
                for x,t in zip(X,ratios)]


def bound(A,B,h,c,U,V):
    """Fraction upper bound or None for refusal. Assumes the stored A is SPD."""
    A = sparse.csr_matrix(A)
    if not A.has_canonical_format:
        raise ValueError("canonical CSR required")
    n = A.shape[0]
    N = len(h)
    B,c = np.asarray(B).reshape(n,-1),np.asarray(c).reshape(N,-1)
    if (A.shape!=(n,n) or B.shape[1]!=c.shape[1] or np.shape(U)!=(N,n)
            or np.shape(V)!=(N,n) or np.shape(h)!=(N,) or not np.all(np.asarray(h)>0)):
        raise ValueError("bad shape or halfstep")
    S,a,B,h,c,U,V = _dyadic(A.data,B,h,c,U,V)
    rows = [list(zip(A.indices[i:j],a[i:j])) for i,j in zip(A.indptr[:-1],A.indptr[1:])]
    ap = u0 = v0 = np.zeros(n,dtype=object)
    defect = D = L = 0
    beta = Fraction(0)
    for t,q,u,v in zip(h,c,U,V):
        au = np.array([sum(x*u[j] for j,x in row) for row in rows],dtype=object)
        ru = (u-u0)*S-t*(v+v0)
        rv = (v-v0)*S**2+t*(au+ap-2*(B@q))
        # The exact squared local upper bound is sq / (t^2 S^6).
        sq = (ru@ru)*S**4+t*t*(rv@rv)
        d = isqrt(sq)//t
        defect += d+int((t*d)**2<sq)
        D += t*defect**2
        L += t*(u@au+S*(v@v))*S**3
        if D:
            err = isqrt(D)
            err += int(err**2<D)
            lower = isqrt(L)-err
            if lower<=0:
                return None
            beta = max(beta,Fraction(err,lower))
        u0,v0,ap = u,v,au
    return beta


def discrepancy(A,h,U,V,u,v):
    def energy(w,z):
        return np.cumsum(h*np.sum(w*(A@w.T).T+z*z,axis=1))
    r = energy(u,v)
    e = energy(U-u,V-v)
    if np.any(e[r==0]>0):
        return np.inf
    return np.sqrt(np.max(e[r>0]/r[r>0],initial=0.))


def identity():
    rng=np.random.default_rng(321)
    h=rng.uniform(.5,1,32)
    A=np.diag([1.,4.,16.])
    B=rng.normal(size=(3,2))
    c=rng.normal(size=(len(h),2))
    j=np.block([[0*A,np.eye(len(A))],[-A,0*A]])
    q=I=np.eye(6)
    f=np.zeros(6)
    u=[]
    for t,y in zip(h,c):
        s=np.linalg.solve(I-t*j,I+t*j)
        q=s@q
        f=s@f+np.linalg.solve(I-t*j,2*t*np.r_[np.zeros(3),B@y])
        u.append(f)
    a=2.**-10
    H=I-np.linalg.inv(I-a*q)
    for k in (1,2,3):
        ca=np.hstack(Causal(A,B,h,a,k)(c))
        st=np.hstack(Stationary(A,B,h,a)(c,k))
        e=np.max(abs((I-np.linalg.matrix_power(H,k))@np.array(u).T-ca.T))
        eh=np.linalg.matrix_power(H,k)@f
        ep=[]
        for t in h[::-1]:
            ep.append(eh)
            eh=np.linalg.solve(I+t*j,(I-t*j)@eh)
        e2=np.max(abs(st-u+np.array(ep[::-1])))
        print('order',k,'direct state identity errors %.3g %.3g'%(e,e2))
        assert max(e,e2)<1.e-10
    x=np.hstack(Causal(A,B,h,1j*a,1)(c))
    ei=np.max(abs(np.linalg.solve(I+a*a*(q@q),np.array(u).T)-x.T))
    print('imaginary pair direct state identity error %.3g'%ei)
    assert ei<1.e-10


def defect():
    t=.09
    r=1/t-t+1/(2*t)-2*t
    s=2/(r+np.sqrt(r*r+4))
    a=2*t*t*s
    r=np.array([-t,-2*t,s])
    h=(1-r)/(1+r)
    d=np.sum(2*h/(1-h*h))
    print('constructed real collision',h,'alpha %.6g'%a,'log derivative %.3g'%d)
    assert abs(d)<1.e-11
    A=np.diag([1.,4.,16.])
    B=np.ones(3)
    c=np.array([2.**-20,-2.,1.])
    try:
        Causal(A,B,h,a,2)
        raise AssertionError("expected real-root gate")
    except ArithmeticError:
        pass
    U,V=Causal(A,B,h,2.**-13*1j,1)(c)
    cap=bound(A,B,h,c,U,V)
    assert cap is not None and cap<=Fraction(1,10**6)
    print('imaginary pair on collision steps cap %.5g'%float(cap))


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'waveguide'))
    from guide import line,ref
    identity()
    defect()
    rng=np.random.default_rng(79337)
    n,N=24,32
    h=rng.permutation(np.arange(N,2*N)/(2*N))
    B=rng.standard_normal(n)
    histories=[('normal',rng.standard_normal(N)),('tiny',np.r_[2.**-40,np.zeros(N-2),1.]),
               ('last',np.r_[np.zeros(N-1),1.]),('alt',(-1.)**np.arange(N)/h)]
    print('CFL load solver max_relative_prefix exact_check_decimal_display acceptance')
    for pow2 in (12,20):
        A=line(n,pow2)
        cfl=2*max(h)*np.sqrt(max(np.linalg.eigvalsh(A)))
        solvers=[('stationary3',Stationary(A,B,h)),('causal3',Causal(A,B,h)),
                 ('causal2',Causal(A,B,h,2.**-13,2)),('pair',Causal(A,B,h,1j*2.**-13,1))]
        for case,c in histories:
            u,v=ref(A,B,h,c)
            for name,solver in solvers+[('ref64',lambda _: (u,v))]:
                U,V=solver(c)
                cap=bound(A,B,h,c,U,V)
                err=discrepancy(A,h,U,V,u,v)
                if cap is not None:
                    assert err<=float(cap)*1.001+1.e-11,(name,err,float(cap))
                accepted=cap is not None and cap<=Fraction(1,10**6)
                print('%5.0f %-6s %-12s %.4g %s %s'%(cfl,case,name,err,
                       'refusal' if cap is None else '%.4g'%float(cap),accepted),flush=True)


if __name__=='__main__':
    main()
