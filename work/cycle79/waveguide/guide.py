"""Small outward certificates. Run with work/venv/bin/python -B, ordinary IEEE semantics."""
from fractions import Fraction as F
from math import isqrt
import sys
from pathlib import Path
import decimal as dc
import numpy as np
from scipy.linalg import lu_factor, lu_solve
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'cycle77'/'wave'))
import wave77 as w77
import moment77 as m77

U=F(1,2**53)
S=2**140
def down(x): return F((x*S)//1,S)
def up(x): return -down(-x)
def sqrtlo(x):
    assert x>=0
    return F(isqrt((x*S*S)//1),S)
def sqrtup(x): return sqrtlo(x)+F(1,S) if x else F(0)
def gamma(k): return k*U/(1-k*U)
def exact(x): return np.vectorize(lambda v:F(float(v)),otypes=[object])(x)
def coefficient(x):
    v=float(x)
    if not np.isfinite(v) or abs(F(v)-x)>U*abs(x):
        raise ArithmeticError("unsupported coefficient")
    return v
def norm(x,A=None):
    return sqrtup((x*x if A is None else x*(A@x)).sum())
def mprod(h,hh):
    a,b=[m77.polynomial(t,.75) for t in (h,hh)]
    den=min(sum(b),sum(x*(-1)**j for j,x in enumerate(b)))
    assert den>0
    return up(sum(abs(x-y) for x,y in zip(a,b))/den)
def ratio(h,hh,x):
    r=F(1)
    for a,b in zip(h,hh):
        r*=(1+a*a*x)*(b+F(3,4))**2/((1+b*b*x)*(a+F(3,4))**2)
    return r
def orbit(A,B,t,extra=False,damage=False):
    n=len(B)
    AA,BB,tt=map(exact,(A,B,t))
    u,v=0*B,B.copy()
    eu,ev=0*BB,BB
    Q=[]
    e=eV=eU=F(0)
    prev=None
    for j,(a,h) in enumerate(zip(t,tt)):
        if a!=prev: factor=lu_factor(np.eye(n)+a*a*A)
        prev=a
        p=lu_solve(factor,u+a*v)
        if damage and j==2: p[0]+=1.e-6
        if j==0: witness=exact(p)
        ep=exact(p)
        res=ep+h*h*(AA@ep)-eu-h*ev
        if extra=='refine':
            z=exact(lu_solve(factor,np.array(res,dtype=float)))
            ep=ep-z
            cap=norm(res-z-h*h*(AA@z))
        elif extra:
            z=exact(lu_solve(factor,np.array(res,dtype=float)))
            # Split res=(I+h^2 A)z + remainder. No quality assumption on z.
            cap=sqrtup(norm(z)**2+h*h*norm(z,AA)**2)+norm(res-z-h*h*(AA@z))
        else:
            cap=norm(res)
        d=up(2*cap/h)
        eq=(ep-eu)/h
        Q.append(eq)
        ell=F(float(np.sqrt(2*a)))
        eV+=(ell*(2*e+d)/2)**2
        eU+=(ell*up((2*e+d)/(2*h)))**2
        if extra=='refine':
            u,v=np.array(2*ep-eu,dtype=float),np.array(2*eq-ev,dtype=float)
        else:
            u,v=2*p-u,2*((p-u)/a)-v
        zu,zv=exact(u),exact(v)
        e+=d+sqrtup(norm(zu-(2*ep-eu),AA)**2+norm(zv-(2*eq-ev))**2)
        eu,ev=zu,zv
    return np.array(Q,dtype=object).T,witness,sqrtup(eU),sqrtup(eV)
def transforms(h,t):
    w,d=w77.phase_grid(t)
    l=exact(np.sqrt(2*t))
    s=exact(np.sqrt(2/d))
    W,H,T=map(exact,(w,h,t))
    M=len(t)
    H0=np.empty((M,M),dtype=object)
    ZU=ZV=F(0)
    pu,pv=[],[]
    for i,o in enumerate(W):
        x=o*o
        r=ratio(H,T,x)
        p=s[i]*r
        pu.append(coefficient(p/o))
        pv.append(coefficient(p))
        ZU+=up(p*p/(x*(1+(min(H)*o)**2)))
        ZV+=up(p*p/(1+(min(H)*o)**2))
        y,v=F(0),F(1)
        for k,g in enumerate(T):
            b=g*o
            q=(v-b*y)/(1+b*b)
            H0[i,k]=down(l[k]*s[i]*q)
            y,v=y+2*b*q,2*q-v
    I=np.eye(M,dtype=int).astype(object)
    deficit=norm(I-H0.T@H0)
    assert deficit < F(1,2)
    lower=sqrtlo(1-deficit)-F(M,S)
    assert lower>0
    return w,l,H0,up(1/lower),sqrtup(ZU),sqrtup(ZV),np.array(pu),np.array(pv)
def certify(A,B,h,t,data,extra=False,damage=False):
    w,l,H0,inv,ZU,ZV,pu,pv=data
    Q,x,eU,eV=orbit(A,B,t,extra,damage)
    AA,BB,hh=map(exact,(A,B,h))
    g=down(abs(x@BB)/sqrtup(x@x+max(hh)**2*(x@(AA@x))))
    assert g>0
    tau=2*hh
    rho=max(tau[1:]/tau[:-1])
    band=F(0)
    acc=F(0)
    for a in tau:
        acc+=F(1)/a
        band+=a*acc
    C=up(sqrtup(band)*(1+sqrtup(rho))/g)
    G=np.linalg.solve(np.array(H0.T,dtype=float),np.array((Q*l).T,dtype=float)).T
    GG=exact(G)
    rr=GG@H0-Q*l
    gv,gu=norm(GG),norm(GG,AA)
    M=len(t)
    lam=sqrtup(max(abs(AA).sum(axis=1)))
    sv=norm(rr)+gv*F(M,S)
    su=norm(rr,AA)+gu*F(M,S)
    alpha=up((1+2*gamma(6))**len(h)*(1+gamma(2))-1)
    gam=gamma(2*M)
    both=lambda a,b:up(C*sqrtup((ZU*a)**2+(ZV*b)**2))
    terms=[both(eU*inv,eV*inv),both(su*inv,sv*inv),both(alpha*gu,alpha*gv),
           both(gam*(1+alpha)*lam*gv,gam*(1+alpha)*gv)]
    return sum(terms),list(map(float,terms)),G
def filters(h,data):
    w,l,H0,inv,ZU,ZV,pu,pv=data
    rows=[]
    for a in exact(h):
        S,C,D,E=[],[],[],[]
        for o in exact(w):
            x=a*o
            S.append(coefficient(2*x/(1+x*x)))
            C.append(coefficient((1-x*x)/(1+x*x)))
            D.append(coefficient(2*a*x/(1+x*x)))
            E.append(coefficient(2*a/(1+x*x)))
        rows.append(tuple(map(np.array,(S,C,D,E))))
    return rows,pu,pv

def query(info,G,c):
    rows,pu,pv=info
    if len(c)!=len(rows) or c.dtype!=np.float64 or c.ndim!=1 or not np.all(np.isfinite(c)):
        raise ArithmeticError("unsupported history")
    y=np.zeros_like(pu)
    v=y.copy()
    V,Y=[],[]
    def col(z):
        r=np.zeros(len(G))
        for j in range(len(z)): r+=G[:,j]*z[j]
        return r
    with np.errstate(all='raise'):
        for (s,co,d,e),b in zip(rows,c):
            y,v=(co*y+s*v)+d*b,(co*v-s*y)+e*b
            Y.append(col(pu*y))
            V.append(col(pv*v))
    return np.array(Y),np.array(V)

def ref(A,B,h,c):
    """Independent 90-digit direct tridiagonal midpoint solve."""
    dec=lambda x: dc.Decimal.from_float(float(x))
    dc.getcontext().prec=90
    n=len(B)
    U,V=[],[]
    u,v=[dec(0)]*n,[dec(0)]*n
    for a,b in zip(map(dec,h),map(dec,c)):
        d=[1+a*a*dec(x) for x in np.diag(A)]
        e=[a*a*dec(x) for x in np.diag(A,1)]
        m=[x+a*y+a*a*b*dec(z) for x,y,z in zip(u,v,B)]
        for j in range(1,n):
            f=e[j-1]/d[j-1]
            d[j]-=f*e[j-1]
            m[j]-=f*m[j-1]
        m[-1]/=d[-1]
        for j in range(n-2,-1,-1): m[j]=(m[j]-e[j]*m[j+1])/d[j]
        v=[2*(z-x)/a-y for x,y,z in zip(u,v,m)]
        u=[2*z-x for x,z in zip(u,m)]
        U.append(list(map(float,u)))
        V.append(list(map(float,v)))
    return np.array(U),np.array(V)
def line(n,pow2):
    weights=np.exp2(np.array([pow2 if j%4==1 else (3*j)%7-3 for j in range(n+1)]))
    return np.diag(weights[:-1]+weights[1:]+2.**-8)-np.diag(weights[1:-1],1)-np.diag(weights[1:-1],-1)
def main(N=32):
    rng=np.random.default_rng(79337)
    h=rng.permutation(np.arange(N,2*N)/(2*N))
    beta=(h-.75)/(h+.75)
    z=m77.compress(beta,9)
    t=(.75*(1+z)/(1-z))[::-1].copy()
    eps=mprod(h,t)
    data=transforms(h,t)
    info=filters(h,data)
    print('N',N,'factors',len(set(t)),'R upper',float(eps),'inverse upper',float(data[3]),flush=True)
    n=24
    B=rng.standard_normal(n)
    histories=[(-1.)**np.arange(N)/h,rng.standard_normal(N),np.r_[np.zeros(N-1),1.]]
    for exponent,extra,damage in [(12,False,False),(20,False,False),(20,True,False),(20,'refine',False),(12,False,True)]:
        A=line(n,exponent)
        cap,terms,G=certify(A,B,h,t,data,extra,damage)
        errs=[]
        en=lambda a,b:np.cumsum(h*np.sum(a*(A@a.T).T+b*b,axis=1))
        for c in histories:
            a,b=query(info,G,c)
            u,v=ref(A,B,h,c)
            r=en(u,v)
            if np.any(r==0): assert np.all(en(a-u,b-v)[r==0]==0)
            errs.append(float(np.sqrt(max(en(a-u,b-v)[r>0]/r[r>0]))))
        assert max(errs)<float(eps+cap)
        print('pow2',exponent,'extra',extra,'damage',damage,'CFL',2*max(h)*np.sqrt(max(np.linalg.eigvalsh(A))),
              'orbit setup filters dot',('%.3g '*4)%tuple(terms),'total',float(eps+cap),
              'accept',eps+cap<=F(1,10**6),'empirical',('%.3g '*3)%tuple(errs),flush=True)
    try:
        query(info,G,np.full(N,np.nextafter(0.,1.)))
    except FloatingPointError:
        print("inexact underflow rejected")
    else:
        raise ArithmeticError("subnormal guard failed")
if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 32)
