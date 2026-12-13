"""Finite schedule certificate via a scalar Laurent quotient and a compressed shift."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/'work'
for p in (ROOT.parent/'WaveRank', WORK/'cycle80'/'apply'):
    sys.path.insert(0,str(p))
from rank79 import arb,precision,NS,up,larger,tic,require,inf,np
from math import sqrt,log,nextafter
from collections import Counter


def validate(x):
    require(type(x) is np.ndarray and x.dtype==np.float64 and x.ndim==1 and
            1<=len(x)<=65536 and np.isfinite(x).all() and 2.**-32<=min(x)<=max(x)<=2.**20,'halfsteps')


def base(x):
    return float(sqrt(min(x)*max(x)))


def factors(x,h):
    return (x-h)/(x+h)


def condition(x,h):
    k=max(x)/min(x)
    q=max(abs(factors(x,h)))
    return sqrt(k)*(1+q)/((1-q)*sqrt(1-q*q))


def ratio_profile(b,r,c):
    # Return per-factor log modulus at z=r exp(i theta), c=cos theta.
    b=np.asarray(b)
    u=r*b
    return .5*np.log1p(((r*r-1)*(1-b*b))/((1-u)**2+2*u*(1-c)))


def union_profiles(b,r,c):
    # Proposal only. Limit the working set on long schedules.
    out=np.zeros((len(r),len(c)))
    for j in range(0,len(b),256):
        out+=np.sum(ratio_profile(b[None,None,j:j+256],r[:,None,None],c[None,:,None]),axis=2)
    return out


def enclose(x,poles,h,rho,goal,levels=12):
    """Adaptive log-chord upper on the full circle. The input is represented binary64."""
    t=tic()
    validate(x)
    validate(poles)
    require(0.<goal<1. and 1.<rho<=2.**32 and min(x)<=h<=max(x),'parameters')
    nx,ny=Counter(x.tolist()),Counter(poles.tolist())
    if not (nx-ny):return NS(bound=0.,calls=0,cert_ns=tic()-t)
    with precision(128):
        a=arb(float(h))
        r=arb(float(rho))
        low,high=arb(float(min(x))),arb(float(max(x)))
        q=larger((a-low)/(a+low),(high-a)/(high+a))
        cond=(high/low).sqrt()*(1+q)/((1-q)*(1-q*q).sqrt())
        def terms(mult):
            items=[]
            for v,m in mult.items():
                b=(arb(v)-a)/(arb(v)+a)
                require(r*abs(b)<1,'pole in annulus')
                items.append(((1-b*r)**2,2*b*r,(r*r-1)*(1-b*b),m))
            return items
        act,rep=terms(nx-ny),terms(ny-nx)
        # Log modulus squared on endpoints or a supporting tangent at the midpoint.
        def evaluate(seq,c,derivative=False):
            ratio=arb(1)
            d=arb(0)
            for A,B,L,m in seq:
                v=A+B*(1-c)
                require(v>0,'denominator')
                y=(v+L)/v
                ratio*=y if m==1 else y**m
                if derivative:d+=m*B*L/(v*(v+L))
            return ratio.log(),d
        limit=2*(arb(float(goal))*r/cond).log()
        left,_=evaluate(act,arb(-1))
        right,_=evaluate(act,arb(1))
        stack=[(-1.,1.,left,right,0)]
        peak=None
        cost=0
        while stack:
            l,u,fl,fu,depth=stack.pop()
            m=(l+u)/2
            g,d=evaluate(rep,arb(m),True)
            cost+=1
            ub=larger(fl-g+d*(m-l),fu-g-d*(u-m))
            if ub>limit or not ub<limit:
                if depth>=levels:
                    return NS(bound=inf,calls=cost,cert_ns=tic()-t)
                fm,_=evaluate(act,arb(m))
                if fm-g>limit:
                    return NS(bound=inf,calls=cost,cert_ns=tic()-t)
                stack.extend([(l,m,fl,fm,depth+1),(m,u,fm,fu,depth+1)])
                continue
            ub=ub.upper()
            if peak is None or ub>peak:peak=ub
        bound=up(cond/r*(peak/2).exp())
    require(0.<bound<inf,'output range')
    return NS(bound=bound,calls=cost,cert_ns=tic()-t)


def dense(x,poles,h):
    """Small diagnostic. No numerical guarantee."""
    from scipy.linalg import solve_triangular,svdvals
    n=len(x)
    b=factors(x,h)
    a=np.sqrt(1-b*b)
    S=np.eye(n,k=-1)
    I=np.eye(n)
    H=I+b[:,None]*S
    R=solve_triangular(H,np.diag(b)+S,lower=True,unit_diagonal=True)
    V=H/(a[:,None]*np.sqrt(x[None,:]))
    C=I
    for s,m in Counter(factors(poles,h).tolist()).items():
        G=solve_triangular(I-s*R,R-s*I,lower=True)
        C=np.linalg.matrix_power(G,m)@C
    E=C*np.sqrt(x[:,None]/x[None,:])
    K=solve_triangular(V.T,(V@E).T,lower=False).T
    low=np.sqrt(x[::-1].cumsum()[::-1]/x.sum())[:,None]*K
    return NS(physical=svdvals(E)[0],compressed=svdvals(K)[0],
              impulse=svdvals(low)[0],cond=np.linalg.cond(V))

