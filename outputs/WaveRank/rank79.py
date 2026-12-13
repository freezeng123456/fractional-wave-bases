"""Certificates for repeated-pole wave interpolation. All free optimizers propose only."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from time import process_time_ns as tic
from math import inf,nextafter,isfinite
import numpy as np
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/'work'
LAB=WORK/'cycle79'
for a in (WORK/'cycle63'/'deps',LAB/'filter',LAB/'orbit',LAB/'march',LAB/'paradiag'):
    sys.path.insert(0,str(a))
from flint import arb,ctx
from contextlib import contextmanager


@contextmanager
def precision(bits):
    save=ctx.prec
    ctx.prec=bits
    try:yield
    finally:ctx.prec=save


def larger(a,b):return (a+b+abs(a-b))/2


def require(cond,info):
    if not cond:raise ArithmeticError(info)


def up(v):return nextafter(float(v.upper()),inf)


def check_steps(steps):
    require(type(steps) is np.ndarray and steps.ndim==1 and steps.dtype==np.float64
             and 1<=len(steps)<=256 and np.min(steps)>=2.**-12 and
             np.max(steps)<=2.**-3 and steps.max()<=4.*steps.min(),'time grid')


def contour(steps,h,rho):
    # Enclose in Arb. Frobenius bound for the maximum of the two endpoint matrices.
    check_steps(steps)
    require(steps.min()<=h<=steps.max() and 1.<rho<2.**40,'contour')
    a=arb(float(h))
    p=arb(float(rho))
    t=list(map(arb,steps.tolist()))
    b=[(v-a)/(v+a) for v in t]
    require(all(1-p*abs(q)>0 for q in b),'analyticity')
    total=sum((q/(1-p*abs(q)))**2 for q in b)
    for z in (-p,p):
        trail=arb(0)
        for j in range(1,len(t)):
            q=b[j]
            v=b[j-1]
            y=(z-q)/(1-z*q)
            c=(1-v*q)/((1-z*q)*(1-z*v))
            trail=trail*y*y+c*c/t[j-1]
            total+=t[j]*trail
    return 2*p*total.sqrt()


def propose(x,target):
    # Search 3 references, 96 radii. The upper bound here only estimates the degree.
    a,b=x.min(),x.max()
    refs=[np.sqrt(x.sum()/(1/x).sum()),np.sqrt(a*b),.5*(a+b)]
    pool=[]
    for h in refs:
        h=float(max(a,min(b,h)))
        v=(x-h)/(x+h)
        q=max(abs(v))
        if q==0.:continue
        rho=np.exp(np.linspace(.05,.99,96)*np.log(min(2.**30,1/q)))
        u=rho[:,None]
        w=np.maximum(np.log((u-v)/(1-u*v)).sum(axis=1),
                     np.log((u+v)/(1+u*v)).sum(axis=1))
        # Max off-diagonal times N and the step condition.
        est=w+np.log(2*rho*len(x)*np.sqrt(b/a)*(1+q*q)/(1-rho*q)**2/target)
        m=est/np.log(rho)
        j=np.argmin(m)
        pool.append((m[j],h,float(rho[j])))
    require(len(pool),'empty search')
    return min(pool)


def choose(steps,target=1.25e-7):
    start=tic()
    check_steps(steps)
    require(1.e-14<=target<=5.e-7,'target')
    n=len(steps)
    if steps.min()==steps.max():
        h=float(steps[0])
        M=n+(n%2)
        rho=None
        bound=0.
    else:
        _,h,rho=propose(steps,target)
        with precision(128):
            numer=contour(steps,h,rho)
            den=arb(rho)
            require(numer>0,'circle norm')
            for M in range(n+(n%2),513,2):
                bound=up(numer/(den**M-1))
                if 0.<bound<=target:break
            else:raise ArithmeticError('no alias budget')
    return NS(h=h,rho=rho,M=M,bound=bound,degree_ns=tic()-start,
              width=max(sum(steps/h),sum(h/steps)))


def ratios(steps,h,M,alias):
    """Power, coefficient and input norm ratios, max over all prefixes."""
    check_steps(steps)
    with precision(128):
        x=arb(float(h))
        hi=arb(float(max(steps)))
        lo=arb(float(min(steps)))
        eta=larger(hi/x,x/lo)
        k=(hi/lo).sqrt()
        gain=arb(1)+2*arb(int(M)).sqrt()*eta*k*(1+arb(float(alias))/2)
        # ||tau*c|| ||Q|| <= ||K_t(U)^{-1}|| (1+sqrt(ratio)) ||X||
        inp=larger(hi/x,arb(1))*(1+k)
        return NS(coef=up(gain),inp=up(inp))


def numerical(x,h,M):
    """Diagnostic only, exact formula with unverified linear algebra."""
    from scipy.linalg import solve_triangular
    b=(x-h)/(x+h)
    R=solve_triangular(np.eye(len(b))+np.diag(b[1:],-1),np.diag(b)+np.eye(len(b),k=-1),
                       lower=True,unit_diagonal=True)
    P=np.linalg.matrix_power(R,M)
    E=solve_triangular(np.eye(len(b))-P,P,lower=True)
    return 2*np.linalg.norm(E*np.sqrt(x[:,None]/x),ord=2)


if __name__=='__main__':
    import json
    for n in (32,64,128,256):
        steps=np.random.default_rng(637+n).permutation(1.+np.arange(n)/n)/256.
        z=choose(steps)
        y=ratios(steps,z.h,z.M,z.bound)
        e=numerical(steps,z.h,z.M)
        require(e<z.bound+2.e-13,'check')
        print(json.dumps(dict(n=n,actual=e,**vars(z),**vars(y))))

