"""Bounds on the leading spatial dimension per step for a known halfstep schedule.

All LP and support proposals are untrusted. Use the positive scalar checks.
"""
from pathlib import Path
import sys,json,math
import numpy as np
from scipy.optimize import linprog
from types import SimpleNamespace as NS
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'WaveRank'))
from rank79 import arb,precision,require,tic

GUARD=1.0000001


def positive(u):
    v=float(u)
    require(2.**-200<v<2.**200 and abs(u-v)<u*2.**-50,'positive conversion')
    return v


def kernel(t,p):
    z=t[:,None]*p
    return 2*z/(1.+z*z)


def factor(r):
    # exp(r)<=1/(1-r), 0<=r<1
    require(0<=r<.05,'large mesh')
    return GUARD/(1.-r)


class Profile:
    """Compute max_alpha alpha mean(sech(log(h)+alpha*x)) by a running maximum."""
    def __init__(self,h,L=17,H=2**28,ny=4096):
        require(type(h) is np.ndarray and h.dtype==np.float64 and h.ndim==1 and
                1<=len(h)<=2048 and np.all((h>=2.**-14)&(h<=.125)),'schedule')
        require(type(L) is int and type(H) is int and 17<=L<H<=2**29 and
                type(ny) is int and 32<=ny<=16384,'interval')
        self.h=h.copy()
        self.L,self.H,self.ny=L,H,ny
        with precision(128):
            self.a=arb(L).log()/2
            self.b=arb(H).log()/2
            self.span=self.b-self.a
            # a>=1.416, b<=10.06. Only y in [1,x] can maximize.
            self.y=np.array([positive(1+arb(10)*j/ny) for j in range(ny+1)])
            e=np.array([positive((1+arb(10)*j/ny).exp()) for j in range(ny+1)])
        self.g=np.maximum.accumulate(self.y*self.mean(e))
        self.slack=factor(.25*(10./ny)**2)

    def mean(self,e):
        # Limit the size of temporary work arrays.
        chunks=np.array_split(e,max(1,(len(e)*len(self.h)+524287)//524288))
        return np.concatenate([np.mean(kernel(x,self.h),axis=1) for x in chunks])

    def maximum(self,x,ex):
        j=np.searchsorted(self.y,x,side='right')-1
        return np.maximum(self.mean(ex),self.g[j]/x)

    def volume(self,n=2048):
        require(type(n) is int and 64<=n<=16384,'volume mesh')
        with precision(128):
            dx=self.span/n
            x=[self.a+dx*j for j in range(n+1)]
            z=np.array([positive(v) for v in x])
            e=np.array([positive(v.exp()) for v in x])
            f=self.maximum(z,e)
            h=positive(dx)
            length=positive(self.span)
            pi=positive(arb.pi())
        T=h*(.5*(f[0]+f[-1])+f[1:-1].sum())
        # The envelope plus x^2/2 is convex. Bound trapezoidal bias on either side.
        err=GUARD*(length+2.)*.125*h*h
        return max(0.,(T/GUARD-err)/pi/GUARD),(T*self.slack+err)/pi*GUARD

    def grid(self,n,mode):
        require(type(n) is int and 16<=n<=16384,'grid')
        with precision(128):
            if mode=='p':
                step=self.span/n
                p=np.array([positive((step*j).exp()) for j in range(n+1)])
                return NS(p=p,d=positive(step))
            step=(self.span+1)/n
            a=-self.span-.5
            t=[(a+step*j).exp() for j in range(n+1)]
            x=[((self.L+self.H*u*u)/(1+u*u)).log()/2 for u in t]
            v=[positive(u) for u in x]
            e=[positive(u.exp()) for u in x]
            g=[positive((self.H-self.L)*u*u/((self.L+self.H*u*u)*(1+u*u))) for u in t]
            t=np.array([positive(u) for u in t])
            f=np.array(g)*self.maximum(np.array(v),np.array(e))
            return NS(t=t,f=f,d=positive(step))

    def propose(self,rows=360,cols=160):
        z=self.grid(rows,'z')
        p=self.grid(cols,'p')
        K=kernel(z.t,p.p)
        obj=linprog(np.ones(len(p.p)),A_ub=-K/z.f[:,None],b_ub=-np.ones(len(z.t)),
                    method='highs',options={'dual_feasibility_tolerance':1.e-9,
                                            'primal_feasibility_tolerance':1.e-9})
        require(obj.success,('LP',obj.message))
        primal=obj.x
        dual=-obj.ineqlin.marginals/z.f
        I,J=primal>1.e-11,dual>1.e-11
        return NS(p=p.p[I],w=primal[I],t=z.t[J],dual=dual[J],f=z.f[J],
                  discrete=obj.fun,rows=rows,cols=cols)

    def verify(self,design,n=4096):
        # Recompute all RHS values at the represented positive abscissae.
        p,w,t,d=design.p,design.w,design.t,design.dual
        require(all(type(v) is np.ndarray and v.dtype==np.float64 and v.ndim==1 and
                    1<=len(v)<=2048 and np.all((v>=2.**-90)&(v<=2.**90)) for v in (p,w,t,d))
                and p.shape==w.shape and t.shape==d.shape,'design')
        require(min(p)>=1. and max(p)<=8192. and np.all((t>=2.**-18)&(t<=2.)),'locations')
        with precision(128):
            top=(arb(self.H)/self.L).sqrt()
            # Clip by an inward ulp when the right endpoint rounded up.
            p=np.minimum(p,math.nextafter(float(top),-math.inf))
            require(arb(float(max(p)))<=top and min(p)>=1.,'pole range')
            ux=[arb(y) for y in t.tolist()]
            X=[((self.L+self.H*y*y)/(1+y*y)).log()/2 for y in ux]
            f=self.maximum(np.array([positive(v) for v in X]),np.array([positive(v.exp()) for v in X]))
            f*=np.array([positive((self.H-self.L)*y*y/((self.L+self.H*y*y)*(1+y*y))) for y in ux])
        z=self.grid(n,'z')
        test=self.grid(n,'p')
        ratio=max(z.f/(kernel(z.t,p)@w))
        ratio*=factor(4.5*z.d*z.d/8)*self.slack*GUARD
        cost=max(kernel(t,test.p).T@d)*factor(test.d*test.d/8)*GUARD
        weights=w*ratio*GUARD
        dual=d/cost/GUARD
        lo=float(dual@f)/GUARD
        with precision(192):
            hi=math.nextafter(float(sum(map(arb,weights.tolist())).upper()),math.inf)
        require(0<lo<=hi,'interval')
        return NS(low=lo,high=hi,p=p,weights=weights,scale=ratio,
                  dual_scale=cost,dual=dual)


def cases():
    return [('broad',np.geomspace(.0006,.03,96),17,2**28),
            ('single',np.full(32,1./64),17,2**28),
            ('narrow',np.array([1./52]),338,1196),
            ('matched',np.array([1./64]),512,2048)]


if __name__=='__main__':
    for name,h,L,H in cases():
        t=tic()
        profile=Profile(h,L,H)
        v=profile.volume()
        y=profile.propose()
        z=profile.verify(y)
        print(json.dumps(dict(name=name,V=v,lower=z.low,upper=z.high,strict=z.low-v[1],
            n_support=len(z.p),p=z.p.tolist(),w=z.weights.tolist(),td=y.t.tolist(),
            dual=z.dual.tolist(),elapsed_ms=(tic()-t)*1.e-6)))

