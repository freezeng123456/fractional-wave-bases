"""Development only. Run from this directory, without held data."""
from decimal import Decimal as D,getcontext
from fractions import Fraction
import numpy as np
from scipy.sparse import block_diag
import real84 as r
from real84 import arb,precision
getcontext().prec=100


def problem():
    blocks=[(512,2048),(513,2047),(512,512),(2048,2048),(514,1024),
            (1023,1025),(1280,1280),(512,2046),(1024,2048),(1536,2048)]
    A=block_diag([np.array([[x+y,x-y],[x-y,x+y]],float)/2
                  for x,y in blocks],format='csr')
    A.eliminate_zeros()
    v=np.random.default_rng(84).uniform(-1.,1.,len(blocks)*2)
    v[:6]=[1.,-1.,-2.**-100,2.**-600,-2.**-1074,-.5]
    V=np.column_stack([v,np.nextafter(v,0.)])
    return A,V,blocks


def integer_check(A,c):
    # Full arbitrary-precision replay, including signs and low limbs.
    z=[int(x*2.**94) for x in c[:,0]]
    w=[0]*len(c)
    for i in range(1,c.shape[1]):
        y=[(1280*z[j]-sum(int(A.data[t])*z[A.indices[t]] for t in
             range(A.indptr[j],A.indptr[j+1])))//(768 if i==1 else 384)-w[j]
             for j in range(len(c))]
        assert np.array_equal(np.array(y,dtype=float)*2.**-94,c[:,i])
        w,z=z,y


def modal(A,V,blocks,scale,m):
    orbits,_=r.pair(A,V,np.full(m,scale))
    worst=0.
    for j,o in enumerate(orbits):
        if scale==1.:integer_check(A,o.C)
        err=[D(0) for i in range(m)]
        for k,(a,b) in enumerate(blocks):
            x,y=map(D,V[2*k:2*k+2,j])
            for l,sign in [(a,1),(b,-1)]:
                f,g=D(l-512).sqrt()*D(scale),D(2048-l).sqrt()
                c,s=(g*g-f*f)/(f*f+g*g),2*f*g/(f*f+g*g)
                h,t=(x+sign*y)/2,D(0)
                for i in range(m):
                    h,t=h*c-t*s,h*s+t*c
                    v,w=map(D,o.C[2*k:2*k+2,i+1])
                    err[i]+=2*(h-(v+sign*w)/2)**2
        ratio=max(float(u.sqrt()/D(v)) for u,v in zip(err,o.radius[1:]))
        assert ratio<=1
        worst=max(worst,ratio)
    print('modal',scale,m,'max ratio',worst,'max radius',
          max(max(o.radius) for o in orbits),flush=True)


def sites(scale,m):
    site=r.prepare_sites(np.full(m,scale))
    for a in (0,Fraction(3,7),Fraction(1,2**128),1):
        assert np.isfinite(r.frequencies(site.nodes,a)).all()
    with precision(384):
        p=arb(scale)
        pi=arb.pi()
        maxerr=0.
        js=range(m+1) if m<=40 else (0,1,2,m//7,m//2,m-2,m-1,m)
        for j in js:
            x=site.nodes[j]
            t=((x-512)/(2048-x)).sqrt().mid()
            target=pi*(2*j+1)/2
            def F(t):
                return 2*(t.atan()+m*(p*t).atan())-target
            for _ in range(4):
                der=2*(1/(1+t*t)+m*p/(1+(p*t)**2))
                t=(t-F(t)/der).mid()
            d=t*2.**-330
            assert F(t-d)<0 and F(t+d)>0
            t=(t-d).union(t+d)
            ref=(512+2048*t*t)/(1+t*t)
            assert x.overlaps(ref)
            w=1/(1+m*p*(1+t*t)/(1+(p*t)**2))
            h,g=(p+1)/(2*p).sqrt(),(p-1)/(2*p).sqrt()
            phi=2*(p*t).atan()
            coeff=[w]+[arb(0) for _ in range(m)]
            for i in range(1,m+1):
                y=w*(h*(i*phi).cos()+g*((i-1)*phi).cos())
                coeff[i]+=h*y
                coeff[i-1]+=g*y
            for i,v in enumerate(coeff):
                err=abs(v-float(site.L[i,j])-float(site.lo[i,j]))
                assert err<arb(2)**-96
                maxerr=max(maxerr,float(err.upper()))
        print('sites',scale,m,'columns checked',len(js),'max split error',maxerr,flush=True)


if __name__=='__main__':
    r.prepare()
    A,V,blocks=problem()
    for p,m in [(1.,1),(1.,29),(1.,512),(float(np.nextafter(1.,2.)),512),
                (1.3333333333333333,29),(float(np.nextafter(2.,1.)),512)]:
        modal(A,V,blocks,p,m)
        sites(p,m)
    for p in (np.empty(0),np.ones(513),np.array([1.,1.1]),np.array([np.nan]),
              np.array([2.]),np.array([.999]),np.ones(3,dtype=np.float32)):
        for f in (r.prepare_sites,lambda p:r.pair(A,V,p)):
            try:f(p)
            except ArithmeticError:pass
            else:raise AssertionError('scale guard')
    print('bad scales rejected')
