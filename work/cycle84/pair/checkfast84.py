"""Fast coefficient checks against separate complex Cayley factors, plus CPU cost."""
from time import perf_counter_ns
import numpy as np
from fastsites84 import prepare,prepare_sites,ref,precision,arb,A0,B0
from flint import acb

def power(z,k):
    w=acb(1)
    while k:
        if k&1:
            w*=z
        z*=z
        k>>=1
    return w

def mode(x,p):
    t=((x-A0)/(B0-x)).sqrt()
    it=acb(0,t)
    a=(1+it*p)/(1-it*p)
    b=(1+it*p.conjugate())/(1-it*p.conjugate())
    return t,it,a*b

def check(p,m):
    P=np.repeat(complex(p),m)
    s=prepare_sites(P)
    assert s.stats['fast']
    with precision(352):
        p=acb(p.real,p.imag)
        h2=p.real*p.real+p.imag*p.imag
        err=0.
        for j,x in enumerate(s.nodes):
            for y,sign in [(x.lower(),1),(x.upper(),-1)]:
                t,it,r=mode(y,p)
                v=(1+it)/(1-it)*power(r,m)
                assert v.real*((-1)**j)*sign>0
            t,it,r=mode(x,p)
            wt=1/(1+2*m*(1+t*t)*(p/(1+p*p*t*t)).real)
            A=wt*4*p.real*(1+it)/(1-it*p)/(1-it*p.conjugate())
            actual=[wt]
            for k in range(m):
                if k%8==0:
                    a=A*power(r,k)
                else:
                    a*=r
                actual.extend((a.real,h2*t*a.imag))
            for i,q in enumerate(actual):
                e=abs(q-arb(float(s.L[i,j]))-float(s.lo[i,j]))
                assert e<arb(2)**-96
                err=max(err,float(e.upper()))
        print('m=%d p=%s maximum_enclosure=%.7g'%(m,P[0],err))

def bench(P):
    for make in (prepare_sites,ref.prepare_sites):
        dt=[]
        for _ in range(7):
            dt.append(make(P).stats['total_ns']*1.e-6)
        print(make.__module__,'ms CPU',np.round(dt,3),'median',round(np.median(dt),3))

if __name__=='__main__':
    begin=perf_counter_ns()
    prepare()
    print('compile wall ms',round((perf_counter_ns()-begin)*1.e-6,3))
    bench(np.repeat(1.0487591+.7167706j,137))
    for p,m in ((1+1j,1),(.01+.01j,8),(1.875+.125j,24),
                (1.0487591+.7167706j,137),(.01+1.99j,256)):
        check(p,m)
    for q in (np.array([1+1j,1+2j]),np.repeat(.01+16j,2)):
        assert not prepare_sites(q).stats['fast']
    print('mixed and out-of-range fast menus delegated to Arb reference')
