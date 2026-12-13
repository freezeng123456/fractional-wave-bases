"""Independent decimal and rational checks for the two-stage tree."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
import json
import numpy as np
from check86 import samples
import blocks86 as b


def exercise(P,sigma,T):
    n,N=P.shape
    out=b.solve(P,sigma)
    c=b.coeff(N,sigma)
    assert out.rel==c.rel and out.floor==c.floor
    s,h=T(float(sigma)),T(1)/64
    rel,floor=T(c.rel),T(c.floor)
    worst=0.
    for i in range(n):
        u=v=err2=norm2=T(0)
        for j in range(N):
            p,uh,vh=(T(float(a[i,j])) for a in (P,out.u,out.v))
            u=(u+h*(p+v))/(1+h*s)
            v=p-s*u
            norm2 += p*p
            err2 += s*s*(uh-u)**2+(vh-v)**2
            if norm2==0: assert err2==0
            bound2=rel*rel*norm2+floor*floor
            assert err2<=bound2,(i,j,sigma)
            worst=max(worst,float(err2/bound2)**.5)
    return dict(n=n,N=N,sigma=float(sigma),arithmetic=T.__name__,
                tested=n*N,rel=out.rel,max_ratio=worst)


def main():
    b.prepare()
    records=[]
    with localcontext() as context:
        context.prec=140
        for N,T,shifts in (
            (33,F,[1,64,16384]),
            (1536,D,[1,3.7,np.nextafter(64.,0),64,128,2048,16384]),
            (1535,D,[4,np.nextafter(64.,100),11283.123,16384])):
            for s in shifts:
                result=exercise(samples(N),s,T)
                print(json.dumps(result),flush=True)
                records.append(result)
        # Prefix invariance must also hold when switching block lengths.
        for s in (1.,3.7,64.,16384.):
            P=samples(1536)
            full=b.solve(P,s)
            for j in range(1,1537):
                part=b.solve(P[:,:j],s)
                assert np.array_equal(part.u,full.u[:,:j])
                assert np.array_equal(part.v,full.v[:,:j])
    print(json.dumps(dict(tested=sum(r['tested'] for r in records),
                          max_ratio=max(r['max_ratio'] for r in records),
                          invariant_shapes=4*1536)))


if __name__=='__main__': main()
