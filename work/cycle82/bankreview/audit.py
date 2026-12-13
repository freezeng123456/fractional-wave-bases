"""Independent a posteriori audit of the default interpolation operator."""
from pathlib import Path
from hashlib import sha256
from time import process_time_ns as clock
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / 'bank'))
import bank82 as bank
from sites82 import prepare_sites as reference,parameters,precision,arb,require,A0,B0


def digest(x):
    return sha256(x.astype('<f8',copy=False).tobytes(order='C')).hexdigest()


def audit(P,sites):
    # The proof uses only the bank's public output and stored binary64 poles.
    # Since lambda(t) and the total phase are strictly increasing, we can
    # independently bracket each root in the *interior* of its returned ball.
    n=len(P)
    require(len(sites.nodes)==n+1 and sites.L.shape==sites.lo.shape==(n+1,n+1),'size')
    maxerr=0.
    t0=clock()
    with precision(256):
        p=list(map(arb,P.tolist()))
        a=arb(A0)
        b=arb(B0)
        target_error=arb(2)**-96
        unique={x:arb(x) for x in P.tolist()}
        counts=[(v,P.tolist().count(x)) for x,v in unique.items()]
        def phase(t):
            return sum(2*m*(v*t).atan() for v,m in counts)+2*t.atan()
        def invert(x):
            return ((x-a)/(b-x)).sqrt()
        factors=[((v+1)/(2*v).sqrt(),(v-1)/(2*v).sqrt()) for v in p]
        for j,X in enumerate(sites.nodes):
            low=X.mid()-X.rad()/2
            high=X.mid()+X.rad()/2
            require(a<low and high<b and X.contains(low) and X.contains(high),('domain',j))
            left,right=invert(low),invert(high)
            angle=(2*j+1)*arb.pi()/2
            require(phase(left)<angle and phase(right)>angle,('root',j))
            t=left.union(right)
            tt=t*t
            # Independently evaluate real cosine-basis expression with
            # square roots and D_j. No Q192 rotations or Q192 weights.
            D=1+sum(m*v*(1+tt)/(1+v*v*tt) for v,m in counts)
            angles={x:2*(t*v).atan() for x,v in unique.items()}
            L=[1/D]+[arb(0) for _ in range(n)]
            phi=arb(0)
            prev=arb(1)
            for i,(x,(f,g)) in enumerate(zip(P.tolist(),factors)):
                phi+=angles[x]
                C=phi.cos()
                q=(f*C+g*prev)/D
                L[i]+=g*q
                L[i+1]+=f*q
                prev=C
            for i,y in enumerate(L):
                e=abs(y-arb(float(sites.L[i,j]))-arb(float(sites.lo[i,j])))
                require(e<target_error,('coefficient',i,j,e))
                u=float(e.upper())
                if u>maxerr:
                    maxerr=u
                    worst=(i,j)
    return dict(root_count=n+1,coef_count=(n+1)**2,max_upper_approx=maxerr,
                ratio_approx=maxerr*2**96,worst=worst,cpu_ns=clock()-t0)


if __name__=='__main__':
    p=parameters()
    bank.prepare()
    s=bank.prepare_sites(p)
    print('source hashes',[(name,sha256((HERE.parent/'bank'/name).read_bytes()).hexdigest())
                           for name in ('bank82.c','bank82.py')])
    print('array hashes',[(name,digest(arr)) for name,arr in [('P',p),('L',s.L),('lo',s.lo)]])
    print('site setup',s.stats)
    print('independent audit',audit(p,s))
    ref=reference(p)
    with precision(256):
        require(all(x.contains(y) for x,y in zip(s.nodes,ref.nodes)),'root comparison')
        distance=max(abs((arb(float(x))-arb(float(y)))+(arb(float(dx))-arb(float(dy)))).upper()
                     for x,y,dx,dy in zip(s.L.flat,ref.L.flat,s.lo.flat,ref.lo.flat))
        print('contains all reference root boxes, max pair distance',distance,'reference setup',ref.stats)
