"""Arb-checked rational sites and cardinal coefficients for conjugate pairs.

The default spatial order is B,V_1,Z_1,...,V_m,Z_m with
Z=N(x+y), V=y-Z.  normalized=True instead expects B,psi_1,psi_2,...
as defined in PAIR.md.  The input contains only upper-half-plane p's.
"""
import sys
from pathlib import Path
from collections import Counter
from time import process_time_ns as clock
from types import SimpleNamespace as NS

import numpy as np

ROOT=Path(__file__).resolve().parent
for d in ROOT.parents:
    if (d/'outputs'/'FracWave'/'sites82.py').is_file():
        sys.path.insert(0,str(d/'outputs'/'FracWave'))
        break
from sites82 import arb,precision,require,split,frequencies,make_table

A0=512
B0=2048


def starts(P):
    """Non-authoritative binary64 root proposals in log(t)."""
    p,m=np.unique(P,return_counts=True)
    K=2*p.real[:,None]
    g=(p.real**2+p.imag**2)[:,None]
    target=(np.arange(2*len(P)+1)+.5)*np.pi
    lo=np.full_like(target,-24.)
    hi=np.full_like(target,24.)
    for _ in range(58):
        c=(lo+hi)*.5
        t=np.exp(c)
        f=2*np.arctan(t)+(2*m)@np.arctan2(K*t,1-g*t*t)
        lo=np.where(f<target,c,lo)
        hi=np.where(f<target,hi,c)
    return np.exp((lo+hi)*.5)


def prepare_sites(P,*,normalized=False):
    """Split map L+lo has absolute entrywise error < 2^-96.

    Raises ArithmeticError if any interval or conversion check fails.
    Requires serial use of the global flint precision context.
    """
    begin=clock()
    require(type(P) is np.ndarray and P.ndim==1 and P.dtype==np.complex128 and
            1<=len(P)<=256 and np.all((.01<=P.real)&(P.real<=16.)) and
            np.all((.01<=P.imag)&(P.imag<=16.)),'complex scales')
    require(type(normalized) is bool,'normalization switch')
    P=P.copy()
    seed=starts(P)
    n=len(seed)
    Lam=[]
    C=np.empty((n,n))
    E=np.empty_like(C)
    with precision(192):
        p=P.tolist()
        group=Counter(p)
        data={}
        for v,m in group.items():
            u=arb(v.real)
            w=arb(v.imag)
            K=u*2
            g=u*u+w*w
            f,h=(2*K,2*K*g)
            if normalized:
                f,h=f.sqrt(),h.sqrt()
            data[v]=(m,K,g,f,h)

        def phase(t,derivative):
            tt=t*t
            val=t.atan()*2
            if derivative:
                der=2/(1+tt)
            for m,K,g,_,_ in data.values():
                b=K*t
                a=1-g*tt
                val+=(2*m)*arb.atan2(b,a)
                if derivative:
                    der+=(2*m)*K*(1+g*tt)/(a*a+b*b)
            return (val,der) if derivative else val

        roots=[]
        pi=arb.pi()
        for j,y in enumerate(seed):
            t=arb(float(y))
            target=pi*(2*j+1)/2
            for _ in range(4):
                val,der=phase(t,True)
                require(der>0,'phase derivative')
                t=(t-(val-target)/der).mid()
            d=t*2.**-144
            l,r=t-d,t+d
            require(l>0 and phase(l,False)<target and phase(r,False)>target,
                    'phase bracket')
            roots.append(l.union(r))
        middle=clock()

        for j,t in enumerate(roots):
            tt=t*t
            x=A0+(B0-A0)*tt/(1+tt)
            require(x>A0 and x<B0 and (not Lam or x>Lam[-1]),'spectral order')
            Lam.append(x)
            # F=e^(i Phi_prev)/(a-i b).  V+i Z/t=(1+i t)*F.
            table={}
            den=arb(1)
            for v,(m,K,g,f,h) in data.items():
                b=K*t
                a=1-g*tt
                R=1/(a*a+b*b)
                den+=m*K*(1+tt)*(1+g*tt)*R
                table[v]=(2*arb.atan2(b,a),(a-t*b)*R,(b+t*a)*R,f,h)
            require(den>0,'cardinal denominator')
            wt=1/den
            C[0,j],E[0,j]=split(wt)
            angle=arb(0)
            for k,v in enumerate(p):
                phi,d,e,f,h=table[v]
                sine,cosine=angle.sin_cos()
                V=d*cosine-e*sine
                Z=t*(e*cosine+d*sine)
                i=2*k+1
                C[i,j],E[i,j]=split(wt*f*V)
                C[i+1,j],E[i+1,j]=split(wt*h*Z)
                angle+=phi
    C.flags.writeable=E.flags.writeable=False
    return NS(nodes=tuple(Lam),L=C,lo=E,normalized=normalized,
              stats=dict(roots_ns=middle-begin,transform_ns=clock()-middle,
                         total_ns=clock()-begin))
