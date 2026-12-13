"""Fast certified sites for a repeated complex pole pair. See FAST.md."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess,sys,tempfile
from time import process_time_ns as clock
from types import SimpleNamespace as NS

import numpy as np
import sites84 as ref
from sites84 import A0,B0,arb,precision,require,split,frequencies,make_table

ROOT=Path(__file__).resolve().parent

@lru_cache(maxsize=1)
def prepare():
    flag='-dynamiclib' if sys.platform=='darwin' else '-shared'
    with tempfile.TemporaryDirectory(prefix='fastsites84-') as tmp:
        target=str(Path(tmp)/'fastsites84.so')
        subprocess.run(['cc','-O3','-std=c11','-ffp-contract=off','-fno-fast-math',
                        '-fPIC',flag,str(ROOT/'fastsites84.c'),'-o',target,'-lm'],
                       check=True)
        lib=ct.CDLL(target)
    lib.fastsites84.argtypes=[ct.c_int]+[ct.c_void_p]*3
    lib.fastsites84.restype=ct.c_int
    return lib


def seed_split(x,tol):
    u=float(x)
    d=x-u
    v=float(d)
    require(abs(d-v)<tol,'starting coefficient conversion')
    return u,v


def _roots(seed,m,K,g):
    roots=[]
    pi=arb.pi()
    for j,y in enumerate(seed):
        t=arb(float(y))
        target=pi*(2*j+1)/2
        for _ in range(4):
            tt=t*t
            b=K*t
            a=1-g*tt
            val=2*t.atan()+(2*m)*arb.atan2(b,a)
            der=2/(1+tt)+(2*m)*K*(1+g*tt)/(a*a+b*b)
            require(der>0,'phase derivative')
            t=(t-(val-target)/der).mid()
        d=t*2.**-144
        l,r=t-d,t+d
        require(l>0 and 2*l.atan()+(2*m)*arb.atan2(K*l,1-g*l*l)<target and
                2*r.atan()+(2*m)*arb.atan2(K*r,1-g*r*r)>target,'phase bracket')
        roots.append(l.union(r))
    return roots


def prepare_sites(P,*,normalized=False):
    begin=clock()
    require(type(P) is np.ndarray and P.ndim==1 and P.dtype==np.complex128 and
            1<=len(P)<=256 and np.all((.01<=P.real)&(P.real<=16.)) and
            np.all((.01<=P.imag)&(P.imag<=16.)),'complex scales')
    require(type(normalized) is bool,'normalization switch')
    P=P.copy()
    m=len(P)
    n=2*m+1
    with precision(192):
        u=arb(float(P[0].real))
        v=arb(float(P[0].imag))
        K=2*u
        g=u*u+v*v
        if normalized or not np.all(P==P[0]) or not g<=4:
            s=ref.prepare_sites(P,normalized=normalized)
            s.stats.update(total_ns=clock()-begin,fast=False)
            return s
        fun=prepare().fastsites84
        roots=_roots(ref.starts(P),m,K,g)
        middle=clock()
        Lam=[]
        seeds=np.empty((n,14))
        C=np.empty((n,n))
        E=np.empty_like(C)
        rt=arb(2)**-105
        at=arb(2)**-102/m
        for j,t in enumerate(roots):
            tt=t*t
            x=A0+(B0-A0)*tt/(1+tt)
            require(x>A0 and x<B0 and (not Lam or x>Lam[-1]),'spectral order')
            Lam.append(x)
            a=1-g*tt
            b=K*t
            R=1/(a*a+b*b)
            den=1+m*K*(1+tt)*(1+g*tt)*R
            require(den>0,'cardinal denominator')
            wt=1/den
            d=2*K*wt*R
            ar=(a-t*b)*d
            ai=(b+t*a)*d
            gt=g*t
            seeds[j]=(*split(wt),*seed_split((a*a-b*b)*R,rt),
                      *seed_split(2*a*b*R,rt),*seed_split(ar,at),
                      *seed_split(ai,at),*seed_split(gt*ar,at),
                      *seed_split(gt*ai,at))
    ready=clock()
    require(fun(m,seeds.ctypes.data,C.ctypes.data,E.ctypes.data)==0,'rotation')
    require(np.isfinite(C).all() and np.isfinite(E).all(),'finite coefficients')
    C.flags.writeable=E.flags.writeable=False
    return NS(nodes=tuple(Lam),L=C,lo=E,normalized=False,
              stats=dict(roots_ns=middle-begin,seed_ns=ready-middle,
                         rotate_ns=clock()-ready,transform_ns=clock()-middle,
                         total_ns=clock()-begin,fast=True))
