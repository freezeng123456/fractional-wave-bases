"""Minimum-call prefix certificates for real or complex normalized C81 chart inputs.

FFT absolute charge only, relative to the exact discrete wave norm. The caller
separately charges formation of the impulse kernel and input chart rounding.
See PREFIX.md. No field-sized array is read in the per-query check.
"""
from dataclasses import dataclass
from types import SimpleNamespace as NS
from math import sqrt, isfinite
import numpy as np

PAD=1.+2.**-27
FLOOR=2.**-460


def require(ok,why):
    if not ok:raise ArithmeticError(why)


@dataclass(frozen=True)
class Summary:
    """Positive lower enclosures of (1-|cos(V0,V1)|)||V_a||^2."""
    weights:tuple


def summary(V):
    # The C81 chart already proves cosine <= 1/2. Estimate it more sharply,
    # allowing absolute summation error on either sign of the cross moment.
    require(type(V) is np.ndarray and V.dtype==np.float64 and V.ndim==2 and
            V.shape[1]==2 and 2<=len(V)<=8192 and np.all(np.abs(V)<=1.),'chart')
    g=V.T@V
    v=g.diagonal()
    require(np.all((v>=.2499)&(v<=8193.)),'source norm')
    cos=min(.5,abs(float(g[0,1]))/sqrt(float(v[0]*v[1]))+2.**-30)
    return Summary(tuple(float(x)*(1.-cos)/PAD for x in v))


def exact_units(x,y):
    """Dyadic integers with one common unit for exact DP comparisons."""
    a=[v.as_integer_ratio() for v in x.tolist()]
    b=[v.as_integer_ratio() for v in y.tolist()]
    p=max(max(d for _,d in z) for z in (a,b)).bit_length()
    return tuple([k<<(p-d.bit_length()) for k,d in z] for z in (a,b))


def optimal(E,T,cap=None):
    """Minimum disjoint output intervals for nondecreasing positive E,T.

    The interval [s,e) takes a prefix FFT, costing squared absolute error
    E[e-1]. Each interval must end with total squared charge <= T[s].
    Only the DP after a failed one-call test uses arbitrary-size integers.
    """
    n=len(E)
    if cap is None:cap=n
    if cap<1:return None
    if E[-1]<=T[0]:return ((0,n),)
    if cap==1:return None
    e,t=exact_units(E,T)
    # Minimum cumulative squared charge and minimum call count are BOTH
    # nondecreasing by truncation, and the first feasible predecessor
    # therefore attains BOTH objectives. One moving pointer suffices.
    best=[0]
    parent=[-1]
    calls=[0]
    s=0
    for i,v in enumerate(e,1):
        while s<i and best[s]+v>t[s]:
            s+=1
        if s==i or calls[s]>=cap:return None
        best.append(best[s]+v)
        parent.append(s)
        calls.append(1+calls[s])
    i=n
    out=[]
    while i:
        j=parent[i]
        out.append((j,i))
        i=j
    return tuple(reversed(out))


def envelopes(C,coeff,V,h,maxfreq,*,floor=FLOOR):
    """Offset of first nonzero row, then upper error² and lower energy²."""
    h=float(h)
    w=float(maxfreq)
    coeff=np.asarray(coeff,dtype=np.float64)
    require(2.**-14<=h<=1./64. and 1.<=w<=2.**15 and
            coeff.shape==(2,2) and np.all((coeff>=0)&(coeff<=2.**220)) and
            FLOOR<=floor<=1.,'FFT certificate data')
    require(type(C) is np.ndarray and C.dtype==np.float64 and C.ndim==2 and
            C.shape[0] in (2,4) and 1<=C.shape[1]<=1536,'lifted C')
    n=C.shape[1]
    mag=abs(C)
    require(np.all(((mag>=2.**-392)&(mag<=1.))|(C==0.)),'normalized component')
    q=C*C
    if len(C)==4:q=q[:2]+q[2:]
    active=np.flatnonzero(q[0]+q[1])
    if len(active)==0:return n,None,None
    s=int(active[0])
    q=q[:,s:]
    S=np.sqrt(np.cumsum(q,axis=1))
    # Triangle in the real/imaginary product space. A per-field additive
    # allowance floor holds separately on each real path.
    e=coeff@S+2.*floor
    E=((w*e[0])**2+e[1]**2)*PAD
    # The Gram lower bound uses only positive terms. Every other increment
    # acts on disjoint pairs of states. The first consumes just one state.
    v=V if isinstance(V,Summary) else summary(V)
    m=np.asarray(v.weights)
    require(m.shape==(2,) and np.all((m>=.12)&(m<=8193.)),'summary')
    z=(m@q)*((2.*h)**2/(2.*(1.+(h*w)**2)*PAD))
    z[0]*=2.
    L=np.empty_like(z)
    even=np.cumsum(z[::2])
    odd=np.cumsum(z[1::2])
    L[0]=even[0]
    L[1::2]=np.maximum(even[:len(odd)],odd)
    L[2::2]=np.maximum(even[1:],odd[:len(even)-1])
    # Monotonicity even if the supplied positive product uses different
    # accumulation paths for adjacent entries.
    np.maximum.accumulate(E,out=E)
    np.maximum.accumulate(L,out=L)
    require(E[0]>0. and L[0]>0. and isfinite(E[-1]) and isfinite(L[-1]),'envelopes')
    return s,E,L


def schedule(C,coeff,V,h,maxfreq,budget,*,cap=None,floor=FLOOR):
    """Return blocks ((start,end),...), zero-based half-open.

    On each block, FFT the FULL prefix C[:,:end] padded on the right by
    zeros to length N. Retain only output rows start:end. Never add blocks.
    Return fallback=True if the budget or call limit cannot be met.
    """
    budget=float(budget)
    require(isfinite(budget) and budget<=1.,'budget')
    require(cap is None or type(cap) is int and cap>=0,'FFT call limit')
    s,E,L=envelopes(C,coeff,V,h,maxfreq,floor=floor)
    reject=NS(blocks=(),fallback=True,charge=None,first=s)
    if E is None:return NS(blocks=(),fallback=False,charge=0.,first=s)
    if budget<2.**-60:return reject
    T=L*(budget*budget/(PAD*PAD*PAD))
    blocks=optimal(E,T,cap)
    if blocks is None:return reject
    total=ratio=0.
    for i,j in blocks:
        total+=float(E[j-1])
        ratio=max(ratio,total/float(L[i]))
    charge=sqrt(ratio)*PAD
    require(0.<charge<=budget,'FFT budget')
    return NS(blocks=tuple((i+s,j+s) for i,j in blocks),fallback=False,charge=charge,first=s)
