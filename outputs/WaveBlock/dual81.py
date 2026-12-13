"""From trial velocities to exact source duals and all-prefix gains."""
from math import sqrt
import numpy as np
from chart81 import require
from fractions import Fraction

PAD=1.0000001


def dot(x,y):
    return sum(i*j for i,j in zip(x,y))


def columns(A,raw,exponents,trial):
    # Two 23-bit integer trial vectors. No information from a solver is trusted.
    scales=np.max(abs(trial),axis=0)
    if not np.all((scales>0.) & np.isfinite(scales)): return None
    V=np.rint(trial/scales * 2.**22)
    require(np.max(abs(V))<=2**22,'integer trial')
    W=A@V
    require(np.max(abs(W))<=2**50 and (np.rint(W)==W).all(),'integer action')
    a,b=V.T.astype(np.int64).tolist()
    c,d=W.T.astype(np.int64).tolist()
    t,u=raw
    aa,ab,ba,bb=dot(t,a),dot(t,b),dot(u,a),dot(u,b)
    det=aa*bb-ab*ba
    if not det: return None
    anchor=[(dot(a,a),dot(a,b),dot(b,b)), (dot(c,a),dot(c,b),dot(b,d))]
    G=[]
    for (x,y),k in zip(((bb,-ba),(-ab,aa)),exponents):
        # Norms of V adj(raw.T V)[:,j] times 2^k/det in I and A.
        q=[Fraction((x*x*l+2*x*y*r+y*y*m)<<(2*k),det*det) for l,r,m in anchor]
        require(min(q)>0,'dual SPD')
        G.append([float(v) for v in q])
    return np.array(G)


def gain(h,ab):
    # Adjacent sums acting on zero-extended leading histories.
    vals=np.asarray(ab)
    rho=vals[:,:,0,None]+vals[:,:,1,None]*(h*h)
    tau=2*h
    T=np.cumsum(tau[::-1])[::-1]
    w=rho*(T/h)
    w=np.concatenate([w,np.min(w,axis=0,keepdims=True)])
    y=np.ones_like(w)
    for j in range(7):
        z=w*y
        z[:,:,1:]+=w[:,:,1:]*y[:,:,:-1]
        z[:,:,:-1]+=z[:,:,1:].copy()
        z/=tau
        if j!=6:y=z
    require(np.all((y>=2.**-500)&(z<2.**500)) and np.all(z>0.),'gain range')
    return np.sqrt(np.max(z/y,axis=2))*PAD


def duals(A,V,raw,exponents,orbits,h,p,extra=False):
    trials=[V,np.column_stack([o.v[:,0] for o in orbits])]
    if extra:
        # One-step projection of both velocities at the other extreme.
        r=h.max() if p[0]<sqrt(h.min()*h.max()) else h.min()
        b=(r-p)/(r+p)
        c=(1.-b)*np.r_[1.,np.cumprod(b[:-1])]
        trials.append(np.column_stack([o.v@c for o in orbits]))
    ab=[columns(A,raw,exponents,X) for X in trials]
    require(ab[0] is not None,'singular source dual')
    return gain(h,[q for q in ab if q is not None])

