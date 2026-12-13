"""Checked two-source solver for the midpoint wave. fit accepts halfsteps."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from time import process_time_ns as tick
from dataclasses import dataclass
from math import sqrt
import numpy as np
from chart81 import lift,lattice,map_history,require
from dual81 import duals,PAD

ROOT=Path(__file__).resolve().parent
LAB=ROOT.parents[1]/'work'/'cycle81'
for path in (ROOT.parent/'WaveShift',LAB/'orbit',LAB/'cells',LAB/'audit',LAB/'direct'):
    sys.path.insert(0,str(path))
import fast80,orbit81,cells81,apply80,march79

U=2.**-53
TOL=1.e-6


def prepare():
    fast80.prepare()
    apply80.prepare()
    orbit81.prepare()


def depth(total,width):
    count=(total+width-1)//width
    return (count-1).bit_length() if width==8 and total>8 else count


def synthesis(X,C,width):
    if width==8 and len(C)>8:
        def reduce(i,k):
            if k==1:return X[:,i:i+8]@C[i:i+8]
            half=k//2
            value=reduce(i,half)
            value+=reduce(i+8*half,k-half)
            return value
        return reduce(0,(len(C)+7)//8)
    z=X[:,:width]@C[:width]
    for r in range(width,len(C),width):
        z+=X[:,r:r+width]@C[r:r+width]
    return z


def combine(fields,scale):
    # Scale separately with exact powers of two, allowing gradual underflow.
    for x in fields:x*=scale
    if len(fields)==1:return fields[0]
    out=np.empty_like(fields[0],dtype=np.complex128)
    out.real=fields[0]
    out.imag=fields[1]
    return out


@dataclass(frozen=True)
class Plan:
    h:np.ndarray
    poles:np.ndarray
    chart:tuple
    u:np.ndarray
    v:np.ndarray
    width:int
    bound:float
    stats:dict

    def evaluate(self,C):
        require(0.<self.bound<=TOL and self.width>0,'uncertified plan')
        t=tick()
        M,N=len(self.poles),len(self.h)
        c,scale=map_history(self.chart,C,N)
        k=tick()
        coef=np.empty((2*M,N*(len(c)//2)))
        rows=np.empty((M,N)) if len(c)>2 else None
        ker=apply80.prepare().coeff80
        for a,cc in enumerate(c):
            i,j=(a%2)*M,(a//2)*N
            block=coef[i:i+M,j:j+N]
            y=block if rows is None else rows
            require(ker(M,N,self.h,self.poles,cc,y)==0,'cell arithmetic')
            if rows is not None:block[:]=y
        t1=tick()
        def assemble(X):
            q=synthesis(X,coef,self.width)
            return combine(np.split(q,len(c)//2,axis=1),scale)
        u,v=assemble(self.u),assemble(self.v)
        require(np.isfinite(u).all() and np.isfinite(v).all(),'field assembly')
        total=u.nbytes+v.nbytes
        work=coef.nbytes+c.nbytes+(0 if rows is None else rows.nbytes)
        if rows is not None or self.width<len(coef):work+=u.nbytes
        if self.width==8:work+=u.nbytes*depth(2*M,8)
        return NS(u=u,v=v,bound=self.bound,stats=dict(chart_ns=k-t,cell_ns=t1-k,
                  assembly_ns=tick()-t1,total_ns=tick()-t,output_bytes=total,work_bytes=work))


def sizes(B,orbits,p,l,H):
    out=[]
    for a,w in enumerate(orbits):
        b2=float(B[:,a]@B[:,a])
        n2=np.minimum(b2/(1.+l*p*p),w.high**2*np.maximum(1.,(p[0]/p)**2))
        L=sqrt(float(p@n2))
        E=sqrt(float(p@(w.err*w.err)))
        u2=np.einsum('ij,ij->j',w.u,w.u)
        v2=np.einsum('ij,ij->j',w.v,w.v)
        F=sqrt(float(p@(H*u2+v2)))
        out.append((E,L,F))
    return (np.array(out)+2.**-300)*PAD


def charges(projection,G,ELF,defect,total,width):
    E,L,F=ELF.T
    path=width+depth(total,width)+2
    gamma=PAD*path*U
    setup=float(G@E)*(1.+defect)*PAD
    cell=float(G@L)*defect*PAD
    mat=float(G@F)*gamma*(1.+defect)*PAD
    bound=(projection+setup+cell+mat+2.**-320)*PAD
    return dict(bound=float(bound),projection=float(projection),setup=setup,cell=cell,
                assembly=mat,path=path,width=width)


def fit(A,raw,h,l=1,upper=2**28,d=3,*,goal=2.5e-7,extra=False,
        reverse=True,rotate=True,budget=7.5e-10,inspect=False):
    t=tick()
    require(type(h) is np.ndarray and h.ndim==1 and h.dtype==np.float64 and
            1<=len(h)<=256 and np.all((h>=2.**-14)&(h<=2.**-3)) and
            max(h)<=64*min(h),'halfstep contract')
    h=h.copy()
    require(type(raw) is np.ndarray and raw.shape==(A.shape[0],2),'source pair')
    require(getattr(A,'dtype',None)==np.float64,'require binary64 CSR')
    A=march79._stiffness(A)
    V,D,W,pow2=lift(A,raw) if rotate else lattice(raw)
    l,H=float(l),float(upper)
    t1=tick()
    rule=fast80.design(h,d,goal=goal)
    p=rule.poles[::-1].copy() if reverse else np.ascontiguousarray(rule.poles)
    defect=cells81.defect(h,p)
    t2=tick()
    orb=orbit81.fit_pair(A,V,p,l,H,budget=budget)
    t3=tick()
    G=duals(A,V,W,pow2,orb,h,p,extra=extra)
    gain=np.min(G,axis=0)
    t4=tick()
    ELF=sizes(V,orb,p,l,H)
    total=2*len(p)
    trials=[]
    for width in dict.fromkeys([total,min(128,total),min(64,total),int(np.ceil(sqrt(total))),min(total,8)]):
        q=charges(rule.bound,gain,ELF,defect,total,width)
        trials.append(q)
        if 0.<q['bound']<=TOL:break
    # Use the shared 3D Fortran allocation without duplicating the basis.
    def joined(key):
        x,y=[getattr(w,key) for w in orb]
        require(x.base is y.base and x.base.flags.f_contiguous and
                x.base.shape==(*x.shape,2) and x.ctypes.data==x.base.ctypes.data and
                y.ctypes.data==x.ctypes.data+x.nbytes,'orbit layout')
        return x.base.reshape((len(x),total),order='F')
    u,v=joined('u'),joined('v')
    stats=dict(lifted=len(D)==5,chart_ns=t1-t,design_ns=t2-t1,orbit_ns=t3-t2,dual_ns=t4-t3,
               costs_ns=tick()-t4,design=rule.stats,orbit=orb[0].stats,
               gains=G.tolist(),ELF=ELF.tolist(),defect=defect,trials=trials,
               n=len(V),N=len(h),M=len(p),bound=q['bound'],width=width,
               retained_bytes=u.nbytes+v.nbytes+p.nbytes+h.nbytes,total_ns=tick()-t)
    if not inspect:require(0.<q['bound']<=TOL,('no uniform certificate',q))
    for a in (h,p,u,v):a.flags.writeable=False
    return Plan(h,p,D,u,v,width,q['bound'],stats)

