"""Ball-checked rational Chebyshev sites and cardinal maps for cosine columns."""
import sys,math
from pathlib import Path
from time import process_time_ns as clock
from types import SimpleNamespace as NS
from collections import Counter
from fractions import Fraction
import numpy as np

ROOT=Path(__file__).resolve().parent
LAB=ROOT.parents[1]/'work'/'cycle82'
for path in (LAB/'basis',LAB/'temporal',LAB/'fraction',LAB/'oracle',
             ROOT.parent/'WaveRank',ROOT.parent/'WaveBlock'):
    sys.path.insert(0,str(path))
from rank79 import arb,precision,require

A0=17
B0=2**29
PAD=1.0000001
U=2.**-53

def parameters():
    s=np.exp(1+1.5*np.arange(14))
    return np.repeat(np.sqrt((B0+s)/(A0+s)),[3,2,5,3,15,27,20,27,18,18,16,15,9,19])


def starts(P):
    p,c=np.unique(np.r_[1.,P],return_counts=True)
    target=(np.arange(1+len(P))+.5)*np.pi
    lo=np.zeros_like(target)
    hi=np.full_like(lo,np.pi/2)
    for i in range(55):
        t=(lo+hi)*.5
        f=(2*c)@np.arctan(p[:,None]*np.tan(t))
        lo=np.where(f<target,t,lo)
        hi=np.where(f<target,hi,t)
    return np.tan((lo+hi)*.5)


def split(x):
    u=float(x)
    y=x-u
    v=float(y)
    require(abs(y-v)<arb(2)**-96,'cardinal conversion')
    return u,v


def prepare_sites(P):
    begin=clock()
    require(type(P) is np.ndarray and P.ndim==1 and P.dtype==np.float64 and
            1<=len(P)<=512 and np.all((1.<P)&(P<=8192.)),'scales')
    seed=starts(P)
    K=len(seed)
    Lam=[]
    C=np.empty((K,K))
    E=np.empty_like(C)
    with precision(192):
        p=P.tolist()
        grouped=[(v,m) for v,m in Counter([1.]+p).items()]
        def phase(t):
            return sum((v*t).atan()*(2*m) for v,m in grouped)
        def prime(t):
            return sum((arb(v)*(2*m))/(1+(v*t)**2) for v,m in grouped)
        pi=arb.pi()
        roots=[]
        for j,y in enumerate(seed):
            t=arb(float(y))
            target=pi*(2*j+1)/2
            for _ in range(4):
                t=(t-(phase(t)-target)/prime(t)).mid()
            require(t>0,'time root')
            d=t*2.**-144
            l,r=t-d,t+d
            require(phase(l)<target and phase(r)>target,'phase bracket')
            roots.append(l.union(r))
        middle=clock()
        # Convert from orthogonal rows to the real cosine table.
        table={v:((arb(v)+1)/(arb(v)*2).sqrt(),(arb(v)-1)/(arb(v)*2).sqrt()) for v in set(p)}
        for j,t in enumerate(roots):
            x=(A0+B0*t*t)/(1+t*t)
            require(x>A0 and x<B0 and (not Lam or x>Lam[-1]),'spectral order')
            Lam.append(x)
            weight=2/(prime(t)*(1+t*t))
            angles={v:(t*v).atan()*2 for v in set(p)}
            q=arb(0)
            prev=arb(1)
            acc=weight
            for i,v in enumerate(p):
                f,g=table[v]
                q+=angles[v]
                z=q.cos()
                coeff=(f*z+g*prev)*weight
                C[i,j],E[i,j]=split(acc+g*coeff)
                acc=f*coeff
                prev=z
            C[-1,j],E[-1,j]=split(acc)
    C.flags.writeable=E.flags.writeable=False
    return NS(nodes=tuple(Lam),L=C,lo=E,stats=dict(roots_ns=middle-begin,
               transform_ns=clock()-middle,total_ns=clock()-begin))


def frequencies(nodes,alpha):
    require(type(alpha) in (Fraction,int) and 0<=alpha<=1,'order')
    alpha=Fraction(int(alpha.numerator),int(alpha.denominator))
    w=np.empty((len(nodes),2))
    with precision(160):
        order=arb(alpha.numerator)/(2*alpha.denominator)
        for i,x in enumerate(nodes):
            a=x**order
            if abs(a-1)<=arb(2)**-96:
                # x>=17 and alpha>=0 imply the exact frequency is at least one.
                w[i]=1.,0.
                continue
            y=float(a)
            d=a-y
            z=float(d)
            require(a>=1 and a<2**15 and abs(d-z)<=a*2.**-96 and
                    abs(z)<=2.**-52*y,'frequency rounding')
            w[i]=y,z
    return w


def norms(X):
    return (np.sqrt(np.einsum('ij,ij->j',X,X))+2.**-300)*PAD


def quantize(X,axis):
    _,e=np.frexp(np.max(np.abs(X),axis=axis,keepdims=True))
    e=np.maximum(e,-100)-21
    return np.ldexp(np.rint(np.ldexp(X,-e)),e)


def make_table(orbit,sites):
    """Three products. Each leading 21-bit product has an exact integer sum."""
    t=clock()
    C=orbit.C
    L=sites.L
    require(C.ndim==2 and C.shape[1]==len(L) and 2<=len(L)<=513 and
            np.max(abs(C))<=2**20 and np.max(abs(L))<=2**20,'map range')
    X=quantize(C,1)
    Y=quantize(L,0)
    R=C-X
    S=(L-Y)+sites.lo
    b=clock()
    head=X@Y
    tail=R@Y
    tail+=C@S
    head+=tail
    m=clock()
    cn=norms(C)
    rn=norms(R)
    # Guard conversion of T, formation of its low part, both minor products,
    # final addition and the already bounded spatial errors.
    residual=(rn@abs(Y)+cn@abs(S))*((len(L)+8)*U)*PAD
    residual+=(cn.sum()+1.)*2.**-94
    measured=norms(head)
    charge=orbit.radius@(abs(L)+abs(sites.lo)+2.**-96)
    rad=(charge+residual+U*measured+2.**-260)*PAD
    require(np.isfinite(rad).all(),'map bound')
    head.flags.writeable=False
    return NS(F=head,norm=measured,err=rad,spatial=charge,summation=residual,
              stats=dict(total_ns=clock()-t,split_ns=b-t,products_ns=m-b,check_ns=clock()-m))


if __name__=='__main__':
    from dev82 import proposal
    import basis82
    import scipy.sparse as sp
    p=parameters()
    s=prepare_sites(p)
    z=proposal()
    print(s.stats,'compare proposed L',np.max(abs(s.L-z.L)),'constant',max(abs(s.L.sum(1)-np.eye(len(s.L))[:,0])))
    for alpha in [0,Fraction(1,3),1]:
        t=clock()
        omega=frequencies(s.nodes,alpha)
        print(alpha,clock()-t,omega[0],omega[-1])
    n=640
    lam=np.rint(np.geomspace(17,2**28,n))
    M=sp.diags(lam,format='csr')
    orbit=basis82.fit(M,np.ones(n),p,a=A0,b=B0)
    plan=make_table(orbit,s)
    print(plan.stats,'max',max(plan.err),max(plan.spatial),max(plan.summation),'sums',sum(plan.err),sum(plan.norm))

