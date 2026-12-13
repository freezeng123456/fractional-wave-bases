"""Small arithmetic and combinatorial controls. No runtime measurements."""
from pathlib import Path
from fractions import Fraction as Q
from math import sqrt
import random,sys,json
from prefix85 import optimal,schedule,summary,np

LAB=Path(__file__).resolve().parent
sys.path[:0]=[str(LAB.parent/'fft'),str(LAB.parents[2]/'outputs/WaveBlock')]
import fft85
from chart81 import lattice,map_history


def all_covers(E,T):
    n=len(E)
    best=least=float('inf')
    def visit(start,cost,blocks):
        nonlocal best,least
        if start==n:
            best=min(best,blocks)
            least=min(least,cost)
        else:
            for e in range(start,n):
                if cost+E[e]>T[start]:break
                visit(e+1,cost+E[e],blocks+1)
    visit(0,0,0)
    return best,least


def dp():
    rng=random.Random(12208)
    rows=0
    for n in range(1,13):
        for _ in range(200):
            E=sorted(rng.randrange(1,30) for _ in range(n))
            T=sorted(rng.randrange(1,100) for _ in range(n))
            k,u=all_covers(E,T)
            e,t=np.asarray(E,float),np.asarray(T,float)
            b=optimal(e,t)
            if k>n:
                assert b is None
            else:
                assert len(b)==k and sum(E[j-1] for i,j in b)==u
                assert optimal(e,t,k-1) is None
            rows+=1
    e=np.array([2.,8.,9.,29.])
    assert optimal(e,4.*e)==((0,1),(1,4))
    # Hard contrast exercises exact addition. The unit term cannot be
    # silently dropped while deciding feasibility of the second interval.
    e=np.array([1.,2.**500])
    assert optimal(e,e) is None
    print(json.dumps(dict(oracle_cases=rows,greedy_trap='passed',exact_units='passed')))


def solve(q,h=Q(1,64),lam=1024):
    u=v=Q()
    out=[]
    for f in q:
        un=((1-h*h*lam)*u+2*h*v+2*h*h*f)/(1+h*h*lam)
        vn=(-2*h*lam*u+(1-h*h*lam)*v+2*h*f)/(1+h*h*lam)
        out.append((un,vn))
        u,v=un,vn
    return out


def audit():
    n=128
    M=2**45
    B=np.array([[M,M-1],[1,1]],np.int64)
    V,D,_,_=lattice(B)
    assert np.all(np.abs(V)==np.eye(2)/2)
    Y=np.empty((2,2,2,n))
    for i in range(2):
        for a in range(2):
            Y[i,:,a,:]=np.array(solve([Q(V[i,a])]+[0]*(n-1)),float).T
    plan=fft85.fit(Y)
    assert plan.floor==2.**-460
    allzero=np.zeros((4,n))
    r=schedule(allzero,plan.coeff,V,1./64,32.,5.e-7)
    assert not r.fallback and r.charge==0. and r.blocks==()
    for label in ('ordinary','tiny','complex','zero-start'):
        m=4 if label=='complex' else 2
        C=np.zeros((n,2),dtype=np.complex128 if m==4 else np.float64)
        s=0 if label!='zero-start' else 13
        C[s]=[1.,2.] if label=='ordinary' else [2.**-100,-2.**-100]
        C[65]=[1.,1.] if label=='ordinary' else [2.**100,2.**100]
        if label=='complex':
            C[s]+=1j*np.array([-2.**-100,2.**-100])
            C[71]=[1j*2.**86,-1j*2.**86]
        c,scale=map_history(D,C,n)
        r=schedule(c,plan.coeff,summary(V),1./64,32.,5.e-7)
        assert not r.fallback and r.first==s
        assert schedule(c,plan.coeff,V,1./64,32.,5.e-7,cap=len(r.blocks)-1).fallback
        naive=np.array([plan.apply(z) for z in np.split(c,m//2)])
        safe=np.zeros_like(naive)
        for j,k in r.blocks:
            for a,z in enumerate(np.split(c,m//2)):
                t=z.copy()
                t[:,k:]=0.
                safe[a,:,:,j:k]=plan.apply(t)[:,:,j:k]
        assert np.all(safe[:,:,:,:s]==0.)
        x2=[Q() for _ in range(n)]
        e2=[Q() for _ in range(n)]
        n2=[Q() for _ in range(n)]
        for a in range(m//2):
            raw=[C.real,C.imag][a]
            z=c[2*a:2*a+2]
            ids=[(b,j) for b,j in zip(*np.nonzero(z))]
            for i in range(2):
                q=[sum(Q(t)*int(v) for v,t in zip(B[i],r0))/Q(scale) for r0 in raw]
                x=solve(q)
                for j in range(n):
                    for d,g in enumerate((1024,1)):
                        y=sum(Q(Y[i,d,b,j-t])*Q(z[b,t]) for b,t in ids if t<=j)
                        x2[j]+=g*x[j][d]**2
                        e2[j]+=g*(Q(safe[a,i,d,j])-y)**2
                        n2[j]+=g*(Q(naive[a,i,d,j])-y)**2
        ratios=[]
        for a2 in (e2,n2):
            total=ref=peak=Q()
            for u,v in zip(a2,x2):
                total+=u
                ref+=v
                if ref:peak=max(peak,total/ref)
                else:assert total==0.
            ratios.append(sqrt(float(peak)))
        assert ratios[0]<=r.charge<=5.e-7
        assert (len(r.blocks)==1)==(label=='ordinary')
        if label!='ordinary':assert ratios[1]>1.
        print(json.dumps(dict(history=label,slices=r.blocks,upper=r.charge,
                            measured=ratios[0],naive=ratios[1])))
    for m in (2,4):
        for power in (0,20,392):
            C=np.tile(np.exp2(np.linspace(-power,0.,1024)),(m,1))
            r=schedule(C,np.full((2,2),2.e-13),V,1./64,32.,5.e-7)
            assert not r.fallback
            print(json.dumps(dict(chart_rows=m,dynamic_exponent=power,
                                  slices=len(r.blocks),upper=r.charge)))


if __name__=='__main__':
    dp()
    audit()
