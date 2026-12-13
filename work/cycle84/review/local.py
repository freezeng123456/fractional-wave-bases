"""Exact local C84 checks for arbitrary proposals and hostile split arithmetic."""
import hashlib
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import sys
import numpy as np
from scipy.sparse import csr_matrix

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'kernel'))
import kernel84

def fingerprint(paths):
    for p in paths:
        print(hashlib.sha256(p.read_bytes()).hexdigest(),p.name)

def f(x):
    return F(float(x))

def model():
    # Bipartite 4+4 weighted coupling with all 5 slots filled. Both endpoints exact.
    H=np.array([[193,191,193,191],[191,193,191,193]]*2)
    G=np.block([[1280*np.eye(4),-H],[-H.T,1280*np.eye(4)]])
    A=csr_matrix(G)
    T=G.astype(int)-512*np.eye(8,dtype=int)
    P=csr_matrix(T.astype(float))
    def apply(x):
        return [sum(int(a)*b for a,b in zip(row,x))/1536 for row in T]
    return A,P,apply

def check(P,N,p,arrays,fail=False):
    ch,cl,uh,ul,z,lo=arrays
    v,w=np.zeros_like(ch),np.zeros_like(ch)
    rr=np.zeros_like(z)
    out=np.zeros(6)
    n=len(ch)
    if not fail:
        C=[f(a)+f(b) for a,b in zip(ch,cl)]
        U=[f(a)+f(b) for a,b in zip(uh,ul)]
        a,b=f(p.real),f(p.imag)
        y=[(f(t.imag)+f(u.imag))/b for t,u in zip(z,lo)]
        x=[f(t.real)+f(u.real)+a*s for t,u,s in zip(z,lo,y)]
        I,J=N(x),N(y)
        g=a*a+b*b
        ru=[t-r+(1+g)*i+2*a*(s-j) for t,r,i,s,j in zip(U,x,I,y,J)]
        rc=[t-2*a*i-s+(1+g)*j for t,i,s,j in zip(C,I,y,J)]
        expected=([t+a*s for t,s in zip(ru,rc)],[b*s for s in rc],
                  [t-4*a*i for t,i in zip(C,I)],[t+4*a*(s-j) for t,s,j in zip(U,y,J)],
                  [s-i-j for s,i,j in zip(y,I,J)],[i+j for i,j in zip(I,J)])
    ret=kernel84.prepare().check84(n,P.indptr.ctypes.data,P.indices.ctypes.data,P.data.ctypes.data,
          float(p.real),float(p.imag),*(t.ctypes.data for t in (*arrays,rr,v,w,out)))
    if fail:
        assert ret!=0
        return
    assert ret==0
    actual=([],[],[f(t)+f(s) for t,s in zip(ch,cl)],[f(t)+f(s) for t,s in zip(uh,ul)],
            list(map(f,v)),list(map(f,w)))
    costs=[]
    for k,(q,r,radius) in enumerate(zip(expected,actual,out)):
        error2=sum((x-y)**2 for x,y in zip(q,r)) if k>1 else sum(x*x for x in q)
        assert error2<=f(radius)**2, (p,k,float(error2),radius)
        sq=error2/f(radius)**2
        costs.append(float((Decimal(sq.numerator)/Decimal(sq.denominator)).sqrt()))
    return costs

def main():
    A,P,N=model()
    rng=np.random.default_rng(240084)
    mode=['trial','cancel','wide','small','solve','zero']
    poles=[.01+.01j,.01+16j,16+.01j,16+16j,.01+1j,.9999999999999999+1.0000000000000002j]
    radius=np.zeros((len(mode),6))
    for ix,label in enumerate(mode):
        for p in poles:
            for rep in range(4):
                scale={'trial':100,'cancel':148,'wide':148,'small':-1018,'solve':0,'zero':0}[label]
                def rand(gap=0):
                    e=rng.integers(-1074,scale+1,size=8) if label=='wide' else scale
                    return np.ldexp(rng.uniform(-1.,1.,8),e-gap)
                def pair():
                    x=rand()
                    if label=='zero':return x*0,x*0
                    return x,np.nextafter(-x,0.) if label=='cancel' else rand(53)
                ch,cl=pair(); uh,ul=pair()
                r,t=pair(); i,j=pair()
                z=r+1j*i; lo=t+1j*j
                if label=='solve':
                    op=np.eye(8)+(p*p-1)*P.toarray()/1536.
                    z=np.linalg.solve(op,uh+p*ch).copy()
                    lo=np.linalg.solve(op,((uh-op@z)+p*ch)+(ul+p*cl)).copy()
                a=(ch,cl,uh,ul,z,lo)
                radius[ix]=np.maximum(radius[ix],check(P,N,p,a))
    print('exact squared norm inequalities checked',len(mode)*len(poles)*4*6)
    print('maximum consumed ratios per [R,I,C,U,V,Z]')
    for label,row in zip(mode,radius):print(label,*['%.11g'%r for r in row])
    for x in (float('inf'),float('nan'),-2.**151):
        a=(np.ones(8),np.ones(8),np.ones(8),np.ones(8),np.ones(8,complex),np.ones(8,complex))
        a[-1][-1]=x
        check(P,N,p,a,True)
    print('invalid split proposals refused',3)
    fingerprint([HERE.parent/'kernel'/x for x in ('kernel84.c','kernel84.py')])
if __name__=='__main__':main()
