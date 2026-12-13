"""Development stress cases, never uses reserved files."""
import sys
from pathlib import Path
import apply80
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'outputs'/'WaveRank'))
from pilot79 import case
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'cycle79'/'orbit'))
from check79 import controls
from scipy.sparse import diags

def cases():
    for name,A,b,_,H in controls():
        yield name,A,b,H
    d=case(13,8,.001)
    yield 'grid',d.A,d.B,d.upper
    x=np.ones(len(d.B))
    yield 'grid-low',d.A,x/np.linalg.norm(x),d.upper
    A=diags([1.,17.,2.**28-1.],format='csr')
    yield 'diagonal',A,np.array([0.,0.,1.]),2**28-1
    n=32
    w=(2.**26-1.)*np.ones(n-1)
    A=diags([-w,np.r_[w,0]+np.r_[0,w]+1.,-w],[-1,0,1],format='csr')
    yield 'flat',A,np.ones(n)/np.sqrt(n),2**28
    yield 'zigzag',A,(-1.)**np.arange(n)/np.sqrt(n),2**28

def run():
    apply80.prepare()
    rng=np.random.default_rng(720)
    N=256
    c=np.array([rng.normal(size=N),np.ones(N),(-1.)**np.arange(N),
                np.r_[2.**-100,np.zeros(N//2),rng.normal(size=N//2-1)],
                np.r_[np.zeros(N-1),1.],np.eye(1,N)[0]])
    for name,A,b,H in cases():
        for p in ([.125],[.001953125,.125],[.125,.001953125],[2.**-14,2.**-11,2.**-8],[.119,.0032,.044]):
            h=rng.permutation(np.resize(p,N))
            poles=np.concatenate([np.repeat(v,np.sum(h==v)) for v in p])
            plan=apply80.fit(A,b,h,h[0],poles,1,H)
            r=[plan.evaluate(z).bound for z in c]
            print(name,'+'.join('%g'%v for v in p),max(r),*(f'{v:.2g}' for v in r))
if __name__=='__main__':
    run()
