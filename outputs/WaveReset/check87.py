from placement87 import *
import sys,json
from pathlib import Path
LAB=Path(__file__).resolve().parents[2]/'work'/'cycle87'
sys.path.insert(0,str(LAB/'reset'))
import reset

def check(h,a,b,d):
    h=np.array(h,dtype=np.float64)
    ref=reset.plan(h.tolist(),float(a),float(b),float(d))
    assert ref is not None
    ct=[]
    for bits in [8,24,96]:
        out=plan(h,a,b,d,bits=bits)
        assert tuple(np.flatnonzero(out.reset)+1)==ref.rows
        assert tuple((i+1,j) for i,j in out.windows)==ref.witnesses
        ct.append(len(out.exact))
    return np.array(ct)

if __name__=='__main__':
    rng=np.random.default_rng(187)
    t=np.zeros(3,dtype=int)
    tests=0
    for n in (1,2,3,7,13,24):
        for k in range(32):
            a=rng.uniform(1,8191)
            b=rng.uniform(a,min(16384.,2*a))
            d=float((b/a)**2+rng.uniform(.001,8.))
            if k%3==0:h=np.exp2(rng.uniform(-14,-3,n))
            elif k%3==1:h=np.exp2(rng.integers(-14,-2,n))
            else:h=np.geomspace(2.**-14,1./8,n)
            t+=check(h,a,b,d)
            tests+=1
    for v in (8.,64.,512.,8192.,16384.):
        for n in (2,5,16):
            for d in (np.nextafter(2.,-np.inf),2.,np.nextafter(2.,np.inf)):
                t+=check([1./v]*n,v,v,d)
                tests+=1
    print(json.dumps(dict(tests=tests,exact=t.tolist())))
    N=1024
    for name,g in [('grow',np.geomspace(2.**-14,1./8,N)),('descend',np.geomspace(1./8,2.**-14,N)),
                   ('jump',np.tile([2.**-14,1./8],N//2)),('saw',np.tile(np.geomspace(2.**-14,1./8,16),N//16)),
                   ('random',np.exp2(rng.uniform(-14,-3,N)))]:
        for b in (64.,8192.):
            for d in (6.,12.,64.):
                p=plan(g,b/2,b,d)
                print(json.dumps(dict(name=name,b=b,D=d,stats=p.stats,windows=p.windows)),flush=True)

