"""Synthetic off-axis eigenvectors and nonintegral input transformations."""
from full import *
import chart81
from fractions import Fraction
from collections import Counter

def trial(A,B,C):
    V,D,W,d=chart81.lift(csr_matrix(A.astype(float)),B)
    X=np.array(V,object)
    Y=np.array([[Fraction(x) for x in row] for row in V.tolist()],object)
    F=D[4] if len(D)==5 else 0
    p=np.array(D[:4],object).reshape(2,2)
    assert np.array_equal(Y@p,B.astype(object)*2**F)
    P=Y.T@Y
    assert 4*P[0,1]**2 <= P[0,0]*P[1,1]
    assert all(4*t>=1 for t in P.diagonal())
    Q=P-np.eye(2,dtype=int)*Fraction(1,8)
    assert Q[0,0]*Q[1,1] >= Q[0,1]**2
    assert all(Fraction(u,2**d[a])==Y[j,a] for a in (0,1) for j,u in enumerate(W[a]))
    Z,scale=chart81.map_history(D,C,len(C))
    assert 2.**-201<=scale<=2.**240
    assert all(not x or 2.**-392<=abs(x)<=1. for x in Z.ravel())
    for i,R in enumerate((C.real,C.imag)):
        exact=np.array([[Fraction(x) for x in row] for row in R.tolist()],object)
        target=p@exact.T/(2**F*Fraction(scale))
        assert np.array_equal(Z[2*i:2*i+2],np.array(target,float))
        assert np.array_equal((Y@target)*Fraction(scale),B.astype(object)@exact.T)
    return F,len(D)==5

def model(m,n):
    z=2**28-1
    v=np.array([m,n])
    return np.eye(2,dtype=int)+(z//(abs(v).sum()*abs(v).max()))*np.outer(v,v)

def many():
    rng=np.random.default_rng(1481)
    typ=Counter()
    w=Counter()
    cnt=0
    lo=np.nextafter(2.**-100,1.)
    hi=np.nextafter(2.**100,1.)
    C=np.array([[lo,-lo],[hi,-hi],[-2.**-100,2.**100],[1.,-np.nextafter(1.,2.)]])
    C=C+1j*C[::-1]
    for i in range(160):
        m,n=rng.integers(1,125,size=2)
        A=model(m,n)
        t=int(rng.integers(1,63))
        b=2**t
        for B in [np.array([[b,b-1],[b+1,b]],np.int64),
                  np.diag([b,1]).astype(np.int64),np.diag([1,b]).astype(np.int64),
                  rng.integers(-2**30,2**30,size=(2,2),dtype=np.int64),
                  rng.integers(-2**50,2**50,size=(2,2),dtype=np.int64)]:
            f,rot=trial(A,B,C)
            typ['lifted' if rot else 'original']+=1
            w[f]+=1
            cnt+=1
    print('chart checks',cnt,typ,'denominator bits range',min(w),max(w))
    b=2**51
    B=np.array([[b,b-1],[b+1,b]],np.int64)
    print('name N M width prefixes bound exact_worst ratio')
    for m,n in [(3,-5),(-7,11),(71,83),(5,-32)]:
        A=model(m,n)
        run(f'offaxis({m},{n})',A,B,np.full(32,.125),b)
if __name__=='__main__':many()
