"""Independent exact finite-state and FFT crosscheck. Run with work/venv/bin/python -B."""
import sys
from pathlib import Path
from math import prod, sqrt, log2
import hashlib
root=Path(__file__).resolve().parents[3]/'outputs'/'WaveShift'
sys.path.insert(0,str(root))
import hankel80 as ht
from flint import fmpq_mat as M, fmpq as Q, arb_mat as AM, arb
np=ht.np
for path in [root/'hankel80.c',root/'hankel80.py',root/'circle80.py']:
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())

def rat(x):return Q(*float(x).as_integer_ratio())
def raw(x,p,h,L):
    v=np.concatenate((x,-p))
    t,w=ht.roots(L)
    a=np.full((L+2,2),np.nan)
    z=ht.prepare()(L,len(v),v.ctypes.data,h,t.ctypes.data,w.ctypes.data,a[1:-1].ctypes.data)
    assert z==0 and np.isnan(a[[0,-1]]).all() and np.isfinite(a[1:-1]).all()
    return a[1:-1].view(complex).ravel()

# The unnormalized state transfer uses rational coordinates and no sampled angles.
# Pi(z)=Pi(0)+z*e^T (I-zY)^(-1) J d. For k>0, [Pi/C]_k=e^T Y^(k-1) C(Y)Jd.
def exact(x,p,h):
    b=[(rat(v)-rat(h))/(rat(v)+rat(h)) for v in x]
    s=[(rat(v)-rat(h))/(rat(v)+rat(h)) for v in p]
    n=len(b)
    I=M(n,n,[int(i==j) for i in range(n) for j in range(n)])
    S=M(n,n,[int(i==j+1) for i in range(n) for j in range(n)])
    D=M(n,n,[b[i]*int(i==j) for i in range(n) for j in range(n)])
    Y=(D+S)*(I+D*S).inv()
    C=I
    for a in s:C=(Y-a*I)*(I-a*Y).inv()*C
    J=[1-a*a for a in b]
    d=M(n,1,[J[i]*prod(-v for v in b[:i]) for i in range(n)])
    e=M(1,n,[prod(-v for v in b[i+1:]) for i in range(n)])
    u=C*d
    hs2=sum(C[i,j]**2*J[j]/J[i] for i in range(n) for j in range(n))
    col2=sum(u[i,0]**2/J[i] for i in range(n))
    return Y,e,u,hs2,col2

def run(name,x,p,h):
    x,p=np.array(x,float),np.array(p,float)
    c=ht.certify(x,p,h)
    L,K=c.samples,c.K
    r=raw(x,p,h,L)
    with ht.precision(192):
        Y,e,u,hs2,col2=exact(x,p,h)
        hs=arb(hs2).sqrt()
        col=arb(col2).sqrt()
        # Check complete kept band, including imaginary noise and aliasing.
        Y,e,u=map(AM,(Y,e,u))
        loss=arb(0)
        for k in range(1,K+1):
            a=(e*u)[0,0]
            loss+=(arb(float(r[k].real))-a)**2+arb(float(r[k].imag))**2
            u=Y*u
        loss=loss.sqrt()
        charge=(36*(len(x)+len(p))+16*int(log2(L)))*2.**-53*1.0000001+2.**-65
        assert loss<charge
        mu=max(rat(max(x))/rat(h),rat(h)/rat(min(x)))
        assert c.upper>=arb(mu**2)*hs and arb(c.lower)*arb(mu**2)<=col
        assert arb(c.forced)<=col*(arb(rat(x[-1])/sum(map(rat,x)))).sqrt()
        print(name,'L',L,'K',K,'err/charge','%.4g'%(float(loss)/charge),'HS','%.4g'%float(hs),'col','%.4g'%float(col),'ub','%.4g'%c.upper)
        return float(loss)/charge
m=0.
for k in range(2,17):
    L=2**k
    for j in [-1,1,2,3]:
        n,p=(1,1-j) if j<0 else (1+j,1)
        r=raw(np.ones(n),np.ones(p),1.,L)
        r[j]-=1
        err=np.sqrt(np.sum(np.abs(r)**2))
        charge=(36*(n+p)+16*k)*2**-53
        m=max(m,err/charge)
        assert err<charge
print('monomial sentinels over all 15 lengths, max charge ratio',m)
for case in [
    ('monomial',[1.]*9,[1.]*2,1.),
    ('near1',[1.],[np.nextafter(1.,2.)],1.),
    ('mixed',[1.,2.,3.,4.],[1.,1.5,2.,3.,5.],2.),
    ('short',[.25,.5,1.,2.,4.,8.],[.4,2.1],1.),
    ('tiny',[1.,1.,1.],[1.+2.**-40]*4,1.),
    ('extremes',[2.**-32,2.**-18],[2.**-24],2.**-25),
    ('large',[2.**6,2.**20],[2.**19,2.**7],2.**13),
    ('conjugate',[1.,1.],[128.],1.),
    ('large L',[1.],[128.]*120,1.),
]:
    run(*case)
try:
    q=ht.certify(np.ones(2),np.array([1.,np.nan,1.]))
except ArithmeticError:
    print('internal NaN rejected')
else:
    print('internal NaN malformed inventory returned',q.upper)
