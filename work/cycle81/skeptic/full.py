"""Public, synthetic tiny cases only. Compare every prefix using exact rational solves."""
from pathlib import Path
import tempfile,sys
import numpy as np
from scipy.sparse import csr_matrix
from math import sqrt
from hashlib import sha256
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]/'outputs'/'WaveBlock'))
import block81 as solver
from flint import fmpq as Q,fmpq_mat as Mat,arb

def q(x):
    return Q(*float(x).as_integer_ratio())

def qm(v):
    return Mat([[q(x) for x in row] for row in v])

def check(A,B,h,C,z):
    n=len(B)
    # Direct full first-order midpoint equations with original integer table B.
    I=np.eye(n,dtype=int)
    O=np.zeros_like(I)
    L=Mat(np.block([[O,I],[-A,O]]).tolist())
    R=Mat(np.block([[A,O],[O,I]]).tolist())
    F=Mat(np.vstack((np.zeros_like(B),B)).tolist())
    Id=Mat(np.eye(2*n,dtype=int).tolist())
    state=Mat(2*n,2)
    cache={}
    e2=g2=Q(0)
    worst=Q(0)
    for j,t in enumerate(h.tolist()):
        H=q(t)
        if t not in cache:
            cache[t]=((Id-H*L).inv(),Id+H*L)
        K,U=cache[t]
        W=qm([C[j].real,C[j].imag]).transpose()
        state=K*(U*state+2*H*(F*W))
        vals=np.r_[z.u[:,j],z.v[:,j]]
        e=state-qm([vals.real,vals.imag]).transpose()
        de=e.transpose()*R*e
        dg=state.transpose()*R*state
        e2+=2*H*(de[0,0]+de[1,1])
        g2+=2*H*(dg[0,0]+dg[1,1])
        assert e2<=q(z.bound)**2*g2
        if g2:
            worst=max(worst,e2/g2)
    return sqrt(float(arb(worst)))

def histories(b,n):
    c=np.array([b-1,-b],float)
    r=np.array([b,-b-1],float)
    # With the first near-collinear integer pair, c maps to (0,-1), r to (1,0).
    assert max(abs(c))<=2.**100 and max(abs(r))<=2.**100
    x=np.array([c if j%3 else r for j in range(n)])
    y=x*np.array([(-1.)**j for j in range(n)])[:,None]
    z=np.empty(x.shape,dtype=complex)
    z.real=x
    z.imag=y[::-1]
    a=np.array([2.**-100,-2.**-100])
    d=np.array([2.**100,-2.**100])
    z[0]=a+1j*a
    if n>1:z[-1]=d-1j*d
    r0=z.copy()
    r0[:n//2]=0
    return [x,y,z,r0,np.zeros_like(x),np.zeros_like(z)]

def run(name,A,B,h,b,each=True,**kw):
    H=int(abs(A).sum(axis=1).max())
    p=solver.fit(csr_matrix(A.astype(float)),B,h,1,H,inspect=True,**kw)
    st=p.stats
    assert st['retained_bytes']==p.u.nbytes+p.v.nbytes+p.h.nbytes+p.poles.nbytes
    assert 0<=st['chart_ns']+st['design_ns']+st['orbit_ns']+st['dual_ns']+st['costs_ns']<=st['total_ns']
    seen=0
    mx=0.
    if p.bound<=1.e-6:
        for C in histories(b,len(h))[:None if each else 1]:
            z=p.evaluate(C)
            st=z.stats
            assert st['output_bytes']==z.u.nbytes+z.v.nbytes
            assert 0<=st['chart_ns']+st['cell_ns']+st['assembly_ns']<=st['total_ns']
            assert z.u.shape==z.v.shape==(len(B),len(h))
            mx=max(mx,check(A,B,h,C,z))
            seen+=len(h)
    else:
        expect_refusal(lambda:p.evaluate(np.ones((len(h),2))))
    print(name,len(h),len(p.poles),p.width,seen,'%.6g'%p.bound,'%.6g'%mx,'%.6g'%(mx/p.bound))
    return p

def expect_refusal(fn):
    try:fn()
    except (ValueError,ArithmeticError):return 1
    raise AssertionError('invalid data accepted')

def invalid():
    N=4
    a=csr_matrix(np.eye(2))
    B=np.eye(2,dtype=np.int64)
    h=np.full(N,.125)
    p=solver.fit(a,B,h)
    bad=[np.array([[1.,x]]*N) for x in [np.inf,-np.inf,np.nan,np.nextafter(2.**-100,0.),np.nextafter(2.**100,1.e99),2.**-710]]
    bad+=[np.ones((N,2),np.float32),np.ones((2,N)),np.ones((N,2),np.int64),np.ma.array(np.ones((N,2)))]
    bad+=[np.array([[1.,1j*x]]*N,dtype=complex) for x in [2.**-101,2.**101,np.nan]]
    n=sum(expect_refusal(lambda:p.evaluate(C)) for C in bad)
    for X in [B[:,0],np.zeros_like(B),B.astype(float),np.array([[1,2],[2,4]],np.int64),np.array([[2**60+1,0],[0,2**60+1]],np.int64)]:
        n+=expect_refusal(lambda:solver.fit(a,X,h))
    for x in [np.nan,np.inf,0.,.126,2.**-15,2.**-14]:
        n+=expect_refusal(lambda:solver.fit(a,B,np.r_[x,h]))
    for x in [2.1,2.**29,np.nan,np.inf]:
        n+=expect_refusal(lambda:solver.fit(csr_matrix([[1.,0.],[0.,x]]),B,h))
    for H in [.9,2.**29,np.nan]:
        n+=expect_refusal(lambda:solver.fit(a,B,h,upper=H))
    print('invalid cases refused',n)

def main():
    for f in [solver.__file__,here.parents[2]/'outputs'/'WaveBlock'/'dual81.py',here.parents[2]/'outputs'/'WaveBlock'/'chart81.py']:
        print(Path(f).name,sha256(Path(f).read_bytes()).hexdigest())
    solver.prepare()
    invalid()
    a=2**27-1
    A=np.array([[a+1,-a],[-a,a+1]])
    b=2**51
    B=np.array([[b,b-1],[b+1,b]],np.int64)
    assert (B.astype(object)@np.array([b-1,-b],object)).tolist()==[0,-1]
    print('name N M width prefixes bound exact_worst ratio')
    run('singleton',A,B,np.array([.125]),b)
    run('contrast',A,B,np.array([1/8,1/512,1/8,1/512,1/512,1/64]),b)
    run('noncontiguous',A,B,np.geomspace(.125,1/512,17)[::-2],b,extra=True)
    run('mixed',A,B,np.geomspace(1/1024,1/128,7),b,reverse=False,d=2)
    k=2**63
    U=np.array([[-k,-k],[-k,-k+1]],np.int64)
    run('int64-min',A,U,np.array([.125]*4),1)
    run('alternating',A,B,np.tile([1/512,.125],64),b,each=False)
    run('constant',A,B,np.full(256,.125),b,each=False)
    run('contrast-chunk',A,U,np.r_[1/512,[.125]*95],1,each=False)
    run('contrast-cap',A,U,np.r_[1/512,[.125]*255],1,each=False)

if __name__=='__main__':main()
