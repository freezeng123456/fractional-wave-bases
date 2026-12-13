"""Synthetic adversarial checks for C82. No held data. Run from this folder."""
import sys, hashlib, tempfile, shutil
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import scipy.sparse as sp

HERE=Path(__file__).resolve().parent
SOLVER=HERE.parents[2]/'outputs'/'FracWave'
sys.path.insert(0,str(SOLVER))
import wave82 as w
import transfer82 as tr
from flint import arb as R, arb_mat
from rank79 import precision

def hashlog():
    for p in sorted(list(SOLVER.glob('*82.py'))+list((HERE.parent/'fraction').glob('contour82.[cp]*'))):
        if p.name.startswith('dev'):continue
        print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())

def synth():
    # Independent cardinal coefficients via interpolation by Arb matrix inversion
    # using a rational recurrence for cosines, avoiding the transform formula.
    p=np.array([1.+2.**-52, 2., 5610.,4.,1.02,5610.,3.,4.,2.,1.+2.**-52,5600.])
    S=w.prepare_sites(p)
    n=len(p)+1
    def row(x):
        t=((x-w.A0)/(w.B0-x)).sqrt()
        a,b=R(1),R(0)
        vals=[a]
        for y in p:
            q=t*float(y)
            c=(1-q*q)/(1+q*q)
            s=2*q/(1+q*q)
            a,b=c*a-s*b,s*a+c*b
            vals.append(a)
        return vals
    L=arb_mat([row(x) for x in S.nodes]).inv()
    for j,x in enumerate(S.nodes):
        assert R(float(x)*(1.-1.e-10)) < x
        for i in range(n):
            assert abs(L[i,j]-float(S.L[i,j])-float(S.lo[i,j])) < R(2)**-96
    rng=np.random.default_rng(8197)
    a=rng.uniform(-1.,1.,(24,n))*np.exp2(np.linspace(-701.,19.,24))[:,None]
    a=np.vstack([a,a[-1]*1.000000000000001, np.zeros_like(a[1]),np.full(n,2.**20)])
    a[0,0]=np.nextafter(0.,1.)
    T=w.make_table(w.NS(C=a,radius=np.zeros(n)),S)
    Z=arb_mat(a.tolist())*L
    ratios=[]
    for j in range(n):
        err=sum((Z[i,j]-float(T.F[i,j]))**2 for i in range(len(a)))
        assert err<R(float(T.err[j]))**2, (err,T.err[j])
        ratios.append(float(err.sqrt())/T.err[j])
    print('inverse and transform',n,'cols, max actual / bound',max(ratios))
    # Worst accumulation length with large quantized signed values and large
    # residual cancellation. Verify the leading product unconditionally.
    K=513
    X=rng.choice([-1.,1.],(12,K))*rng.uniform(.9999999,1.,(12,K))
    Y=rng.choice([-1.,1.],(K,11))*rng.uniform(.9999999,1.,(K,11))
    Y[:,0]=X[0]
    X*=np.exp2(np.arange(-136,20,13))[:,None]
    Y*=np.exp2(np.arange(-123,20,13))[None,:]
    X=w.quantize(X,1)
    Y=w.quantize(Y,0)
    exact=arb_mat(X.tolist())*arb_mat(Y.tolist())
    z=X@Y
    assert all(exact[i,j]==float(z[i,j]) for i,j in np.ndindex(z.shape))
    print('K=513 quantized products exact',z.size)

def check_gain():
    # Verify the returned gain exactly by a rational LDL of every weighted prefix.
    hs=[2.**-14,2.**-3,2.**-14,0.113,0.039,2.**-4,2.**-14]
    ts=np.array([[1.,2.**-18,.003,1.e7,1.,1.,2.**-8],
                 [2.**-23,2.**-7,12.,3.,3.,.71,19.],
                 [1.,1.,1.,1.,1.,1.,1.]])
    g=tr.gain(np.array(hs),ts)
    h=list(map(F,hs))
    for qq,t in zip(g,ts):
        t=list(map(F,t))
        for k in range(1,len(h)+1):
            P=[[t[i]*(i<=j)+(t[i+1] if i<j and i+1<k else F(0))
                for i in range(k)] for j in range(k)]
            S=[[F(qq)**2*h[i]*(i==j)-sum(P[l][i]*h[l]*P[l][j] for l in range(k))
                for i in range(k)] for j in range(k)]
            for i in range(k):
                pivot=S[i][i]
                assert pivot>0
                for j in range(i+1,k):
                    for l in range(i+1,k):
                        S[j][l]-=S[j][i]*S[i][l]/pivot
    print('rational gain PSD prefixes',len(h)*len(ts))

def envelope_check():
    # Exact synthetic positive spectral measures for z^T f(A) z. Check the
    # worst endpoints separately for each order bin, sample, step and channel.
    h=np.array([2.**-14,.125,.00061,.01339,.0301])
    S=w.prepare_sites(np.array([1.0000001, 2., 27., 2., 5610.]))
    H=2**28
    measures=[[(F(1),F(1,2**32)),(F(1,2**10),F(4))],
              [(F(1,2**15),F(1)),(F(3),F(1,2**10))]]
    moments=np.array([[[float(a+b),float(17*a+H*b)] for a,b in pair] for pair in measures])
    rho,waves=tr.envelope(h,S.nodes,moments,H,bits=6)
    checks=0
    for j in range(len(waves)):
        lo,hi=R(j)/64,R(j+1)/64
        for i,x in enumerate(S.nodes):
            y=H/x
            assert y>1 or y<1
            base=y if y>1 else R(1)
            for l,t in enumerate(h.tolist()):
                assert R(float(waves[j,l,i]))**2>=base**hi/(1+R(t)**2*(x**lo))
                checks+=1
        def exact_measure(q):
            a,b=q
            return R(float(a))*17**hi + R(float(b))*H**hi
        for l,t in enumerate(h.tolist()):
            for k in (0,1):
                assert any(R(float(rho[j,k,l]))**2 >=
                    R(float(sum(q[k])))+R(t)**2*exact_measure(q[k]) for q in measures)
                checks+=1
    print('order interval inequalities',checks)

def pair_check(plan,B,X,alpha,ref_lam):
    sol=plan.evaluate(alpha,X)
    # Diagonalize exactly by sum and difference. The missing sqrt(2) cancels.
    exponent=R(alpha.numerator)/alpha.denominator
    num=[R(0) for _ in plan.h]
    den=[R(0) for _ in plan.h]
    for arr,comp in [(X.real,lambda y:y.real),(X.imag,lambda y:y.imag)]:
        for sign,lam in zip((1,-1),ref_lam):
            U=V=R(0)
            LA=R(lam)**exponent
            for j,hf in enumerate(plan.h):
                h=R(float(hf))
                C=sum(int(B[0,i]+sign*B[1,i])*R(float(arr[j,i])) for i in range(2))
                # Solve V_new+h*Lambda*U_new = V-h*Lambda*U+2*h*C,
                # U_new-h*V_new = U+h*V, independently of temporal82.
                W=U+h*V
                V=(V+h*(2*C-LA*(U+W)))/(1+h*h*LA)
                U=W+h*V
                def modal(y):
                    return R(float(comp(y[0,j])))+sign*R(float(comp(y[1,j])))
                num[j]+=h*(LA*(U-modal(sol.u))**2+(V-modal(sol.v))**2)
                den[j]+=h*(LA*U**2+V**2)
    u=v=R(0)
    peak=0.
    for x,y in zip(num,den):
        u+=x
        v+=y
        assert u<=v*R(sol.bound)**2, (u,v,sol.bound)
        if v>0:peak=max(peak,float((u/v).sqrt()))
    return len(num),peak

def full():
    h=np.array([2.**-14,.125,2.**-14,.125,.00061,.01339,.0301])
    top=2**28-1
    mid=(top+17)//2
    gap=mid-17
    A=sp.csr_matrix(np.array([[mid,-gap],[-gap,mid]],dtype=float))
    b=2**51
    B=np.array([[b,b-1],[b+1,b]],dtype='int64')
    X=np.array([[0.,0.],[0.,0.], [b-1,-b], [b,-b-1], [2.**-100,-2.**-100],
                [b,-b-1], [2.**100,np.nextafter(-2.**100,0.)]])
    X[2:4]*=2.**-149
    Y=X.astype(complex)
    Y.imag=X[[0,1,3,2,5,6,4]]
    orders=[F(0),F(1,2**200),F(1,2**40),F(1,16),F(7,9),F(2**40-1,2**40),F(1)]
    plan=w.fit(A,B,h,top)
    print('full bound',plan.bound,'width',plan.width,'analytic',plan.stats['proof']['trials'][-1]['analytic'])
    assert np.array_equal(np.asarray(B,dtype=object)@np.array([b-1,-b],dtype=object),np.array([0,-1]))
    total=0
    for alpha in orders:
        result=[pair_check(plan,B,Z,alpha,[17,top]) for Z in (X,Y,X*0)]
        total+=sum(z[0] for z in result)
        print('alpha',str(alpha),'largest verified prefix upper (rounded for display)',max(z[1] for z in result))
    print('Arb comparisons',total)

if __name__=='__main__':
    hashlog()
    # Keep contour compilation local to the review, separate from any live work.
    with tempfile.TemporaryDirectory(dir=HERE) as d:
        shutil.copy(HERE.parent/'fraction'/'contour82.c',d)
        w.contour82.here=Path(d)
        with precision(1400):
            synth()
            check_gain()
            envelope_check()
            full()
