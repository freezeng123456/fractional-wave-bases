"""Development control for complete C84 synthesis. No held data."""
from pathlib import Path
from fractions import Fraction
import sys
from local import fingerprint
import numpy as np
from scipy.sparse import csr_matrix
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'outputs'/'WavePairs'
sys.path.insert(0,str(OUT))
import wave84
from wave84 import precision,arb
from flint import acb

def problem(n):
    s=2**51
    A=csr_matrix(np.array([[1280,-768],[-768,1280]],dtype=float))
    B=np.array([[s,s-1],[s+1,s]],np.int64)
    # Each row forces one physical direction after cancelling terms near 2^102.
    c=np.zeros((n,2),complex)
    for j in range(2,n):
        x=(-1)**(j//2)
        a,b=(x,0) if j%2 else (0,x)
        if j%37==1:b=1j
        C=a*s-b*(s-1),b*s-a*(s+1)
        c[j,:]=C
    c[2:4]*=2.**-100
    c[n//2]*=2.**48
    return A,B,c

def dot(row,x):
    return sum(arb(int(k))*acb(complex(y)) for k,y in zip(row,x))

def direct(B,c,h,scale,alpha,ans):
    # Independent elimination on sum and difference modes, exact integer loads.
    # Store unnormalized amplitudes. Common 1/2 factor cancels in squared norms.
    with precision(2560):
        q=arb(alpha.numerator)/alpha.denominator
        stiff=[arb(scale*l)**q for l in [512,2048]]
        u=[acb(0),acb(0)]; v=[acb(0),acb(0)]
        num=den=arb(0)
        actual=0.
        for j,hj in enumerate(h):
            a=arb(float(hj))
            d,e=(dot(row,c[j]) for row in B)
            for k,sgn in enumerate([1,-1]):
                F=d+sgn*e
                old=u[k]
                # u'-u = h*(v'+v), v'-v = 2hF - h*stiff*(u'+u)
                u[k]=((1-a*a*stiff[k])*old+2*a*(v[k]+a*F))/(1+a*a*stiff[k])
                v[k]=(u[k]-old)/a-v[k]
                ut,vt=(acb(complex(z[0,j]))+sgn*acb(complex(z[1,j])) for z in (ans.u,ans.v))
                den+=a*(stiff[k]*abs(u[k])**2+abs(v[k])**2)
                num+=a*(stiff[k]*abs(u[k]-ut)**2+abs(v[k]-vt)**2)
            if j<2:
                assert den==0 and num==0
            else:
                assert den>0 and num<den*arb(ans.bound)**2, (j,num,den)
                actual=max(actual,float((num/den).sqrt().upper()))
    return actual

def run(n,scale):
    A,B,c=problem(n)
    alpha=Fraction(12,25) if scale>1 else Fraction(1)
    if scale>1:
        h=np.full(n,1/64)
        proposal=None
    else:
        h=np.geomspace(2.**-14,1/64,n)
        proposal=wave84.select(128,'pair',1)
    plan=wave84.fit(A,B,h,scale=scale,proposal=proposal)
    result=plan.evaluate(alpha,c)
    actual=direct(B,c,h,scale,alpha,result)
    print('steps',n,'scale',scale,'alpha',alpha,'sites',len(plan.nodes),'bound',plan.bound,
          'observed maximum relative prefix error',actual,flush=True)
    # Keep poles in range while making analytic acceptance impossible.
    bad=dict(params=[[1.,.2,1]],R=1.2)
    try:wave84.fit(A,B,h,scale=scale,proposal=bad)
    except ArithmeticError as exc:print('insufficient poles refused',str(exc),flush=True)
    else:raise AssertionError('expected refusal')

if __name__=='__main__':
    run(1536,65536)
    run(128,1)
    fingerprint([OUT/x for x in ('wave84.py','ellipse84.py','time84.py')]+
                [HERE.parent/'pair'/x for x in ('fastsites84.c','fastsites84.py')])
