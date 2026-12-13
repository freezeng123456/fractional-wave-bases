"""Synthetic development diagnostics. Only selected startup proposals are used."""
from pathlib import Path
from fractions import Fraction as Q
from unittest.mock import patch
import sys,hashlib
import numpy as np
from scipy.sparse import diags
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'outputs'/'WavePairs'
sys.path.insert(0,str(OUT))
import wave84 as w
from wave84 import arb,precision,fasttime84
from flint import acb

def modal():
    # Seek drift in BOTH directions after rounding the ideal rotation entries.
    def distortion(x):
        t=Q(float(x))/64
        a,b=[Q(float(y/(1+t*t))) for y in (1-t*t,2*t)]
        return a*a+b*b-1
    cand=np.exp2(np.random.default_rng(8427).uniform(0.,15.,8192))
    by_radius=sorted(cand,key=distortion)
    W=np.array([by_radius[0],by_radius[-1],1.,64.,32768.])
    print('selected radius errors / u',*[float(distortion(x)*2**52) for x in W[:2]])
    words=np.column_stack([W,np.zeros_like(W)])
    words[2]=[2.**53,1.-2.**53]
    words[3:,1]=np.array([2.**-90,-2.**-81])
    n=1535
    c=np.zeros((4,n))
    c[0,0]=1.
    c[1,513]=2.**-392
    c[2]=np.sign(np.cos(2*np.arctan(W[1]/64)*np.arange(n)))
    c[3]=np.nextafter(c[2],0.)
    h=np.full(n,1./64)
    out=fasttime84.solve(h,words,c)
    high=frac=0.
    count=0
    with precision(1440):
        im=acb(0,1)
        for k,f in enumerate(W):
            t=arb(float(f))/64
            r=(1-im*t)/(1+im*t)
            load=im/32/(1+im*t)
            for j,row in enumerate(c):
                z=acb(0)
                s=arb(0)
                for i,val in enumerate(row,1):
                    z=r*z+load*float(val)
                    s+=abs(load)*abs(float(val))
                    err=abs(acb(float(out.u[j,k,i-1]),0)*float(f)+im*float(out.v[j,k,i-1])-z)
                    count+=1
                    if s==0:
                        assert err==0
                        continue
                    ratio=2**53*err/s
                    assert ratio<3*i+arb(31)/10
                    high=max(high,float(ratio.upper()))
                    frac=max(frac,float((ratio/(3*i+arb(31)/10)).upper()))
    print('modal prefixes',count,'max error / (u*S)',high,'max fraction',frac,flush=True)

def setup(n,scale,inflate=1):
    a=2**50+3
    B=np.array([[a,a-1],[a+1,a]],dtype=np.int64)
    A=diags([512.,2048.],format='csr')
    h=np.full(n,1./64)
    if scale==1:h[1]=np.nextafter(h[1],0.)
    proposal=w.select(128 if n<128 else n,'pair',scale)
    def loose(*args):
        result=original(*args)
        result.norm=result.norm*inflate
        return result
    original=w.make_table
    with patch.object(w,'make_table',loose):
        plan=w.fit(A,B,h,scale=scale,proposal=proposal)
    failed=plan.stats['proof'].get('failed_fast',[])
    assert (plan.fast,len(failed)>0)==(scale>1 and inflate==1,inflate>1)
    print('steps',n,'scale',scale,'cardinal norm inflation',inflate,'fast',plan.fast,
          'failed fast trials',len(failed),'bound',plan.bound,'width',plan.width,flush=True)
    c=np.zeros((n,2),complex)
    c[3::2]=[a,-a-1]
    c[4::2]=[1-a,a]
    c[3:5]*=2.**-150
    c[10::9]*=-1j
    c[n-3]*=2.**49
    return plan,B,c

def physical(plan,B,c,scale,alpha):
    n=len(c)
    ans=plan.evaluate(alpha,c)
    with precision(2176):
        coeff=[arb(k*scale)**(arb(alpha.numerator)/alpha.denominator) for k in (512,2048)]
        U=[acb(0)]*2
        V=U.copy()
        err=ref=arb(0)
        high=0.
        for i,h0 in enumerate(plan.h):
            h=arb(float(h0))
            for k,s in enumerate(coeff):
                f=sum(acb(complex(y))*int(x) for x,y in zip(B[k],c[i]))
                u,v=U[k],V[k]
                d=1+h*h*s
                U[k]=((1-h*h*s)*u+2*h*v+2*h*h*f)/d
                V[k]=((1-h*h*s)*v-2*h*s*u+2*h*f)/d
                ref+=h*(s*abs(U[k])**2+abs(V[k])**2)
                err+=h*(s*abs(U[k]-acb(complex(ans.u[k,i])))**2+abs(V[k]-acb(complex(ans.v[k,i])))**2)
            if i<3:
                assert ref==0 and err==0
            else:
                assert ref>0 and err<ref*arb(ans.bound)**2
                high=max(high,float((err/ref).sqrt().upper()))
    print('physical prefixes',n,'order',alpha,'max relative error',high,flush=True)

if __name__=='__main__':
    modal()
    for n,s,b in [(1536,65536,1),(1536,65536,64),(127,1,1)]:
        args=setup(n,s,b)
        for alpha in [Q(23,48),Q(1,2**190),Q(1)]: physical(*args,s,alpha)
    try:setup(1536,65536,2**20)
    except ArithmeticError as ex:
        assert 'no finite precision certificate' in str(ex)
        print('oversized conservative radii refused',str(ex))
    else:raise AssertionError('accepted oversized conservative radii')
    for path in (OUT/'wave84.py',OUT/'time84.py',HERE.parent/'fasttime'/'fasttime84.c',
                 HERE.parent/'fasttime'/'fasttime84.py',HERE.parent/'fasttime'/'FASTTIME.md'):
        print(path.name,hashlib.sha256(path.read_bytes()).hexdigest())
