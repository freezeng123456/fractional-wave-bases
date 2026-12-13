"""Development checks using exact integer products, and independent Arb DFTs."""
import json
import math
from fractions import Fraction
import numpy as np
import fft85 as f
from flint import arb,acb,ctx

def grid(x):
    m,d=float(x).as_integer_ratio()
    return m<<(1075-d.bit_length())

def packed(v):
    # Signed integer polynomial evaluated at 2**128. No coefficient arithmetic
    # can cross a signed digit boundary in the exact product.
    data=bytearray()
    carry=0
    for a in v:
        value=int(a)+carry
        data.extend((value%2**128).to_bytes(16,'little'))
        carry=value>>128
    return int.from_bytes(data,'little',signed=True)

def exact(a,b):
    p=sum(packed(x)*packed(y) for x,y in zip(a,b))
    N=len(a[0])
    digits=p.to_bytes(2*N*16,'little',signed=True)
    carry=0
    for j in range(0,N*16,16):
        z=int.from_bytes(digits[j:j+16],'little')+carry
        carry=int(z>=2**127)
        yield z-(carry<<128)

def fft_arb(z,w):
    if len(z)==1: return z
    x=fft_arb(z[::2],w*w)
    y=fft_arb(z[1::2],w*w)
    p=acb(1)
    a,b=[],[]
    for u,v in zip(x,y):
        t=v*p
        a.append(u+t)
        b.append(u-t)
        p*=w
    return a+b

def bank_audit(p,y):
    old=ctx.prec
    try:
        ctx.prec=200
        n,N=p.n,p.N
        s,c=(arb(1)/N).sin_cos_pi()
        d=N.bit_length()
        digit=[4]*((d-1)//2)+[2 if d%2 else 4]
        perm=np.arange(2*N).reshape(digit[::-1]).T.reshape(-1,2,digit[-1])
        perm=perm.transpose(0,2,1).ravel()
        worst=0.
        for k in range(2):
            for j in range(2):
                err=arb(0)
                for l in range(0,n,2):
                    a=y[l,k,j]
                    b=y[l+1,k,j] if l+1<n else np.zeros(N)
                    z=[acb(float(u),float(v)) for u,v in zip(a,b)]
                    ft=fft_arb(z+[acb(0)]*N,acb(c,-s))
                    q=p._bank[l//2,k,j].transpose(0,2,1).reshape(-1,2)
                    for ix,(u,v) in zip(perm,q):
                        e=ft[ix]-acb(float(u),float(v))
                        err+=e.real**2+e.imag**2
                ratio=err.sqrt()/float(p.spectral_err[k,j])
                assert ratio<1
                worst=max(worst,float(ratio.upper()))
        return worst
    finally:
        ctx.prec=old

def main():
    f.prepare()
    rng=np.random.default_rng(183394)
    for k in range(7,13):
        N=1<<k
        n=3
        for label,ya,ca in [('ordinary',-53,-53),('near_cancel',-53,-53),
                            ('large',147,147),('subnormal',-1074,147)]:
            if k>8 and label not in ('ordinary','near_cancel'): continue
            Y=rng.integers(-(1<<53)+1,1<<53,size=(n,2,2,N))
            C=rng.integers(-(1<<53)+1,1<<53,size=(2,N))
            C[:,:N//3]=0
            if label=='near_cancel':
                Y[:,:,1]=Y[:,:,0]
                C[1]=-C[0]
                C[1,-1]+=1
            y=np.ldexp(Y.astype(float),ya)
            c=np.ldexp(C.astype(float),ca)
            p=f.fit(y)
            out=p.apply(c)
            assert not out[:,:,:N//3].any()
            assert not p.apply(np.zeros_like(c)).any()
            norms=[math.nextafter(math.ldexp(math.isqrt(sum(int(x)**2 for x in row))+1,ca),
                                  math.inf) for row in C]
            E=p.err(norms)
            ratios=[]
            for field in range(2):
                err=0
                for source in range(2):
                    true_yst=sum(int(x)**2 for x in Y[:,field,source].flat)<<(2*(ya+1074))
                    assert grid(p.ynorm[field,source])**2>=true_yst
                for j in range(n):
                    err+=sum((grid(a)-(b<<(ya+ca+1074)))**2 for a,b
                             in zip(out[j,field],exact(Y[j,field],C)))
                assert err<=grid(E[field])**2
                ratios.append(math.sqrt(float(Fraction(err,grid(E[field])**2))))
            result=dict(N=N,label=label,ratio=ratios)
            if k<=8 and label=='ordinary': result['cached_ratio']=bank_audit(p,y)
            print(json.dumps(result),flush=True)

    for x in (2.**201,np.inf,np.nan,-np.inf):
        ybad=y.copy()
        ybad[2,1,1,-1]=x
        cbad=c.copy()
        cbad[1,-1]=x
        for func,arg in ((f.fit,ybad),(p.apply,cbad)):
            try:
                func(arg)
            except ValueError: pass
            else: raise AssertionError('bad input accepted')
    print(json.dumps(dict(refusals=8)))
if __name__=='__main__': main()
