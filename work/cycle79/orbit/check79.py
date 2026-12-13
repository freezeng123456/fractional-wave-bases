"""Tiny independent references and timing diagnostics. See ORBIT.md."""
import math
import numpy as np
from decimal import Decimal as D, getcontext
from scipy.sparse import diags
import orbit79

def controls():
    rng=np.random.default_rng(932130)
    g=2**25-3
    n=13
    w=[g,1,g-3,77,g//4,13,g//4+1,1,2,g,117,g-8]
    signs=np.array([1,-1,1,1,1,-1,1,-1,-1,1,-1,1,-1])
    f=-np.array(w)*signs[1:]*signs[:-1]
    d=[17+a+b for a,b in zip([0]+w,w+[0])]
    A=diags([f,d,f],[-1,0,1],format='csr',dtype=float)
    upper=int(abs(A).sum(axis=1).max())
    stiff=signs*np.array([1,-1]+[0]*(n-2))
    low=signs.copy()
    mixed=rng.normal(size=n)+0.5*low
    for name,h,b in (('mild',0.00313925,mixed),('low',0.012701,low),
                     ('high',0.012701,stiff),('mixed',0.012701,mixed)):
        yield name,A,b/np.linalg.norm(b),h,upper

def reference(A,b,h,M):
    """Independent full-state Cayley solve in 85-digit arithmetic."""
    n=len(b)
    h=D(h)
    LU=[[D(int(i==j)) for j in range(2*n)] for i in range(2*n)]
    for i in range(n):
        LU[i][n+i]=-h
        for k in range(A.indptr[i],A.indptr[i+1]):
            LU[n+i][int(A.indices[k])]=D(int(A.data[k]))*h
    for i in range(2*n):
        for j in range(i+1,2*n):
            LU[j][i]/=LU[i][i]
            for k in range(i+1,2*n):
                LU[j][k]-=LU[j][i]*LU[i][k]
    def solve(y):
        z=list(y)
        for i in range(2*n):
            z[i]-=sum(LU[i][j]*z[j] for j in range(i))
        for i in reversed(range(2*n)):
            z[i]=(z[i]-sum(LU[i][j]*z[j] for j in range(i+1,2*n)))/LU[i][i]
        return z
    current=solve([D(0)]*n+list(map(D,b.tolist())))
    out=[]
    for j in range(M):
        out.append(current)
        current=[2*t-y for t,y in zip(solve(current),current)]
    return out

def energy(A,v):
    n=A.shape[0]
    return (sum(v[i]**2 for i in range(n,2*n))+
        sum(v[i]*int(A.data[k])*v[int(A.indices[k])]
                for i in range(n) for k in range(A.indptr[i],A.indptr[i+1]))).sqrt()

def inspect(A,b,h,M,upper,name):
    ref=reference(A,b,h,M)
    norm=energy(A,ref[0])
    for mode,budget in (('plain',math.inf),('select',7.5e-10),('always',0)):
        result=orbit79.fit(A,b,h,M,17,upper,budget=budget)
        assert result.low<=norm<=result.high
        assert result.u.shape==result.v.shape==(len(b),M)
        assert result.u.flags.f_contiguous and result.v.flags.f_contiguous
        obs=[]
        for j in range(M):
            y=list(map(D,np.r_[result.u[:,j],result.v[:,j]].tolist()))
            obs.append(float(energy(A,[t-r for t,r in zip(y,ref[j])])))
        assert np.all(obs<=result.err)
        st=result.stats
        assert st['total_ns']==st['factor_ns']+st['solve_ns']+st['cert_ns']
        assert st['nsolve']==M+st['ncorrect']
        print(name,mode,st['ncorrect'],*('%.8g'%e for e in
            (2*h*math.sqrt(upper),float(norm),math.sqrt(M)*max(result.err)/result.low,
             math.sqrt(M)*max(obs)/float(norm),np.max(obs/result.err))),flush=True)

def speed():
    """Small 16x16 heterogeneous five-point stencil with weak horizontal edges."""
    from scipy.sparse import kronsum
    rng=np.random.default_rng(31412)
    n=16
    def path(low,high):
        e=rng.integers(low,high,size=n-1)
        return diags([-e,np.r_[e,0]+np.r_[0,e],-e],[-1,0,1])
    A=kronsum(path(7,4096),path(2**22,2**24),format='csr')
    A.setdiag(A.diagonal()+17)
    b=rng.normal(size=n*n)
    b/=np.linalg.norm(b)
    h=0.012719
    upper=int(abs(A).sum(axis=1).max())
    print('cpu16x16 M=96 mode count factor_ns solve_ns cert_ns total_ns factor_bytes scaled_bound')
    for mode,budget in (('plain',math.inf),('select',7.5e-10),('always',0)):
        fits=[orbit79.fit(A,b,h,96,17,upper,budget=budget) for _ in range(6)][1:]
        result=sorted(fits,key=lambda z:z.stats["total_ns"])[2]
        print(mode,*(result.stats[k] for k in ('ncorrect','factor_ns','solve_ns','cert_ns',
                                                'total_ns','factor_bytes')),
              math.sqrt(96)*max(result.err)/result.low)

def faults():
    from unittest.mock import patch
    real=orbit79.splu
    class FaultyLU:
        def __init__(self, *args, **kwargs):
            self.lu=real(*args,**kwargs)
            self.nnz=self.lu.nnz
        def solve(self, b):
            y=self.lu.solve(b)
            y[1]+=0.000125
            return y
    _,A,b,h,upper=next(controls())
    with patch.object(orbit79,'splu',FaultyLU):
        q=orbit79.fit(A,b,h,5,17,upper)
    assert q.stats['ncorrect']==5 and max(q.err)/q.low>1e-3
    print('fault-in-both-solves scaled_bound',math.sqrt(5)*max(q.err)/q.low)
    for name,op in [('zero',lambda: orbit79.fit(A,np.zeros_like(b),h,3)),
                    ('bad-upper',lambda: orbit79.fit(A,b,h,3,upper=upper-1)),
                    ('bad-h',lambda: orbit79.fit(A,b,0.,3))]:
        try: op()
        except ValueError: print(name,'rejected')
        else: raise AssertionError('invalid request accepted')

if __name__=='__main__':
    getcontext().prec=85
    orbit79.prepare()
    print('13 sites M=128 name mode ncorrect courant_upper norm scaled_bound scaled_observation max_ratio')
    for name,A,b,h,upper in controls():
        inspect(A,b,h,128,upper,name)
    faults()
    speed()
