"""Integer witness for a necessary common spatial rank. No trust in the SVD."""
from math import isqrt
from probe import C, design, candidate
from fractions import Fraction

def iscale(x,S):
    p,q=float(x).as_integer_ratio()
    return (p*S)//q

def samples(N,l,alpha,p,S):
    # The rational alpha has power-of-two denominator.
    a,d=Fraction(alpha).as_integer_ratio()
    assert 0<=a<=d and d & (d-1)==0 and 3<=p<=14
    F=l**a * S**d
    for _ in range(d.bit_length()-1):
        F=isqrt(F)
    assert F**d<=l**a * S**d < (F+1)**d
    t=1<<(2*p)
    q=(S*t-F)*S//(S*t+F)
    assert -S<=q<=S
    y=[]
    x0,x1=S,q
    for j in range(N):
        y.append((x0+x1)//2)
        x0,x1=x1,(2*q*x1)//S-x0
    return y

def ceil_sqrt(m):
    return isqrt(m-1)+1 if m else 0

def verify(N,d,cfg,R):
    S=1<<74
    m=len(d)
    L=len(cfg)*N
    assert all(type(l)==int and 17<=l<=2**28 for l in d)
    assert len(set(d))==m
    Y=[sum((samples(N,l,a,p,S) for a,p in cfg),[]) for l in d]
    RT=[[iscale(v,S) for v in row] for row in R.T]
    assert len(RT)==m and len(Y)==m
    assert all(len(row)==L for row in RT+Y)
    num=sum((sum(y*r for y,r in zip(row,col))-int(i==j)*S*S)**2
            for i,row in enumerate(Y) for j,col in enumerate(RT))
    norm2=sum(z*z for row in RT for z in row)
    # Y exact in scaled units to 4N^2 each. Velocity-only error <= eps sqrt(m L).
    e=ceil_sqrt(num)
    g=ceil_sqrt(m*L*norm2)
    A=Fraction(e+g*4*N*N,S*S)
    B=Fraction(g,S)
    assert A+B/10**6<1
    threshold=(1-A)/B
    print('N',N,'m',m,'configs',cfg)
    print('eigenvalues',d)
    print('integer upper A*1e9',-((-A*10**9)//1),'B',-((-B)//1))
    print('integer lower threshold*1e12',(threshold*10**12)//1)
    print('A+1e-6*B upper in ppm',-((-(A*10**6+B))//1))
if __name__=='__main__':
    N,m,cfg=32,67,C
    d=design(N,m,cfg)
    _,_,R=candidate(N,d,cfg)
    verify(N,d.tolist(),cfg,R)
