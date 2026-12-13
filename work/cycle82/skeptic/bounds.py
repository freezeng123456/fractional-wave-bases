"""Small rational comparisons for the phase-shell lower bound and a compressed plan."""
from fractions import Fraction as F
from math import isqrt

def atan_bounds(x):
    assert -1<x<1
    t=x
    s=F(0)
    for i in range(96):
        s+=t/(2*i+1)
        t*=-x*x
    t=s+t/193
    return min(s,t),max(s,t)

def phase_minus_pi_over_two(sixteenths):
    # 2 atan(2^(p/16)) - pi/2 = 2 atan((2^(p/16)-1)/(2^(p/16)+1)).
    m=1 << (16*32+sixteenths)
    for _ in range(4):
        m=isqrt(m)
    low=F(m,2**32); high=F(m+1,2**32)
    return 2*atan_bounds((low-1)/(low+1))[0],2*atan_bounds((high-1)/(high+1))[1]

def lower():
    # atan(1/2)+atan(1/3) = pi/4.
    pi_hi=4*(atan_bounds(F(1,2))[1]+atan_bounds(F(1,3))[1])
    t=[5,14,16,18,22,28]
    total=F(0)
    for l,r,a in zip(t,t[1:],[8,7,6,5,4]):
        assert a*r-96<=16  # cos(theta/2)^2 >= 1/5.
        total+=phase_minus_pi_over_two(a*r-96)[0]-phase_minus_pi_over_two(a*l-96)[1]
    rate=(1-F(50,10**12))*total/pi_hi
    assert rate>F(156,100)
    print('liminf rank/N lower, units of 1e-9',int(rate*10**9))

def upper():
    a=F(1,3); rho=F(5,2); N=256; k=125
    b=a*(rho-1/rho)/2; c=a*(rho+1/rho)/2
    assert c*c+a*a<=1 and c<1
    D2=(1+c)*(1+a)/(1-c)/(1-a)
    J=F(141,100); Q=F(5,4)
    assert J>b and (J-b)**2>=1+b*b
    assert Q**2*(1-b)>=1 and 46**2>=2048
    M=2*N*46*(D2-1)*Q*J**(N-1)
    error=4*M*rho**(-k-1)/(1-1/rho)
    assert error<F(758,10**9)
    print('upper bound, units of 1e-12',int(error*10**12)+1)

if __name__=='__main__':
    lower()
    upper()
