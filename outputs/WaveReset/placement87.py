"""Certified minimal extra rows. No floating rounding in the controller.

The public compressed design here assumes D>(b/a)^2. All values are
interpreted as exact binary64 inputs. Row numbers use Python indices.
"""
import numpy as np
from fractions import Fraction
from types import SimpleNamespace as NS
from time import process_time_ns as clock
from math import gcd

def require(ok,why):
    if not ok:raise ArithmeticError(why)

def _constants(c,e):
    L=max(c.denominator,e.denominator)
    require(c>0 and e>0 and L&(L-1)==0,'positive dyadics')
    return int(c*L),int(e*L),L

def _matrix(h,k,par,past):
    # Row quadratic in the incoming and outgoing midpoint boundary states.
    c,e,L=par
    M=h+k
    v=c*(1<<134)
    f=2*h*L
    A=f*(v+e*k*k)
    C=f*(v+e*h*h)
    det=((4*h*h*c*e)<<67)
    one=(L*L*M*M)<<67
    g=A|C|det|one
    shift=(g&-g).bit_length()-1
    if past:A,C=C,A
    return A>>shift,det>>shift,one>>shift,C>>shift

def _enclose(m,x,y,bits):
    # Actual argument in [x,y]/2^bits.  All maps are nondecreasing.
    a,b,c,d=m
    e,f=b<<bits,d<<bits
    z=(a*x+e)<<bits
    low=z//(c*x+f)
    hi=-(-((a*y+e)<<bits)//(c*y+f))
    return low,hi

def _exact(seq,x,y):
    for m in seq:
        a,b,c,d=m
        x,y=a*x+b*y,c*x+d*y
    return x,y

def _compare(back,fwd,j,stop):
    # Cut after j-1. Future runs j,...,stop-1 only. The next reset starts at stop.
    x,y=_exact(reversed(back[j:stop]),0,1)
    u,v=_exact(fwd[:j],1,0)
    return x*v>y*u

def plan(h,a,b,D,*,bits=96):
    tm=clock()
    require(type(h) is np.ndarray and h.dtype==np.float64 and h.ndim==1 and
          1<=len(h)<=2048 and np.all((2.**-14<=h)&(h<=1./8)),'steps')
    require(all(type(t) in (int,float,np.float64) for t in (a,b,D)) and
         1<=a<=b<=16384 and 1<D<=2**32 and type(bits) is int and 8<=bits<=256,'numbers')
    a,b,D=(Fraction(float(t)) for t in (a,b,D))
    fpar=_constants(D-1,D*a*a-b*b)
    bpar=_constants(Fraction(1),b*b)
    # h>=2^-14 has denominator at most 2^66. Multiplication by 2^67 is exact.
    H=[int(x) for x in np.ldexp(h,67).tolist()]+[0]
    n=len(h)
    fs,bs,seen=[],[],{}
    for hj,k in zip(H,H[1:]):
        key=hj,k
        if key not in seen:
            seen[key]=_matrix(hj,k,fpar,True),_matrix(hj,k,bpar,False)
        m,w=seen[key]
        fs.append(m)
        bs.append(w)
    setup=clock()
    A,_,C,_=fs[0]
    x,y=(A<<bits)//C,-(-(A<<bits)//C)
    F=[(x,y)]
    for m in fs[1:]:
        x,y=_enclose(m,x,y,bits)
        F.append((x,y))
    # Backward coverage from the next selected extra row.
    x=y=0
    stop=n
    mask=np.zeros(n,dtype=np.bool_)
    windows=[]
    exact=[]
    for j in range(n-1,0,-1):
        x,y=_enclose(bs[j],x,y,bits)
        lo,hi=F[j-1]
        if y<=lo:continue
        if x<=hi:
            exact.append(j)
            if not _compare(bs,fs,j,stop):continue
        mask[j]=True
        windows.append((j,stop))
        stop=j
        x=y=0
    mask.flags.writeable=False
    return NS(reset=mask,windows=windows[::-1],exact=exact[::-1],
              stats=dict(bits=bits,groups=len(seen),rows=n,extras=len(windows),
                   exact=len(exact),setup_ns=setup-tm,total_ns=clock()-tm))

