from wave82 import *
from spectral82 import Tensor,assemble,specmode
from ref82 import Oracle
import json

def example(m=20,n=22,seed=217):
    rng=np.random.default_rng(seed)
    w0,w1=[np.rint(2.**rng.uniform(3.,24.,size-1)).astype(np.int64) for size in (m,n)]
    A=assemble(w0,w1)
    upper=int(max(abs(A)@np.ones(n*m)))
    h=np.geomspace(.0006,.03,96)
    rng.shuffle(h)
    x,y=np.indices((m,n)).reshape((2,-1))
    p=(-1)**(x+y)
    f=(x<m//2).astype(np.int64)
    B=np.column_stack((2**56*p+f,3*(2**56*p+f)+p))
    v=rng.uniform(-1.,1.,(len(h),2))
    c=np.tile([-3.,1.],(len(h),1))
    c[:34]=0.
    c2=c.copy()
    c2[65:,1]=np.nextafter(1.,0.)
    return NS(w0=w0,w1=w1,A=A,B=B,h=h,upper=upper,
              queries=[(Fraction(1,2),c),(Fraction(5,7),c2),(1,v),(0,c+1j*c2),
                       (Fraction(1,2**200),c2),(Fraction(31,32),c+1j*v)])


def run(m,n):
    d=example(m,n)
    p=fit(d.A,d.B,d.h,d.upper,inspect=True)
    q=Tensor(d.w0,d.w1,d.A,d.B,d.h,d.upper,inspect=True)
    oracle=Oracle(d.w0,d.w1,d.B,d.h,bits=192)
    print('plans',m,n,p.bound,p.stats['total_ns'],q.stats)
    for a,c in d.queries:
        for method,plan in [('rational',p),('tensor',q)]:
            if plan.bound>1.e-6:continue
            z=plan.evaluate(a,c)
            up=oracle.check(a,c,z.u,z.v)
            print('audit',method,str(a),len(up),max(up),plan.bound,z.stats['total_ns'])
            require(max(up)<=plan.bound,'false certificate')

if __name__=='__main__':
    prepare()
    specmode.prepare()
    run(5,6)
    run(32,33)

