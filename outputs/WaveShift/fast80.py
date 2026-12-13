"""One verified transform per typical plan. All preceding FFTs are proposals only."""
from search80 import *
from math import pi


class Proxy:
    def __init__(self,x,h,p,w):
        self.w=w
        self.p=p
        self.x=x
        self.h=h
        self.kappa=max(h/min(x),max(x)/h)**2
        n=len(x)
        width=max(np.dot(w,p/h),np.dot(w,h/p))*512./w.sum()
        L=1<<(int(max(1024.,2.5*max(width,sum(x/h),sum(h/x))))-1).bit_length()
        self.L=L
        theta=np.arange(1,L//2)*2.*pi/L
        self.sine=np.sin(theta)
        self.cosine=np.cos(theta)
        self.theta=theta
        # A truncated sine expansion is only used for multiplicity proposals.
        b=factors(x,h)
        a=np.zeros(L//2+1,complex)
        v=b
        for j in range(1,min(180,L//2)):
            a[j]=-1j*v.sum()/j
            v=v*b
        self.phi=len(x)*theta+np.fft.irfft(a)[1:L//2]*L
        self.basis=self.columns(p)
        self.k=np.arange(1,L//4+1)
        self.calls=0

    def columns(self,p):
        b=factors(p,self.h)[:,None]
        return self.theta+2*np.arctan2(b*self.sine,1-b*self.cosine)

    def value(self,y,dynamic=None):
        self.calls+=1
        X=self.basis if dynamic is None else dynamic
        a=self.phi-y@X
        t=np.empty(self.L//2+1,dtype=complex)
        t[0]=1.
        t[-1]=(-1.)**((len(self.x)-sum(y))%2)
        t[1:-1]=np.cos(a)-1j*np.sin(a)
        coef=np.fft.irfft(t)[1:self.L//4+1]
        return self.kappa*sqrt(float(self.k@(coef*coef)))


def suggest(x,d,goal=2.5e-7,limit=512):
    validate(x)
    require(len(x)<=limit<=512 and type(d) is int and 1<=d<=8 and
            1.e-10<=goal<=.1,'proposal dimensions')
    h,p,w=rule(x,d)
    n=len(x)
    if len(set(x))<=d:return NS(h=h,p=p,w=w,count=w.astype(int),calls=0,m=n,proxy=0.)
    px=Proxy(x,h,p,w)
    lo,hi=n-1,limit
    target=goal*.78
    while hi-lo>1:
        u=(hi+lo)//2
        v=word(w,u)
        estimate=px.value(v)
        if estimate<target:hi=u
        else:lo=u
    y=word(w,hi)
    return NS(h=h,p=p,w=w,count=y,calls=px.calls+1,m=hi,proxy=px.value(y))


def design(x,d,goal=2.5e-7,limit=512):
    t=tic()
    y=suggest(x,d,goal,limit)
    proposals=tic()-t
    m=y.m
    trials=[]
    while True:
        counts=y.count if m==y.m else word(y.w,m)
        seq=np.repeat(y.p,counts)
        z=certify(x,seq,y.h)
        trials.append(vars(z))
        if z.upper<=goal:break
        if m>=limit:
            raise ArithmeticError(f'degree cap {m} last upper {z.upper}, forced {z.forced}')
        m=min(limit,m+max(2,(m+31)//32))
    stats=dict(n=len(x),d=d,M=len(seq),shifts=y.p.tolist(),counts=counts.tolist(),
             upper=z.upper,forced=z.forced,rad=y.h,probes=y.calls,proxy=y.proxy,proposed=y.m,
             leading=float(y.w.sum()),trials=trials,proxy_ns=proposals,total_ns=tic()-t)
    return NS(h=y.h,poles=seq,bound=z.upper,stats=stats)


if __name__=='__main__':
    prepare()
    for name,x in [('ramp',np.geomspace(1.,64.,192)),('triple',np.tile([.5,1.,2.],32)),
                  ('mild',np.linspace(1.,2.,96)),('wide',np.geomspace(1.,32.,96))]:
        for d in (1,2,3):
            z=design(x,d)
            print(json.dumps(dict(name=name,**z.stats)))

