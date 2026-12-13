"""Independent Arb acceptance of a mixed real / conjugate ellipse design.

Only upper-half pairs appear in the caller's list. The endpoints are fixed.
"""
from pathlib import Path
import sys,json,math
from types import SimpleNamespace as NS
from time import process_time_ns as tic
import numpy as np
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/'work'
sys.path.insert(0,str(ROOT.parent/'WaveRank'))
from rank79 import arb,precision,require,up

L,H=512,2048
C,D=(H+L)//2,(H-L)//2

def terms(p):
    require(type(p) is np.ndarray and p.ndim==1 and 1<=len(p)<=512
       and p.dtype in (np.float64,np.complex128),'parameters')
    pairs=p.dtype==np.complex128
    if pairs:require(len(p)<=256 and np.all((.01<=p.imag)&(p.imag<=16)),'pairs')
    require(np.all((.01<=p.real)&(p.real<=16)),'pole range')
    for slot,k in zip(*np.unique(p,return_counts=True)):
        u,v=arb(float(slot.real)),arb(float(slot.imag))
        den=(u+1)**2+v*v
        a=(u*u+v*v-1)/den
        b=2*v/den
        r2=a*a+b*b
        require(r2<1 and (a<0 or a>=0),'disk zero')
        yield a,b,r2,int(k)
        if pairs:yield a,-b,r2,int(k)

def max_speed(h):
    # q* at q*tanh(q+log h)=1, bracket where derivative crosses zero.
    a=-h.log()
    left,right=a,a+2
    require(left*(left-a).tanh()<1 and right*(right-a).tanh()>1,'max bracket')
    for _ in range(45):
        m=(left+right)/2
        v=m*(m-a).tanh()
        if v<1:left=m
        elif v>1:right=m
        else:break
    require(left>a,'max left')
    return right/(left-a).cosh()

def check(h,p,R,*,budget=5.e-7,depth=16,scale=1):
    t=tic()
    require(type(h) is np.ndarray and h.ndim==1 and 1<=len(h)<=1536 and
            h.dtype==np.float64 and np.all((h>=2.**-14)&(h<=1./64)),'halfsteps')
    require(1.05<=R<=2.97 and 1.e-14<=budget<=1.e-6 and 4<=depth<=20,'check range')
    with precision(144):
        n=len(h)
        require(type(scale) is int and scale in (1,65536),'band scale')
        R=arb(float(R))
        h1,h0=arb(float(max(h))),arb(float(min(h)))
        axes=D*(R+1/R)/2,D*(R-1/R)/2
        M,W=axes
        require(C-M>1 and (C+M)*h1**2<=1,'right half-plane and monotone order')
        pre=2*M*arb(2*scale).sqrt()*n*h1*(1+(h1/h0).sqrt())/((C-M).sqrt()*(1-1/R**2))
        stop=(arb(float(budget))/pre).log()
        rows=[]
        for a,b,r2,k in terms(p):
            rows.append((1+R**2*r2,2*R*a,2*R*b,(R**2-1)*(1-r2),k))
        base=R.log()
        # If many distinct steps are supplied, group them by sorted rank.
        hh=[(arb(float(max(v))),len(v)) for v in np.array_split(np.sort(h),min(8,n))]
        if h0==h1:hh=[(h1,n)]
        if scale>1:
            require(h0==h1 and h1==arb(1)/64,'scaled schedule')
            speed=max_speed(h1)
        def test(x0,y0,x1,y1,rise):
            # On [0,pi] both real part and |zeta| increase with y.
            sy=y1 if rise else y0
            re=C-M*x0
            rho=(re**2+(W*y0)**2).sqrt()
            w=arb(2).sqrt()*W*sy/(rho+re).sqrt()
            # Clamp to the independent half-angle bound if the box is wide.
            growth=arb(0)
            for hmax,count in hh:
                z=hmax*w/(1+hmax*hmax*rho)
                growth+=count*(z.atanh() if z<.75 else arb('.72').atanh())
            if scale>1:
                # arg(zeta) <= atan(W * max_sin / min_re). log|scaled zeta| grows with angle.
                val=(W*sy/re).atan()*speed/(rho*scale).log()
                growth=n*(val.atanh() if val<.75 else arb('.72').atanh())
            atten=base
            for d,a,b,c,k in rows:
                top=d-a*(x1 if a>=0 else x0)-b*(y0 if (b>=0)==rise else y1)
                # top bounds |1-conj(a) z|^2. It must be positive on a nonempty arc.
                require(top>0,'upper denominator')
                atten+=(k*(1+c/top).log())/2
            return growth-atten
        mid=(arb(0),arb(1))
        todo=[(0,1,mid,(arb(-1),arb(0)),False),(0,0,(arb(1),arb(0)),mid,True)]
        num=0
        max_depth=1
        worst=-1.e300
        while todo:
            lvl,i,left,right,rise=todo.pop()
            bound=test(*left,*right,rise)
            num+=1
            if bound<stop:
                max_depth=max(max_depth,lvl+1)
                worst=max(worst,up(bound))
                continue
            require(lvl+1<depth,('insufficient ellipse separation',float(bound),float(stop),i,lvl))
            angle=arb.pi()*(2*i+1)/(1<<(lvl+2))
            center=(angle.cos(),angle.sin())
            todo.append((lvl+1,2*i+1,center,right,rise))
            todo.append((lvl+1,2*i,left,center,rise))
        result=up(pre*arb(worst).exp())
        require(0<result<=budget,'rounded certificate')
        return NS(bound=result,intervals=num,max_depth=max_depth,groups=len(rows),
                  hbins=len(hh),time_ns=tic()-t)

def decode(r):
    pars=r['params']
    cc=bool(any(b for a,b,k in pars))
    return np.concatenate([np.full(k,complex(a,b) if cc else a) for a,b,k in pars])

if __name__=='__main__':
    for line in open(ROOT/'results/proposals.jsonl'):
        r=json.loads(line)
        try:
            s=vars(check(np.full(r['N'],1/64.),decode(r),r['R']))
        except ArithmeticError as e:
            s={'failure':str(e)}
        print(json.dumps(dict(N=r['N'],kind=r['kind'],k=r['k'],**s)),flush=True)

