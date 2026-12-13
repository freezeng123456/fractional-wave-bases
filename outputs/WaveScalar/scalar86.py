"""One real combination of displacement and velocity, with a causal decoder."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
LAB=ROOT.parents[1]/'work'/'cycle86'
for path in (ROOT.parent/'WaveCausal',LAB/'decode',LAB/'fft'):
    sys.path.insert(0,str(path))
import causal85 as base
from causal85 import (w,order,Fraction,NS,np,require,arb,precision,up,tic,
                      fasttime84,time84,slabs85,prefix85,dataclass,
                      frequencies,map_history,synthesis)
import fft86,decode86,blocks86
from dataclasses import replace
TOL=1.e-6
ANALYTIC=1.35e-7
TRANSFER=2.24
RESERVE=1.e-12

def prepare(cache=False,scan=False):
    base.prepare(False)
    (blocks86 if scan else decode86).prepare()
    if cache:fft86.prepare()

def edge(scale,a):
    with precision(160):
        b=arb(2048*scale)**(arb(a.numerator)/(2*a.denominator))
        sigma=up(b)
        require(b<=arb(sigma) and arb(sigma)<=b*(1+2.**-40) and 1.<=sigma<=16384.,'band')
        return sigma

def transform(z,scale,sigma,scan):
    # Apply a common power of two to the single normalized field.
    z*=scale
    pair=(blocks86 if scan else decode86).solve(z,sigma)
    require(pair.rel<=5.e-14 and pair.floor<=2.**-900,'decoder allowance')
    return pair.u,pair.v

def decode(z,scale,sigma,scan):
    if len(z)==1:return transform(z[0],scale,sigma,scan)
    u,v=transform(z[0],scale,sigma,scan)
    a,b=transform(z[1],scale,sigma,scan)
    x=np.empty(u.shape,np.complex128)
    y=np.empty(v.shape,np.complex128)
    x.real,x.imag,y.real,y.imag=u,a,v,b
    return x,y

def signal(level,alpha,sigma,h,c,start=0):
    a=tic()
    om=frequencies(level.nodes,alpha)
    b=tic()
    r=(fasttime84 if level.fast else time84).solve(h,om,c)
    f=tic()
    x=r.u[:,:,start:]*sigma
    x+=r.v[:,:,start:]
    return x,b-a,f-b,tic()-f

@dataclass(frozen=True)
class Plan:
    h:np.ndarray
    chart:tuple
    lower:object
    levels:tuple
    rows:object
    scale:int
    bound:float
    stats:dict
    scan:bool
    cuts=base.Plan.cuts

    def evaluate(self,alpha,C):
        t=tic()
        c,scale=map_history(self.chart,C,len(self.h))
        return self._evaluate(alpha,c,scale,t)

    def _evaluate(self,alpha,c,scale,t):
        alpha=order(alpha)
        sigma=edge(self.scale,alpha)
        stops=self.cuts(alpha)
        n,N=len(self.levels[-1].table),len(self.h)
        x=np.empty((len(c)//2,n,N))
        chart=tic()-t
        start=actions=freq_ns=time_ns=signal_ns=assemble_ns=0
        steps=[]
        for level,end in zip(self.levels,stops.tolist()):
            if end<=start:continue
            r,dt,dt1,dt2=signal(level,alpha,sigma,self.h[:end],c[:,:end],start)
            freq_ns+=dt
            time_ns+=dt1
            signal_ns+=dt2
            d=tic()
            k=len(level.nodes)
            for a,pair in enumerate(np.split(r,len(c)//2)):
                x[a,:,start:end]=synthesis(level.table,pair.reshape(2*k,end-start),level.width)
            assemble_ns+=tic()-d
            actions+=k*(end-start)
            steps.append((k,start,end))
            start=end
            if end==N:break
        require(start==N,'coverage')
        d=tic()
        u,v=decode(x,scale,sigma,self.scan)
        require(np.isfinite(u).all() and np.isfinite(v).all(),'finite signal outputs')
        return NS(u=u,v=v,bound=self.bound,stats=dict(total_ns=tic()-t,chart_ns=chart,
               frequency_ns=freq_ns,temporal_ns=time_ns,signal_ns=signal_ns,
               assembly_ns=assemble_ns,decode_ns=tic()-d,
               steps=steps,work=actions,modal_work=sum(k*j for k,i,j in steps),
               calls=0,real_calls=0,fallback=False,output_bytes=u.nbytes+v.nbytes))

    def cache(self,alpha):
        start=tic()
        alpha=order(alpha)
        n,N=len(self.levels[-1].table),len(self.h)
        require(N>=128 and N&(N-1)==0,'FFT length')
        sigma=edge(self.scale,alpha)
        i=int(np.flatnonzero(self.cuts(alpha)==N)[0])
        level=self.levels[i]
        k=len(level.nodes)
        impulse=np.zeros((2,N))
        impulse[:,0]=1.
        r,*_=signal(level,alpha,sigma,self.h,impulse)
        before=tic()
        Y=np.empty((n,2,N))
        for a in range(2):
            block=level.table[:,a*k:(a+1)*k]
            Y[:,a,:]=synthesis(block,r[a],level.width)
        after=tic()
        bank=fft86.fit(Y)
        stats=dict(order=str(alpha),K=k,mode_ns=before-start,assembly_ns=after-before,
                   bank_ns=tic()-after,bank=bank.stats,total_ns=tic()-start)
        return Cached(self,alpha,sigma,level.bound*TRANSFER+RESERVE,bank,stats)


@dataclass(frozen=True)
class Cached:
    parent:Plan
    alpha:Fraction
    sigma:float
    base:float
    bank:object
    stats:dict

    def evaluate(self,C,*,cap=2):
        start=tic()
        plan=self.parent
        N=len(plan.h)
        c,scale=map_history(plan.chart,C,N)
        t=tic()
        coeff=np.zeros((2,2))
        coeff[1,:]=self.bank.coeff
        choice=prefix85.schedule(c,coeff,plan.lower,plan.h[0],self.sigma,
                                  TOL-self.base-1.e-15,cap=cap,floor=self.bank.floor)
        d=tic()
        if choice.fallback:
            y=plan._evaluate(self.alpha,c,scale,start)
            y.stats.update(fallback=True,chart_ns=t-start,dispatch_ns=d-t)
            return y
        bound=(self.base+choice.charge)*(1.+1.e-10)
        require(0.<bound<=TOL,'combined budget')
        def realpart(x):
            if len(choice.blocks)==1:
                require(choice.blocks[0][1]==N,'end')
                out=self.bank.apply(x)
                out[:,:choice.first]=0.
                return out
            out=np.zeros((self.bank.n,N))
            for i,j in choice.blocks:
                y=x.copy()
                y[:,j:]=0.
                out[:,i:j]=self.bank.apply(y)[:,i:j]
            return out
        parts=[realpart(x) for x in np.split(c,len(c)//2)]
        f=tic()
        u,v=decode(parts,scale,self.sigma,plan.scan)
        require(np.isfinite(u).all() and np.isfinite(v).all(),'FFT output')
        stats=dict(total_ns=tic()-start,chart_ns=t-start,dispatch_ns=d-t,convolve_ns=f-d,
                   decode_ns=tic()-f,blocks=choice.blocks,calls=len(choice.blocks),
                   real_calls=len(choice.blocks)*len(parts),work=0,modal_work=0,fallback=False,
                   extra=choice.charge,output_bytes=u.nbytes+v.nbytes)
        return NS(u=u,v=v,bound=bound,stats=stats)


def level(scaled,src,h,p,scale,orbit,analytic):
    # Make C84 try narrower products or compensated time steps if its ordinary
    # budget passes but does not leave enough room for the signal decoder.
    guard=5.60e-7
    entry=base.build(scaled,src,h,p,scale,orbit,analytic+guard)
    actual=(entry.bound-guard)*(1.+1.e-10)
    require(analytic<actual<4.42e-7,'reserved transfer')
    return replace(entry,bound=actual)


def fit(A,B,*,N=1024,scale=1,bits=4,levels=None,scan=False):
    t=tic()
    require(type(N) is int and N in (128,512,1024,1536) and
            type(scale) is int and scale in (1,65536),'family')
    require(type(scan) is bool,'scan')
    prepare(scan=scan)
    menu=w.select(N,'pair',scale)
    q=w.decode(menu)
    require(len(q)>0 and np.all(q==q[0]),'repeated pair')
    p=np.full(len(q)+1,q[0])
    h=np.full(N,1./64)
    A=w.march79._stiffness(A)
    sums=abs(A)@np.ones(A.shape[0])
    require(np.max(sums)<=2048 and np.min(2*A.diagonal()-sums)>=512,'band')
    require(type(B) is np.ndarray and B.shape==(A.shape[0],2),'sources')
    scaled=A*scale
    src=w.lift(scaled,B)
    lower=prefix85.summary(src[0])
    a=tic()
    if levels is None:
        levels=((.25,.5,.75,1.) if scale==1 else (.45,.65,.82,1.)) if N>=512 else (1.,)
    rows=slabs85.cuts(N,scale,p,menu['R'],bits=bits,levels=levels,budget=ANALYTIC)
    b=tic()
    orbit,meta=w.kernel84.pair(A,src[0],p)
    c=tic()
    keep=tuple(level(scaled,src,h,p[:m],scale,orbit,rows.bound) for m in rows.sizes)
    bound=TRANSFER*max(level.bound for level in keep)+RESERVE
    require(0.<bound<=TOL,('signal transfer',bound))
    stats=dict(total_ns=tic()-t,source_ns=a-t,cut_ns=b-a,orbit_ns=c-b,
               levels_ns=tic()-c,levels=[x.stats for x in keep],orbit=meta,
               retained_bytes=sum(q.table.nbytes for q in keep)+h.nbytes+
                   rows.stops.nbytes+rows.sizes.nbytes)
    h.flags.writeable=False
    return Plan(h,src[1],lower,keep,rows,scale,bound,stats,scan)

