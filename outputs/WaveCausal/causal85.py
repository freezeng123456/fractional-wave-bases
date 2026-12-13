"""Checked earlier-row bases for changing fractional order, and an optional
order-specific convolution cache with verified per-history prefix slicing.
"""
from pathlib import Path
import sys,math,operator
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]/'work'
LAB=WORK/'cycle85'
for d in (HERE.parent/'WavePairs',LAB/'slabs',LAB/'fft',LAB/'prefix'):
    sys.path.insert(0,str(d))
import wave84 as w
import slabs85,prefix85,fft85
from wave84 import (Fraction,NS,require,arb,np,precision,tic,dataclass,frequencies,
                    synthesis,combine,map_history,fasttime84,time84)
from ellipse84 import up

def prepare(cache=False):
    w.prepare('pair')
    if cache:fft85.prepare()

def order(alpha):
    require(type(alpha) in (int,Fraction),'order type')
    a=Fraction(operator.index(alpha.numerator),operator.index(alpha.denominator))
    require(0<=a<=1,'order')
    return a

@dataclass(frozen=True)
class Level:
    nodes:tuple
    table:np.ndarray
    width:int
    fast:bool
    bound:float
    stats:dict

def build(scaled,src,h,p,scale,orbit,analytic):
    t=tic()
    sites=w.fastsites84.prepare_sites(p)
    with precision(192):
        nodes=tuple(v*scale for v in sites.nodes)
    sites.nodes=nodes
    t1=tic()
    k=len(nodes)
    fields=[w.make_table(NS(C=v.C[:,:k],radius=v.radius[:k]),sites) for v in orbit]
    t2=tic()
    proof=w.certify(scaled,h,src,sites,fields,scale*2048,analytic,True)
    if not proof.fast:time84.prepare()
    F=np.asfortranarray(np.column_stack([q.F for q in fields]))
    F.flags.writeable=False
    stats=dict(K=k,sites_ns=t1-t,map_ns=t2-t1,proof=proof.stats,
               table_bytes=F.nbytes,total_ns=tic()-t)
    return Level(nodes,F,proof.width,proof.fast,proof.bound,stats)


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

    def cuts(self,alpha):
        a=order(alpha)
        m=len(self.rows.stops)
        row=min(m-1,(a.numerator*m)//a.denominator)
        if 0<a<1 and row and (a.numerator*m)%a.denominator==0:
            return np.maximum(self.rows.stops[row-1],self.rows.stops[row])
        return self.rows.stops[row]

    def evaluate(self,alpha,C):
        t=tic()
        c,scale=map_history(self.chart,C,len(self.h))
        return self._evaluate(alpha,c,scale,t)

    def _evaluate(self,alpha,c,scale,t):
        alpha=order(alpha)
        stops=self.cuts(alpha)
        n,N=len(self.levels[-1].table),len(self.h)
        fields=np.empty((2,len(c)//2,n,N))
        chart=tic()-t
        start=actions=freq_ns=time_ns=assemble_ns=0
        steps=[]
        for level,end in zip(self.levels,stops.tolist()):
            if end<=start:continue
            f=tic()
            omega=frequencies(level.nodes,alpha)
            b=tic()
            r=(fasttime84 if level.fast else time84).solve(self.h[:end],omega,c[:,:end])
            d=tic()
            k=len(omega)
            for i,z in enumerate((r.u,r.v)):
                for a,pair in enumerate(np.split(z,len(c)//2)):
                    F=level.table
                    fields[i,a,:,start:end]=synthesis(F,pair.reshape(2*k,end)[:,start:],level.width)
            freq_ns+=b-f
            time_ns+=d-b
            assemble_ns+=tic()-d
            actions+=k*(end-start)
            steps.append((k,start,end))
            start=end
            if end==N:break
        require(start==N,'row coverage')
        u,v=[combine(list(parts),scale) for parts in fields]
        require(np.isfinite(u).all() and np.isfinite(v).all(),'result')
        return NS(u=u,v=v,bound=self.bound,stats=dict(total_ns=tic()-t,chart_ns=chart,
               frequency_ns=freq_ns,temporal_ns=time_ns,assembly_ns=assemble_ns,
               steps=steps,work=actions,modal_work=sum(k*j for k,i,j in steps),
               calls=0,real_calls=0,fallback=False,output_bytes=u.nbytes+v.nbytes))

    def cache(self,alpha):
        start=tic()
        alpha=order(alpha)
        n,N=len(self.levels[-1].table),len(self.h)
        require(N>=128 and N&(N-1)==0,'FFT length')
        # Use ONE valid cardinal rule for the entire convolution at this order.
        i=int(np.flatnonzero(self.cuts(alpha)==N)[0])
        level=self.levels[i]
        k=len(level.nodes)
        omega=frequencies(level.nodes,alpha)
        with precision(160):
            maximum=up(arb(2048*self.scale)**(arb(alpha.numerator)/(2*alpha.denominator)))
        impulse=np.zeros((2,N))
        impulse[:,0]=1.
        r=(fasttime84 if level.fast else time84).solve(self.h,omega,impulse)
        before=tic()
        Y=np.empty((n,2,2,N))
        for a in range(2):
            block=level.table[:,a*k:(a+1)*k]
            for j,z in enumerate((r.u,r.v)):
                Y[:,j,a,:]=synthesis(block,z[a],level.width)
        after=tic()
        bank=fft85.fit(Y)
        stats=dict(order=str(alpha),K=k,mode_ns=before-start,assembly_ns=after-before,
                   bank_ns=tic()-after,bank=bank.stats,total_ns=tic()-start)
        return Cached(self,alpha,maximum,level.bound,bank,stats)


@dataclass(frozen=True)
class Cached:
    parent:Plan
    alpha:Fraction
    maximum:float
    base:float
    bank:object
    stats:dict

    def evaluate(self,C,*,cap=2):
        start=tic()
        plan=self.parent
        N=len(plan.h)
        c,scale=map_history(plan.chart,C,N)
        t=tic()
        choice=prefix85.schedule(c,self.bank.coeff,plan.lower,plan.h[0],self.maximum,
                       1.e-6-self.base-1.e-15,cap=cap,floor=self.bank.floor)
        d=tic()
        if choice.fallback:
            y=plan._evaluate(self.alpha,c,scale,start)
            y.stats.update(fallback=True,chart_ns=t-start,dispatch_ns=d-t)
            return y
        bound=(self.base+choice.charge+2.**-300)*(1.+1.e-10)
        require(0.<bound<=1.e-6,'combined budget')
        def realpart(x):
            if len(choice.blocks)==1:
                require(choice.blocks[0][1]==N,'end')
                out=self.bank.apply(x)
                out[:,:,:choice.first]=0.
                return out
            out=np.zeros((self.bank.n,2,N))
            for i,j in choice.blocks:
                y=x.copy()
                y[:,j:]=0.
                out[:,:,i:j]=self.bank.apply(y)[:,:,i:j]
            return out
        parts=[realpart(x) for x in np.split(c,len(c)//2)]
        f=tic()
        u,v=[combine([part[:,i,:] for part in parts],scale) for i in range(2)]
        require(np.isfinite(u).all() and np.isfinite(v).all(),'FFT output')
        stats=dict(total_ns=tic()-start,chart_ns=t-start,dispatch_ns=d-t,convolve_ns=f-d,
                   blocks=choice.blocks,calls=len(choice.blocks),real_calls=len(choice.blocks)*len(parts),
                   work=0,modal_work=0,fallback=False,
                   extra=choice.charge,output_bytes=u.nbytes+v.nbytes)
        return NS(u=u,v=v,bound=bound,stats=stats)


def fit(A,B,*,N=1024,scale=1,bits=4,levels=None):
    t=tic()
    require(type(N) is int and N in (128,512,1024,1536) and
            type(scale) is int and scale in (1,65536),'family')
    prepare()
    menu=w.select(N,'pair',scale)
    p=w.decode(menu)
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
    rows=slabs85.cuts(N,scale,p,menu['R'],bits=bits,levels=levels)
    b=tic()
    orbit,meta=w.kernel84.pair(A,src[0],p)
    c=tic()
    keep=tuple(build(scaled,src,h,p[:m],scale,orbit,rows.bound) for m in rows.sizes)
    bound=max(level.bound for level in keep)
    require(0.<bound<=1.e-6,'no joint transfer')
    stats=dict(total_ns=tic()-t,source_ns=a-t,cut_ns=b-a,orbit_ns=c-b,
               levels_ns=tic()-c,levels=[x.stats for x in keep],orbit=meta,
               retained_bytes=sum(q.table.nbytes for q in keep)+h.nbytes+
                   rows.stops.nbytes+rows.sizes.nbytes)
    h.flags.writeable=False
    return Plan(h,src[1],lower,keep,rows,scale,bound,stats)

