"""A common wave interpolant with a causal one- or two-coordinate representation."""
from pathlib import Path
import sys,math
HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]/'work'/'cycle87'
for p in (HERE.parent/'WaveScalar', LAB/'codec',LAB/'time'):
    sys.path.insert(0,str(p))
from scalar86 import (w,order,Fraction,NS,np,require,arb,precision,up,tic,dataclass,
                      time84,slabs85,map_history,synthesis,frequencies,edge)
import placement87,codec87,var87
TOL=1.e-6
IDEAL=1.5e-7
PAD=w.PAD

def prepare(mode='auto'):
    w.prepare('pair',False)
    var87.prepare()
    if mode!='plain':codec87.prepare()

def poles(h,scale):
    # All orders, all schedules. The sech multiplier is at most 1.
    row=w.select(512,'pair',1)
    p=w.decode(row)[:1]
    with precision(160):
        R=arb(row['R'])
        M=384*(R+1/R)
        require(1<R and M<1279,'ellipse')
        top,bot=arb(float(max(h))),arb(float(min(h)))
        pre=2*M*(arb(2*scale)/(1280-M)).sqrt()*len(h)*top*(1+(top/bot).sqrt())/(1-R**-2)
        gap=(pre/arb(IDEAL)).log()-R.log()
        pairs=1
        for gain,lo,hi,phi in slabs85._arc_bounds(R,p,128):
            penalty=gap+(len(h)-1)*(phi/2).sin().atanh()
            pairs=max(pairs,math.ceil(up(penalty/gain)))
            if not pairs*gain>=penalty:pairs+=1
            require(pairs*gain>=penalty,'contour')
        require(pairs<=256,'site budget')
    return np.full(pairs,p[0])

def band(scale,alpha):
    b=edge(scale,alpha)
    with precision(160):
        low=arb(512*scale)**(arb(alpha.numerator)/(2*alpha.denominator))
        a=max(1.,math.nextafter(float(low.lower()),0.))
        require((a==1. or low>=arb(a)) and b*b<6*a*a,'lower endpoint')
    return a,b

def budget(A,h,src,nodes,fields,upper):
    # Preserve the unamplified table error by decoding the exact table first.
    v,idx=np.unique(h,return_inverse=True)
    dual=w.moments(A,h,src,nodes,fields,False)
    rho,waves=w.envelope(v,nodes,dual,upper,4)
    def charge(x):
        x=np.asarray(x)
        require(np.all((x>=0.)&(x<=2.**50)) and np.max(x)>0.,'table norms')
        z=(rho*(waves@x.T).transpose(0,2,1)).sum(axis=1)
        return w.gain(h,z[:,idx])*PAD
    E,F=charge([f.err for f in fields]),charge([f.norm for f in fields])
    require(np.all(np.isfinite(E+F)),'budget')
    E.flags.writeable=F.flags.writeable=False
    return E,F

def options(K,err,growth,G,dr,n=0):
    trials=[]
    k=K*2
    for width in dict.fromkeys([k,min(k,128),min(k,64),math.ceil(math.sqrt(k)),min(k,8)]):
        depth=width+w.depth(k,width)+2
        coeff=((3.*n+5. if n else 5.1)+(3.3 if dr else 0.))+depth
        raw=err+G*coeff*w.U*growth*PAD
        # Physical -> code uses G even if no distortion promise is requested.
        bound=(IDEAL+raw+dr*(G*(1+IDEAL+err)+raw)+1.e-12)*PAD
        trials.append(dict(width=width,depth=depth,raw=raw,bound=bound))
        if 0.<bound<=TOL:return NS(width=width,bound=bound,trials=trials)
    return NS(width=0,bound=None,trials=trials)

@dataclass(frozen=True)
class Plan:
    plain:w.Plan
    scale:int
    E:np.ndarray
    F:np.ndarray
    mode:str
    stats:dict

    def at(self,alpha):
        t=tic()
        alpha=order(alpha)
        p=self.plain
        idx=min(len(self.E)-1,len(self.E)*alpha.numerator//alpha.denominator)
        e,f=float(self.E[idx]),float(self.F[idx])
        stats=dict(E=e,F=f,attempts=[],requested=self.mode)
        def ready(mode,code,q,fast):
            stats.update(fast=fast,mode=mode,setup_ns=tic()-t,width=q.width,bound=q.bound,
                    bytes=0 if code is None else code.stats['retained_bytes'])
            return Query(p,alpha,code,q.width,q.bound,stats,fast)
        n=len(p.h)
        if self.mode!='plain':
            a,b=band(self.scale,alpha)
            for method in (['six'] if self.mode=='six' else ['free','six']):
                if method=='six':
                    loc=placement87.plan(p.h,a,b,6)
                    reset=loc.reset
                else:reset=np.zeros(len(p.h),dtype=bool)
                code=codec87.fit(p.h,b,reset)
                amp=code.amp(a)
                q=options(len(p.nodes),e,f,amp,code.decode_rel,n)
                stats['attempts'].append(dict(a=a,b=b,G=amp,mode=method,codec=code.stats,
                        placement=(loc.stats if method=='six' else None),trials=q.trials))
                if q.width:return ready(method,code,q,True)
        q=options(len(p.nodes),e,f,1.,0.,n)
        if q.width:return ready('plain',None,q,True)
        if self.mode!='plain':
            q=options(len(p.nodes),e,f,amp,code.decode_rel)
            stats['attempts'][-1]['slow_trials']=q.trials
            if q.width:return ready(method,code,q,False)
        q=options(len(p.nodes),e,f,1.,0.)
        require(q.width,'no physical certificate')
        return ready('plain',None,q,False)

    def evaluate(self,alpha,C):
        return self.at(alpha).evaluate(C)

@dataclass(frozen=True)
class Query:
    plain:w.Plan
    alpha:Fraction
    code:object
    width:int
    bound:float
    stats:dict
    fast:bool

    def evaluate(self,C):
        p,code=self.plain,self.code
        require(0<self.bound<=TOL,'certificate')
        t=tic()
        c,scale=map_history(p.chart,C,len(p.h))
        omega=frequencies(p.nodes,self.alpha)
        a=tic()
        r=(var87 if self.fast else time84).solve(p.h,omega,c)
        b=tic()
        if code is None:
            def field(x):
                return w.combine([synthesis(p.table,pair.reshape(p.table.shape[1],-1),self.width)
                                  for pair in np.split(x,len(c)//2)],scale)
            u,v=field(r.u),field(r.v)
            require(np.isfinite(u).all() and np.isfinite(v).all(),'field range')
            stats=dict(total_ns=tic()-t,chart_freq_ns=a-t,temporal_ns=b-a,
                       assembly_ns=tic()-b,output_bytes=u.nbytes+v.nbytes)
            return NS(u=u,v=v,bound=self.bound,stats=stats)
        signals=code.encode(r.u,r.v)
        del r
        f=tic()
        y=[]
        for pair in np.split(signals,len(c)//2):
            z=synthesis(p.table,pair.reshape(p.table.shape[1],-1),self.width)
            z*=scale
            y.append(z)
        del signals,pair,z
        g=tic()
        x=code.decode(y[0])
        if len(y)==1:u,v=x.u,x.v
        else:
            z=code.decode(y[1])
            u=np.empty_like(x.u,dtype=np.complex128)
            v=np.empty_like(u)
            u.real,u.imag=x.u,z.u
            v.real,v.imag=x.v,z.v
        require(np.isfinite(u).all() and np.isfinite(v).all(),'field range')
        stats=dict(total_ns=tic()-t,chart_freq_ns=a-t,temporal_ns=b-a,encode_ns=f-b,
                   assembly_ns=g-f,decode_ns=tic()-g,output_bytes=u.nbytes+v.nbytes)
        return NS(u=u,v=v,bound=self.bound,stats=stats)

def fit(A,B,h,*,scale=65536,mode='auto'):
    t=tic()
    require(type(h) is np.ndarray and h.dtype==np.float64 and h.ndim==1 and
           1<=len(h)<=768 and np.all((h>=2.**-14)&(h<=1./64)),'schedule')
    require(type(scale) is int and scale in (1,65536) and mode in ('plain','six','auto'),'mode')
    h=h.copy()
    prepare(mode)
    A=w.march79._stiffness(A)
    rows=abs(A)@np.ones(A.shape[0])
    require(np.max(rows)<=2048 and np.min(2*A.diagonal()-rows)>=512,'spectral bounds')
    require(type(B) is np.ndarray and B.shape==(A.shape[0],2),'source')
    scaled=A*scale
    src=w.lift(scaled,B)
    a=tic()
    p=poles(h,scale)
    b=tic()
    sites=w.fastsites84.prepare_sites(p)
    with precision(192):
        nodes=tuple(z*scale for z in sites.nodes)
    sites.nodes=nodes
    c=tic()
    orbits,orbit_stats=w.kernel84.pair(A,src[0],p)
    d=tic()
    fields=[w.make_table(orbit,sites) for orbit in orbits]
    del orbits
    g=tic()
    E,F=budget(scaled,h,src,nodes,fields,2048*scale)
    worst=options(len(nodes),max(E),max(F),1.,0.)
    require(worst.width,('physical budget exceeded',worst.trials[-1]))
    table=np.asfortranarray(np.column_stack([x.F for x in fields]))
    table.flags.writeable=h.flags.writeable=False
    stats=dict(mode=mode,K=len(nodes),source_ns=a-t,contour_ns=b-a,sites_ns=c-b,
               orbit_ns=d-c,map_ns=g-d,cert_ns=tic()-g,total_ns=tic()-t,
               E=E.tolist(),F=F.tolist(),plain=worst.trials,
               retained_bytes=h.nbytes+table.nbytes+E.nbytes+F.nbytes)
    plain=w.Plan(h,src[1],nodes,table,worst.width,worst.bound,stats,False)
    return Plan(plain,scale,E,F,mode,stats)

