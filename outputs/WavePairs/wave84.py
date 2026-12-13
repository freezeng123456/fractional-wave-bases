"""Fractional midpoint on a known spectral band with one family-wide setup bound."""
from ellipse84 import ROOT,WORK,check,decode,require,precision,arb,NS,np,sys,json,tic
from dataclasses import dataclass
from fractions import Fraction
LAB=WORK/'cycle84'
for d in (ROOT.parent/'FracWave',LAB/'kernel',LAB/'real',LAB/'pair',LAB/'fasttime'):
    sys.path.insert(0,str(d))
from sites82 import make_table,frequencies,U,PAD
from block81 import lift,march79,map_history,synthesis,combine,depth
from transfer82 import moments,envelope,gain
import fasttime84,time84,real84,kernel84,fastsites84


def prepare(method,fast=True):
    (fasttime84 if fast else time84).prepare()
    if method in ('pair','multi'):
        if method=='pair':fastsites84.prepare()
        kernel84.prepare()
    elif method=='poly':
        real84.prepare_poly()
    else:
        real84.bank82.prepare()
        real84.basis82.prepare()


def certify(A,h,src,sites,fields,upper,analytic,fast):
    # Same positive transfer as C82. The time envelope needs one row per unique step.
    t=tic()
    dual=moments(A,h,src,sites.nodes,fields,False)
    unique,inv=np.unique(h,return_inverse=True)
    rho,waves=envelope(unique,sites.nodes,dual,upper,4)
    def influence(v):
        require(np.all((v>=0)&(v<=2.**50)),'bounds')
        return (rho*(waves@v.T).transpose(0,2,1)).sum(axis=1)
    E=influence(np.array([x.err for x in fields]))
    F=influence(np.array([x.norm for x in fields]))
    require(np.max(F)>0.,'missing field')
    def estimate(theta):
        if len(unique)==1:return float(np.max(theta))*len(h)*1.27324*PAD
        return float(np.max(gain(h,theta[:,inv])))
    k=2*len(sites.nodes)
    trials=[]
    for w in dict.fromkeys([k,min(128,k),min(64,k),int(np.ceil(np.sqrt(k))),min(8,k)]):
        path=w+depth(k,w)+2
        coeff=((12.*len(h)+6. if fast else 5.1)+path)*U*PAD
        numeric=estimate(E+coeff*F)
        bound=(analytic+numeric+2.**-310)*PAD
        trials.append(dict(bound=bound,width=w,path=path,numeric=numeric))
        if 0.<bound<=1.e-6:break
    if fast and not 0.<bound<=1.e-6:
        r=certify(A,h,src,sites,fields,upper,analytic,False)
        r.stats.update(failed_fast=trials,total_ns=tic()-t)
        return r
    require(0.<bound<=1.e-6,('no finite precision certificate',trials[-1]))
    return NS(bound=bound,width=w,fast=fast,stats=dict(fast=fast,trials=trials,spatial=estimate(E),
              assembly=estimate(coeff*F),dual=dual.tolist(),total_ns=tic()-t))


@dataclass(frozen=True)
class Plan:
    h:np.ndarray
    chart:tuple
    nodes:tuple
    table:np.ndarray
    width:int
    bound:float
    stats:dict
    fast:bool

    def evaluate(self,alpha,C):
        require(0.<self.bound<=1.e-6,'uncertified plan')
        t=tic()
        c,scale=map_history(self.chart,C,len(self.h))
        a=tic()
        omega=frequencies(self.nodes,alpha)
        b=tic()
        r=(fasttime84 if self.fast else time84).solve(self.h,omega,c)
        d=tic()
        def assemble(x):
            return combine([synthesis(self.table,pair.reshape(self.table.shape[1],-1),self.width)
                   for pair in np.split(x,len(x)//2)],scale)
        u,v=assemble(r.u),assemble(r.v)
        require(np.isfinite(u).all() and np.isfinite(v).all(),'field range')
        stats=dict(total_ns=tic()-t,chart_ns=a-t,frequency_ns=b-a,temporal_ns=d-b,
                   assembly_ns=tic()-d,temporal=r.stats,output_bytes=u.nbytes+v.nbytes)
        return NS(u=u,v=v,bound=self.bound,stats=stats)


def select(N,method,scale):
    rows=[json.loads(x) for x in (ROOT/'results/menu.jsonl').read_text().splitlines()]
    choices=[r for r in rows if r['kind']==method and r['N']==N and r['scale']==scale]
    require(len(choices)==1,'supply a proposal or use an available menu entry')
    return choices[0]


def fit(A,B,h,*,method='pair',scale=1,proposal=None):
    begin=tic()
    require(type(h) is np.ndarray and h.dtype==np.float64 and h.ndim==1 and
            1<=len(h)<=1536 and np.all((h>=2.**-14)&(h<=1./64)),'schedule')
    require(type(scale) is int and scale in (1,65536),'band scale')
    require(method in ('poly','real','pair','multi'),'unknown method')
    h=h.copy()
    fast=bool(np.all(h==1./64))
    prepare(method,fast)
    r=select(len(h),method,scale) if proposal is None else proposal
    p=decode(r)
    cc=method in ('pair','multi')
    require(p.dtype==(np.complex128 if cc else np.float64),'menu type')
    A=march79._stiffness(A)
    rows=abs(A)@np.ones(A.shape[0])
    require(np.max(rows)<=2048 and np.min(2*A.diagonal()-rows)>=512,'spectral bounds')
    require(type(B) is np.ndarray and B.shape==(A.shape[0],2),'source')
    scaled=A*scale
    src=lift(scaled,B)
    a=tic()
    analytic=check(h,p,r['R'],scale=scale)
    b=tic()
    sites=(fastsites84 if cc else real84).prepare_sites(p)
    if scale!=1:
        with precision(192):sites.nodes=tuple(z*scale for z in sites.nodes)
    c=tic()
    orbits,stats=(kernel84 if cc else real84).pair(A,src[0],p)
    d=tic()
    fields=[make_table(orbit,sites) for orbit in orbits]
    del orbits
    e=tic()
    proof=certify(scaled,h,src,sites,fields,2048*scale,analytic.bound,fast)
    if fast and not proof.fast:time84.prepare()
    table=np.asfortranarray(np.column_stack([x.F for x in fields]))
    table.flags.writeable=h.flags.writeable=False
    stats=dict(setup_ns=a-begin,contour_ns=b-a,sites_ns=c-b,orbit_ns=d-c,
               map_ns=e-d,finalize_ns=tic()-e,sites=sites.stats,orbit=stats,
               analytic=vars(analytic),proof=proof.stats,maps=[y.stats for y in fields],
               retained_bytes=table.nbytes+h.nbytes,total_ns=tic()-begin)
    return Plan(h,src[1],sites.nodes,table,proof.width,proof.bound,stats,proof.fast)

