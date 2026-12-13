"""One request at a time, with actual time blocks and fixed-order checked setup."""
import sys, math, time, ctypes
from pathlib import Path
HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]/'work'/'cycle89'
for path in [HERE.parent/'WaveReset',LAB/'scan',LAB/'pd']:
    sys.path.insert(0,str(path))
import wave87 as old
from wave87 import (w,Fraction,order,NS,np,require,arb,precision,up,
                    map_history,synthesis,frequencies,codec87,var87)
import direct81,scan89
from concurrent.futures import wait
from dataclasses import dataclass
wall=time.perf_counter_ns
cpu=time.process_time_ns
S=65536
GOAL=1.e-6
EPS=1.5e-7

def blas():
    import scipy
    result={}
    for module,tag in ((np,'64_'),(scipy,'')):
        libpath=Path(module.__file__).parent/'.dylibs'/('libopenblas'+tag+'.0.dylib')
        lib=ctypes.CDLL(str(libpath))
        count=getattr(lib,'openblas_get_num_threads'+tag)()
        result[module.__name__]=count
        require(count==1,'one library thread')
    return result

def prepare(method):
    if method=='c87':old.prepare('auto')
    elif method=='march':direct81.prepare()
    elif method=='pd':
        import control89
        control89.prepare()
    else:
        require(method in ('serial','two','scan'),'method')
        w.real84.prepare_poly()
        var87.prepare()
        if method!='two':codec87.prepare()
        if method=='scan':scan89.prepare()

def tile(pool,count,f):
    if pool is None:
        return [f(i) for i in range(count)]
    jobs=[pool.submit(f,j) for j in range(count)]
    wait(jobs)
    return [j.result() for j in jobs]

def degree(h,alpha):
    # A charged fixed-order design. T_K on [512,2048], s = 65536.
    vals,counts=np.unique(h,return_counts=True)
    proposals=[]
    with precision(160):
        a=arb(alpha.numerator)/alpha.denominator
        top,bot=arb(float(max(h))),arb(float(min(h)))
        for radius in (1.625,1.875,2.,2.25,2.5,2.75,2.875):
            R=arb(radius)
            M=384*(R+1/R)
            W=384*(R-1/R)
            require(M<1279,'ellipse')
            phi=(W/(1280**2-M*M).sqrt()).atan()
            y=(phi*a/2).sin()
            lo=(S*(1280-M))**(a/2)
            hi=(S*(1280+M))**(a/2)
            growth=arb(0)
            for val,mult in zip(vals,counts):
                z=lo*float(val)
                v=hi*float(val)
                peak=2*z/(1+z*z) if z>1 else 2*v/(1+v*v) if v<1 else arb(1)
                growth+=int(mult)*(y*peak).atanh()
            pre=2*M*(arb(2*S)/(1280-M)).sqrt()*len(h)*top*(1+(top/bot).sqrt())/(1-R**-2)
            total=growth+(pre/arb(EPS)).log()
            K=max(2,math.ceil(up(total/R.log())))
            if not K*R.log()>=total:K+=1
            require(K*R.log()>=total,'analytic budget')
            proposals.append((K,radius))
    k,R=min(proposals)
    require(k<=513,'degree cap')
    return np.ones(k-1),dict(K=k,R=R,proposals=proposals)

def proof(h,K,E,F,alpha,code,scan):
    idx=min(len(E)-1,len(E)*alpha.numerator//alpha.denominator)
    d=2*K+3
    c=(3*len(h)+5.+d+(3.3 if code else 0.))*w.U*w.PAD
    # Telescoping absolute row gain in the upper frequency metric.
    f=1.415 if code else 1.
    r=float(E[idx])+f*c*float(F[idx])
    g=dr=0.
    if code:
        a,b=old.band(S,alpha)
        g=code.amp(a)
        dr=scan89.coeff(len(h)).rel if scan else code.decode_rel
    bound=(EPS+r+dr*(g*(1+EPS+float(E[idx]))+r)+1.e-12)*w.PAD
    require(0.<bound<=GOAL,('numerical budget',bound))
    return bound,dict(E=float(E[idx]),F=float(F[idx]),path=d,r=r,G=g,decoder=dr,bound=bound)

@dataclass(frozen=True)
class BlockPlan:
    method:str
    pool:object
    workers:int
    chart:tuple
    h:np.ndarray
    omega:np.ndarray
    table:np.ndarray
    code:object
    bound:float
    stats:dict
    def evaluate(self,C):
        t=wall()
        h,m=self.h,self.workers
        N,K,n=len(h),len(self.omega),len(self.table)
        require(type(C) is np.ndarray and C.dtype==np.float64,'real request')
        c,scale=map_history(self.chart,C,N)
        a=wall()
        # Each worker computes a disjoint range of scalar spatial sites,
        # all belonging to the same physical input and the same time grid.
        def modal(j):
            l=j*K//m;r=(j+1)*K//m
            z=var87.solve(h,self.omega[l:r],c)
            return (self.code.encode(z.u,z.v),) if self.code else (z.u,z.v)
        chunks=tile(self.pool,m,modal)
        b=wall()
        R=[x.reshape(2*K,N) for x in chunks[0]] if m==1 else [
           np.concatenate(parts,axis=1).reshape(2*K,N) for parts in zip(*chunks)]
        del chunks
        f=wall()
        # Output blocks span disjoint time intervals.
        Y=[np.empty((n,N),dtype=np.float64) for x in R]
        def assemble(j):
            l=j*N//m;r=(j+1)*N//m
            for y,x in zip(Y,R):
                z=y[:,l:r]
                np.matmul(self.table,x[:,l:r],out=z)
                z*=scale
        tile(self.pool,m,assemble)
        g=wall()
        if self.method=='scan':
            z=scan89.decode(self.code,Y[0],self.pool,m)
            u,v=z.u,z.v
            check=z.stats
        elif self.method=='serial':
            z=self.code.decode(Y[0])
            u,v=z.u,z.v
            check={}
        else:
            u,v=Y
            check={}
        j=wall()
        require(np.isfinite(u).all() and np.isfinite(v).all(),'field')
        stats=dict(chart=a-t,modal_encode=b-a,pack=f-b,assembly=g-f,recovery=j-g,
                   check=wall()-j,scan=check,output_bytes=u.nbytes+v.nbytes)
        return NS(u=u,v=v,bound=self.bound,stats=stats)

def polynomial(A,B,h,alpha,method,pool,workers):
    t=wall()
    require(type(h) is np.ndarray and h.dtype==np.float64 and h.ndim==1 and
        1<=workers<=min(len(h),4) and 1<=len(h)<=256 and
        np.all((2.**-14<=h)&(h<=1/64)),'grid')
    require(method in ('two','serial','scan') and (method!='serial' or workers==1),'method')
    require((workers==1)==(pool is None),'executor')
    h=h.copy()
    A=w.march79._stiffness(A)
    d=abs(A)@np.ones(A.shape[0])
    require(np.max(d)<=2048 and np.min(2*A.diagonal()-d)>=512,'band')
    scaled=A*S
    src=w.lift(scaled,B)
    a=wall()
    p,menu=degree(h,alpha)
    K=len(p)+1
    require(workers<=K,'workers')
    b=wall()
    sites=w.real84.prepare_sites(p)
    with precision(192):nodes=tuple(x*S for x in sites.nodes)
    omega=frequencies(nodes,alpha)
    c=wall()
    orbit,meta=w.real84.pair(A,src[0],p)
    e=wall()
    fields=tile(pool,2,lambda l:w.make_table(orbit[l],sites))
    del orbit
    f=wall()
    E,F=old.budget(scaled,h,src,nodes,fields,2048*S)
    code=None if method=='two' else codec87.fit(h,old.edge(S,alpha),np.zeros(len(h),bool))
    bound,stats=proof(h,K,E,F,alpha,code,method=='scan')
    g=wall()
    table=np.asfortranarray(np.column_stack([x.F for x in fields]))
    table.flags.writeable=omega.flags.writeable=h.flags.writeable=False
    data=dict(source=a-t,design=b-a,sites=c-b,orbit=e-c,maps=f-e,cert=g-f,store=wall()-g,
           menu=menu,proof=stats,orbit_meta=meta,retained_bytes=table.nbytes+h.nbytes+
           omega.nbytes+(code.stats['retained_bytes'] if code else 0))
    return BlockPlan(method,pool,workers,src[1],h,omega,table,code,bound,data)

def fit(A,B,h,alpha,method,pool,workers):
    alpha=order(alpha)
    if method=='c87':
        require(workers==1,'C87')
        p=old.fit(A,B,h,scale=S,mode='auto')
        q=p.at(alpha)
        return NS(evaluate=q.evaluate,stats=dict(base=p.stats,order=q.stats,
             retained_bytes=p.stats['retained_bytes']+q.stats['bytes']))
    if method=='pd':
        import control89
        require(alpha==1,'PD order')
        return control89.fit(A*S,B,h,pool,workers)
    if method=='march':
        require(workers==1 and alpha==1,'march')
        t=wall()
        H=w.march79._stiffness(A*S)
        src=w.lift(H,B)
        p=direct81.fit(H,src[0],h,S*512,S*2048,cache=True)
        def evaluate(C):
            c,scale=map_history(src[1],C,len(h))
            q=p.evaluate(c.T)
            require(q.stats['accepted'] and 0<=q.bound<=GOAL,'march refused')
            u,v=q.u,q.v
            u*=scale;v*=scale
            require(np.isfinite(u).all() and np.isfinite(v).all(),'field')
            return NS(u=u,v=v,bound=q.bound,stats=q.stats)
        return NS(evaluate=evaluate,close=p.close,stats=dict(direct=p.stats,total=wall()-t,
                      retained_bytes=p.stats['retained_bytes']))
    return polynomial(A,B,h,alpha,method,pool,workers)

