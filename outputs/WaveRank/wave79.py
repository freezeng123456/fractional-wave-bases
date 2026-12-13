"""One real factor, repeatedly shifted wave states and a real coefficient transform."""
from rank79 import *
import orbit79,filter79,taylor79
from dataclasses import dataclass

U=2.**-53
PAD=1.0000001
TOL=1.e-6


def prepare():
    orbit79.prepare()
    filter79.prepare()
    taylor79.prepare()


def norm2(a):
    y=a.ravel(order='K')
    return float(y@y)


def synthesis(a,b,width):
    if width>=b.shape[0]:return a@b
    value=a[:,:width]@b[:width]
    for j in range(width,b.shape[0],width):value+=a[:,j:j+width]@b[j:j+width]
    return value


@dataclass(frozen=True)
class Wave:
    u:np.ndarray
    v:np.ndarray
    filters:object
    serial:bool
    width:int
    bound:float
    stats:dict

    def evaluate(self,c):
        t=tic()
        require(type(c) is np.ndarray and c.dtype==np.float64 and c.ndim==1,'forcing')
        y=self.filters.evaluate(c,serial=self.serial)
        start=tic()
        u=synthesis(self.u,y.coef,self.width)
        v=synthesis(self.v,y.coef,self.width)
        end=tic()
        # Finite under the verified scaling assumptions, including the filter contract.
        require(np.isfinite(u).all() and np.isfinite(v).all(),'assembly')
        ans=NS(u=u,v=v,bound=self.bound,stats=dict(filters=y.stats,assembly_ns=end-start,
               output_bytes=u.nbytes+v.nbytes,work_bytes=max(y.stats['work_bytes'],
                 u.nbytes if self.width<self.u.shape[1] else 0)+y.coef.nbytes))
        ans.stats.update(total_ns=tic()-t)
        return ans


def gains(steps,h,b):
    """Common endpoint, positive tridiagonal checks in halfstep weights."""
    r=steps/h
    tail=np.cumsum(steps[::-1])[::-1]
    w=np.vstack([steps,steps*r**2,tail/r,tail*r])
    y=np.ones_like(w)
    for j in range(7):
        # Apply W^-1 times the Gramian of adjacent sums.
        z=w*y
        z[:,1:]+=w[:,1:]*y[:,:-1]
        z[:,:-1]+=z[:,1:].copy()
        z/=steps
        if j!=6:y=z
    require(np.all(y>0.) and np.isfinite(z).all(),'gain range')
    d=np.sqrt((z/y).max(axis=1))*PAD
    return NS(inp=float(max(d[:2])),coef=float(max(d[2:])*(1+b)*PAD))


def fit(A,B,steps,l,upper,*,serial=False,taylor=False,policy='auto',alias=1.25e-7):
    start=tic()
    require(type(steps) is np.ndarray and type(B) is np.ndarray and B.dtype==np.float64 and B.shape==(A.shape[0],)
            and .125<=norm2(B)<=4. and 1<=l<=upper<=2**28,'spatial scale')
    require(policy in ('auto','plain','correct'),'orbit policy')
    design=choose(steps,alias)
    h,M,b=design.h,design.M,design.bound
    if not taylor and design.rho is not None:
        # Modest increase to reduce the odd core of the discrete transform.
        for m in range(M,min(512,9*M//8)+1,2):
            if m//(m&-m)<=9:
                design.M=M=m
                break
    if taylor:
        # Cauchy coefficients give <= (1-rho^-M)/2 times the interpolation bound.
        ft=taylor79.Plan(steps,h,M)
        b*=.5
    else:
        ft=filter79.fit(steps,h,M)
    rat=gains(steps,h,b)
    fe=rat.inp*(ft.serial_bound if serial else ft.bound)*PAD
    gain=rat.coef
    budget={'auto':3.5e-7/gain,'plain':inf,'correct':0.}[policy]
    p=orbit79.fit(A,B,h,M,l,upper,budget=budget)
    t=tic()
    require(2.**-16<=p.low<=p.high<=4. and min(p.err)>=0. and
            np.max(p.err)<p.low and np.isfinite(p.err).all(),'orbit normalization')
    orb=(np.sqrt(norm2(p.err))+2.**-200)/p.low*PAD
    amp=(np.sqrt(float(upper)*norm2(p.u)+norm2(p.v))+2.**-200)/p.low*PAD
    floors=2.**-160
    for width in dict.fromkeys([M,min(64,M),min(16,M)]):
        # Worst path of a single absolute coefficient through the products.
        length=width+(M+width-1)//width+2
        assembly=length*U*PAD*amp
        total=(b+fe*np.sqrt(M)+(orb+assembly)*(gain+fe)+floors)*PAD
        if np.isfinite(total) and 0.<total<=TOL:break
    else:raise ArithmeticError(f'unsupported {total:g} alias={b:g} orbital={orb:g} filter={fe:g} assembly={assembly:g}')
    u,v=p.u,p.v
    u.flags.writeable=v.flags.writeable=False
    stats=dict(degree=vars(design),filter=ft.stats,orbit=p.stats,coef=gain,inp=rat.inp,
               width=width,low=p.low,high=p.high,bound=total,amp=amp,assembly=assembly*(gain+fe),
               filter_error=fe*np.sqrt(M),basis=orb*(gain+fe),retained_bytes=u.nbytes+v.nbytes+
               ft.stats['retained_bytes'],finish_ns=tic()-t,serial=serial,taylor=taylor,policy=policy,setup_ns=tic()-start)
    return Wave(u,v,ft,bool(serial),width,total,stats)

