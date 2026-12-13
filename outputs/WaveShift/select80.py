"""Choose distinct shifts by positive quadrature, then integer counts by a finite-radius test."""
from circle80 import *


def gauss(x,d):
    # x is normalized by a geometric half-range reference. Proposals only.
    nodes,counts=np.unique(x,return_counts=True)
    if len(nodes)<=d:return nodes,counts.astype(float)
    if d==1:
        return np.array([sqrt(sum(x)/sum(1/x))]),np.array([sqrt(sum(x)*sum(1/x))])
    t=x*x
    lo,hi=t.min(),t.max()
    if d==2:
        for _ in range(40):
            c=sqrt(lo*hi)
            w=1./(x*(t+c)**2)
            m=(t@w)/w.sum()
            b=((t*t)@w)/(t@w)
            P=m*(t*w@((t-b)**2))/(w@((t-m)**2))
            if P>c*c:lo=c
            else:hi=c
        contacts=np.array([sqrt(lo*hi)])
    else:
        contacts=np.geomspace(lo,hi,d+1)[1:-1]
    wt=t*np.prod((t[:,None]+contacts)**2,axis=1)
    mu=x/wt
    # Reorthogonalized Lanczos on the positive discrete measure.
    V=np.zeros((d,len(t)))
    V[0]=np.sqrt(mu/mu.sum())
    for i in range(1,d):
        q=t*V[i-1]
        for _ in range(2):q-=V[:i].T@(V[:i]@q)
        require(np.linalg.norm(q)>1.e-11,'coalesced rule')
        V[i]=q/np.linalg.norm(q)
    J=(V*t)@V.T
    lam,z=np.linalg.eigh((J+J.T)*.5)
    u=np.sqrt(lam)
    mult=mu.sum()*z[0]**2*u*np.prod((lam[:,None]+contacts)**2,axis=1)
    require(np.min(mult)>0. and np.isfinite(mult).all(),'proposal')
    return u,mult


def allocate(Y,G,W):
    # Y shape (r,c). G shape (r,c,d). W size d. One scaled incumbent per radius.
    D=G.shape[2]
    scale=np.maximum(1.,np.max(Y/(G@W),axis=1))
    counts=np.ceil(scale[:,None]*W).astype(np.int64)
    if D!=2:return counts
    # Exact integer feasibility for the sampled LP with two distinct factors.
    lower=np.zeros(len(Y),dtype=int)
    upper=counts.sum(axis=1)
    diff=G[:,:,0]-G[:,:,1]
    plus=diff>0.
    minus=diff<0.
    def limits(m):
        h=Y-G[:,:,1]*m[:,None]
        q=h/np.where(diff==0.,1.,diff)
        left=np.maximum(1.,np.ceil(np.max(np.where(plus,q,-np.inf),axis=1)))
        right=np.minimum(m-1.,np.floor(np.min(np.where(minus,q,np.inf),axis=1)))
        ok=(left<=right)&np.all((diff!=0.)|(h<=0),axis=1)
        return left,right,ok
    while np.any(lower+1<upper):
        mid=(lower+upper)//2
        _,_,ok=limits(mid)
        lower,upper=np.where(ok,lower,mid),np.where(ok,mid,upper)
    a,b,ok=limits(upper)
    u=np.floor((a+b)*.5).astype(np.int64)
    return np.where(ok[:,None],np.column_stack([u,upper-u]),counts)


def select(x,d,goal=2.5e-7):
    start=tic()
    validate(x)
    require(type(d) is int and 1<=d<=8 and 1.e-14<=goal<=.5,'configuration')
    h=base(x)
    a,w=gauss(x/h,d)
    p=a*h
    n=len(x)
    if len(set(x))<=d:
        p,mult=np.unique(x,return_counts=True)
        return NS(h=h,poles=np.repeat(p,mult),shifts=p,counts=mult,rho=None,bound=0.,
                  calls=0,cert_ns=0,trials=1,total_ns=tic()-start,leading=float(n))
    b=factors(x,h)
    s=factors(p,h)
    q=max(max(abs(b)),max(abs(s)))
    require(0.<q<1.,'max radius')
    r=np.exp(np.linspace(.07,.965,32)*log(min(1./q,2.**30)))
    c=np.cos(np.linspace(0,np.pi,65))
    f=union_profiles(b,r,c)
    G=ratio_profile(s[None,None,:],r[:,None,None],c[None,:,None])
    y=f+np.log(1.08*condition(x,h)/(r*goal))[:,None]
    counts=allocate(y,G,w)
    values=counts.sum(axis=1)
    slack=np.min(np.einsum('lcd,ld->lc',G,counts)-y,axis=1)
    ids=np.lexsort((-slack,values))
    trials=cost=0
    for j in ids:
        if values[j]<n or values[j]>65536:continue
        pol=np.repeat(p,counts[j])
        z=enclose(x,pol,h,float(r[j]),goal)
        trials+=1
        cost+=z.cert_ns
        if 0.<z.bound<=goal:
            return NS(h=h,poles=pol,shifts=p,counts=counts[j],rho=float(r[j]),bound=z.bound,
                      calls=z.calls,cert_ns=cost,trials=trials,total_ns=tic()-start,leading=float(w.sum()))
    raise ArithmeticError('no supported finite inventory')


if __name__=='__main__':
    import json
    for name,x in [('triple',np.tile([.5,1.,2.],32)),('mild',np.linspace(1.,2.,96)),
                  ('wide',np.geomspace(1.,32.,96)),('ramp',np.geomspace(1.,64.,192))]:
        for d in range(1,5):
            a=select(x,d)
            z=dense(x,a.poles,a.h)
            row=dict(name=name,d=d,n=len(x),m=len(a.poles),counts=a.counts.tolist(),
                     shifts=a.shifts.tolist(),bound=a.bound,leading=a.leading,rho=a.rho,
                     ns=a.total_ns,cert=a.cert_ns,calls=a.calls,trials=a.trials,**vars(z))
            print(json.dumps(row),flush=True)
            require(z.physical<=a.bound+1.e-11,'observed gain above upper')

