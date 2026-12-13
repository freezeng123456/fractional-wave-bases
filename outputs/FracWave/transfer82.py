"""Uniform all-order, all-prefix transfer of actual cardinal-column enclosures."""
from sites82 import *
from dual81 import columns
from block81 import depth

def powers(x,bits=4):
    # Rows at alpha=0,...,1, denominator 2^bits. Positive quantities only.
    x=np.asarray(x)
    for k in range(bits):x=np.sqrt(x)
    A=np.empty((1+(1<<bits),)+x.shape)
    A[0]=1.
    for j in range(1,len(A)):
        A[j]=x*A[j-1]
    return A


def gain(h,theta):
    # Weighted norm of cum * diag(theta) * adjacent sums.
    z=np.ones_like(theta)
    for j in range(6):
        w=z.copy()
        w[:,1:]+=z[:,:-1]
        f=h*np.cumsum(theta*w,axis=1)
        r=np.cumsum(f[:,::-1],axis=1)[:,::-1]*theta
        r[:,:-1]+=r[:,1:].copy()
        r/=h
        if j<5:z=r/r.max(axis=1,keepdims=True)
    require(np.all((z>=2.**-250)&(z<=2.**100)&(r>2.**-400)&(r<=2.**200)),'transfer scale')
    return np.sqrt((r/z).max(axis=1))*PAD


def moments(A,h,source,nodes,plans,extra):
    V,_,W,exps=source
    raw=columns(A,W,exps,V)
    require(raw is not None,'raw dual')
    proposals=[raw]
    if extra:
        x=np.array([float(v) for v in nodes])
        for t in [max(h),math.sqrt(max(h)*min(h))]:
            c=1./(1.+x*t*t)
            trial=np.column_stack([z.F@c for z in plans])
            Q=columns(A,W,exps,trial)
            if Q is not None and np.all((Q>=2.**-16)&(Q<=2.**80)):
                proposals.append(Q)
    return np.array(proposals)


def envelope(h,nodes,ab,upper,bits=4):
    require(np.all((ab>=2.**-16)&(ab<=2.**80)) and 1<=bits<=6,'dual scale')
    X=np.array([float(x) for x in nodes])*(1.-1.e-10)
    require(np.all((X>=1.)&(X<=B0)) and all(arb(float(y))<=x for y,x in zip(X,nodes)),'sites')
    tau2=h*h
    mass=ab[:,:,0]
    mu=np.maximum(1.,ab[:,:,1]/mass)
    rho2=mass[None,:,:,None]*(1.+tau2*powers(mu,bits)[1:,:,:,None])
    # dimensions split intervals × channels × steps
    rho=np.sqrt(rho2.min(axis=1))*PAD
    val=powers(X,bits)[:-1]
    mult=powers(np.maximum(1.,upper/X),bits)[1:]
    # interval × step × node
    waves=np.sqrt(mult[:,None,:]/(1.+tau2[:,None]*val[:,None,:]))*PAD
    return rho,waves


def certify(A,h,source,nodes,plans,upper,analytic,*,extra=True,bits=4):
    begin=clock()
    ab=moments(A,h,source,nodes,plans,extra)
    t0=clock()
    rho,waves=envelope(h,nodes,ab,upper,bits)
    def influence(vectors):
        require(np.all((vectors>=0)&(vectors<=2.**50)),'radii')
        return (rho*(waves@vectors.T).transpose(0,2,1)).sum(axis=1)
    E=influence(np.array([z.err for z in plans]))
    F=influence(np.array([z.norm for z in plans]))
    require(np.max(F)>0.,'missing output')
    total=2*len(nodes)
    trials=[]
    for w in dict.fromkeys([total,min(128,total),min(64,total),
                             int(math.ceil(math.sqrt(total))),min(total,8)]):
        path=w+depth(total,w)+2
        coeff=(5.1+path)*U*PAD
        g=gain(h,E+coeff*F)
        bound=(analytic+float(max(g))+2.**-310)*PAD
        trials.append(dict(bound=bound,width=w,path=path,arg=int(np.argmax(g)),
                           numeric=float(max(g)),analytic=analytic))
        if 0.<bound<=1.e-6:break
    rho0,_=envelope(h,nodes,ab[:1],upper,bits)
    raw=(rho0*(waves@np.array([z.err+coeff*z.norm for z in plans]).T).transpose(0,2,1)).sum(axis=1)
    return NS(width=w,bound=bound,stats=dict(moments=ab.tolist(),trials=trials,
            spatial=float(max(gain(h,E))),assembly=float(max(gain(h,coeff*F))),
            raw=float(analytic+max(gain(h,raw))),dual_ns=t0-begin,total_ns=clock()-begin))

