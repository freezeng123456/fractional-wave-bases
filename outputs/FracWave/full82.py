"""General dense spectral control. Every eigensystem is checked independently."""
from spectral82 import *
from scipy.linalg import eigh


def residual(A,Q,L):
    # Sparse times a 22-bit dyadic, minus its product with an integer diagonal.
    require(np.max(abs(Q))<=2. and np.all((L>=17.)&(L<=2**28)),'eigenpair range')
    X=np.rint(Q*2.**22)*2.**-22
    D=np.rint(L)
    R=Q-X
    head=(A@X)-X*D
    tail=(A@R-R*L)-X*(L-D)
    F=head+tail
    r=(float(np.linalg.norm(F))+len(Q)*2.**-41)*PAD
    return F,r


def verified_product(Q,B,gram=False):
    # For n<=2048 the shared leading sum is an exact integer scaled by 2^-40.
    n,k=B.shape
    require(n<=2048 and max(np.max(abs(Q)),np.max(abs(B)))<=1.25,'dot range')
    X=np.rint(Q*2.**20)*2.**-20
    Y=X if gram else np.rint(B*2.**20)*2.**-20
    R=Q-X
    S=R if gram else B-Y
    G=X.T@Y
    if gram:G.flat[::n+1]-=1.
    G+=(R.T@Y)+(Q.T@S)
    # Column charge via Frobenius bounds on the two small products.
    rn=np.linalg.norm(R)
    qn=np.linalg.norm(Q)
    radius=((n+6)*U*(rn*norms(Y)+qn*norms(S))+U*norms(G)+2.**-280)*PAD
    return G,radius


def check(A,Q,L):
    F,r=residual(A,Q,L)
    D,e=verified_product(Q,Q,True)
    delta=(np.linalg.norm(D)+np.linalg.norm(e))*PAD
    return F,D,r,delta


def estimate_full(A,h,source,r,delta,projection,upper):
    require(delta<1.e-4 and r<1.e-2,'bad spectral proposal')
    V,_,W,exps=source
    q=math.sqrt(1.+delta)*PAD
    m=math.sqrt(1.+delta+q*r/17.)*PAD
    G=columns(A,W,exps,V)
    require(G is not None and np.all((G>=2.**-16)&(G<=2.**80)),'dual')
    rho=np.sqrt(G[:,0,None]+h**2*G[:,1,None])
    theta=(projection*PAD+6.*U*q*norms(V))@rho
    transfer=float(gain(h,(r*h/math.sqrt(17.)+theta)[None,:])[0])*PAD
    beta=specmode.bound(h)
    base=m+transfer
    kappa=math.sqrt(upper/17.)
    final=PAD*(len(V)+3)*U*kappa*math.sqrt(len(V))*q*(1.+beta)*base
    bound=(kappa*delta+m*(transfer+beta*base)+final+2.**-300)*PAD
    return dict(bound=float(bound),transfer=transfer,roundoff=beta*base,assemble=final,err=r,delta=delta)


class Full:
    def __init__(self,A,B,h,upper,inspect=False):
        t=clock()
        require(type(h) is np.ndarray and h.ndim==1 and h.dtype==np.float64 and
                1<=len(h)<=128 and np.all((h>=2.**-14)&(h<=2.**-3)),'steps')
        self.h=h.copy()
        A=march79._stiffness(A)
        n=A.shape[0]
        require(n<=2048 and type(upper) is int and 17<=upper<=2**28 and
                max(abs(A)@np.ones(n))<=upper,'matrix')
        source=lift(A,B)
        self.chart=source[1]
        k=clock()
        L,Q=eigh(A.toarray(order='F'),driver='evd',overwrite_a=True)
        L=np.clip(L,17.,float(upper))
        td=clock()
        trials=[]
        for it in range(2):
            F,D,r,delta=check(A,Q,L)
            V,rad=verified_product(Q,source[0])
            info=estimate_full(A,h,source,r,delta,rad,upper)
            trials.append(info)
            if info['bound']<=1.e-6 or it==1:break
            R=Q.T@F
            sep=L[None,:]-L[:,None]
            T=np.divide(R,sep,out=-.5*D,where=abs(sep)>1.e-8)
            if np.max(abs(T))>1.e-4:break
            Q=Q+Q@T
            L=np.clip(L+np.diag(R),17.,float(upper))
        self.bound=info['bound']
        if not inspect:require(self.bound<=1.e-6,('dense certificate',info))
        self.Q,self.V,self.lam=Q,V,L
        arrays=(Q,V,L,self.h)
        for a in arrays:a.flags.writeable=False
        self.stats=dict(total_ns=clock()-t,source_ns=k-t,eigen_ns=td-k,check_ns=clock()-td,
                trials=trials,retained_bytes=sum(a.nbytes for a in arrays))

    def evaluate(self,alpha,C):
        require(self.bound<=1.e-6,'dense certificate')
        t=clock()
        c,scale=map_history(self.chart,C,len(self.h))
        b=clock()
        values=lamvals(self.lam,alpha)
        d=clock()
        modal=0
        fields=[]
        for pair in np.split(c,len(c)//2):
            k=clock()
            u,v=specmode.solve(self.V@pair,self.h,values)
            modal+=clock()-k
            fields.append((self.Q@u,self.Q@v))
        u,v=(combine(col,scale) for col in zip(*fields))
        require(np.isfinite(u).all() and np.isfinite(v).all(),'field range')
        return NS(u=u,v=v,bound=self.bound,stats=dict(total_ns=clock()-t,chart_ns=b-t,
                   frequency_ns=d-b,temporal_ns=modal,assembly_ns=clock()-d-modal,
                   output_bytes=u.nbytes+v.nbytes))

