"""Strong tensor-product comparator for separable integer stiffnesses only."""
from sites82 import *
from transfer82 import gain
from block81 import lift,combine,map_history,march79
from dual81 import columns
from flint import arb_mat
from scipy.linalg import eigh_tridiagonal
from scipy.sparse import diags,kron,eye
sys.path.insert(0,str(LAB/'specmode'))
import specmode


def assemble(w0,w1):
    def lap(w):
        require(type(w) is np.ndarray and w.dtype==np.int64 and w.ndim==1 and
                1<=len(w)<128 and np.all((w>=1)&(w<2**28)),'path weights')
        return diags([-w,np.r_[w,0]+np.r_[0,w],-w],[-1,0,1],format='csr')
    X,Y=lap(w0),lap(w1)
    n=X.shape[0]*Y.shape[0]
    return march79._stiffness((17*eye(n)+kron(X,eye(Y.shape[0]))+kron(eye(X.shape[0]),Y)).tocsr())


def frob(X):
    return (float(sum(x*x for r in X.tolist() for x in r).sqrt().upper())+2.**-200)*PAD


def path(w,correct=False):
    d=np.r_[w,0]+np.r_[0,w]
    n=len(d)
    x,Ux=eigh_tridiagonal(d.astype(float),-w.astype(float),lapack_driver='stev')
    I=arb_mat(np.eye(n).tolist())
    L=arb_mat((np.diag(d)-np.diag(w,1)-np.diag(w,-1)).tolist())
    x=np.maximum(x,0.)
    def residual():
        Q=arb_mat(Ux.tolist())
        return Q,L*Q-Q*arb_mat(np.diag(x).tolist())
    Q,R=residual()
    if correct:
        # A first-order eigenpair repair. The final residual check is independent of it.
        D=np.array((Q.transpose()*R).tolist(),float)
        Z=np.array((Q.transpose()*Q-I).tolist(),float)
        sep=x[None,:]-x[:,None]
        T=np.divide(D,sep,out=-.5*Z,where=abs(sep)>1.e-9)
        if np.max(abs(T))<1.e-4:
            Ux=Ux+Ux@T
            x=np.maximum(0.,x+np.diag(D))
        Q,R=residual()
    err=frob(R)
    delta=frob(Q.transpose()*Q-I)
    require(delta<1.e-5 and err<1.e-2 and max(x)<2.**28,'residual')
    Ux.flags.writeable=False
    return NS(Q=Q,U=Ux,err=err,delta=delta,x=x)


def project(x,y,B):
    m,n=len(x.x),len(y.x)
    Y=np.empty_like(B)
    for k in (0,1):
        F=arb_mat(B[:,k].reshape(m,n).tolist())
        Z=x.Q.transpose()*F*y.Q
        Y[:,k]=np.array(Z.tolist(),float).ravel()
        rem=frob(Z-arb_mat(Y[:,k].reshape(m,n).tolist()))
        require(rem<=2.*U*np.linalg.norm(B[:,k]),'projection rounding')
    return Y


def synthesis(x,y,B):
    m,n=len(x),len(y)
    T=B.shape[1]
    X=B.T.reshape((T,m,n))
    return ((x@X)@y.T).reshape(T,m*n).T


def lamvals(lam,alpha):
    require(type(alpha) in (int,Fraction) and 0<=alpha<=1,'order')
    if alpha==0:return np.ones_like(lam)
    if alpha==1:return lam
    if alpha==Fraction(1,2):return np.sqrt(lam)
    alpha=Fraction(int(alpha.numerator),int(alpha.denominator))
    with precision(128):
        a=arb(alpha.numerator)/alpha.denominator
        L=[]
        for t in lam.tolist():
            v=arb(t)**a
            r=max(1.,float(v))
            require(abs(v-r)<=v*2.**-52,'power')
            L.append(r)
    return np.array(L)


def estimate(A,h,source,x,y,upper):
    D=(x.delta+y.delta+x.delta*y.delta)*PAD
    q=math.sqrt(1.+D)*PAD
    r=(x.err*math.sqrt(1.+y.delta)+y.err*math.sqrt(1.+x.delta))*PAD
    m=math.sqrt(1.+D+q*r/17.)*PAD
    V,_,W,exps=source
    G=columns(A,W,exps,V)
    require(G is not None and np.all((G>=2.**-16)&(G<=2.**80)),'dual')
    rho=np.sqrt(G[:,0,None]+h**2*G[:,1,None])
    theta=np.linalg.norm(V,axis=0)@rho
    transfer=float(gain(h,(r*(h/math.sqrt(17.))+8.*U*q*theta)[None,:])[0])*PAD
    beta=specmode.bound(h)
    base=m+transfer
    kappa=math.sqrt(upper/17.)
    final=PAD*(len(x.x)+len(y.x)+5)*U*kappa*math.sqrt(len(V))*q*(1.+beta)*base
    bound=(kappa*D+m*(transfer+beta*base)+final+2.**-300)*PAD
    return dict(bound=bound,transfer=transfer,roundoff=beta*base,assemble=final,err=r,delta=D)


class Tensor:
    def __init__(self,w0,w1,A,B,h,upper,inspect=False):
        t=clock()
        require(type(h) is np.ndarray and h.ndim==1 and h.dtype==np.float64 and
                1<=len(h)<=128 and np.all((h>=2.**-14)&(h<=2.**-3)),'steps')
        require(type(upper) is int and 17<=upper<=2**28,'upper')
        W=assemble(w0,w1)
        require((march79._stiffness(A)!=W).nnz==0 and max(abs(W)@np.ones(W.shape[0]))<=upper,'matrix')
        self.h=h.copy()
        source=lift(W,B)
        self.chart=source[1]
        k=clock()
        trials=[]
        with precision(150):
            for correct in (False,True):
                x,y=path(w0,correct),path(w1,correct)
                info=estimate(W,h,source,x,y,upper)
                trials.append(info)
                if info['bound']<=1.e-6:break
            self.bound=info['bound']
            if not inspect:require(self.bound<=1.e-6,('tensor certificate',info))
            self.V=project(x,y,source[0])
        self.lam=(17.+x.x[:,None]+y.x[None,:]).ravel()
        self.x=x.U
        self.y=y.U
        arrays=(self.h,self.lam,self.V,self.x,self.y)
        for a in arrays:a.flags.writeable=False
        self.stats=dict(total_ns=clock()-t,source_ns=k-t,trials=trials,
                        retained_bytes=sum(a.nbytes for a in arrays))

    def evaluate(self,alpha,C):
        require(self.bound<=1.e-6,'tensor certificate')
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
            fields.append((synthesis(self.x,self.y,u),synthesis(self.x,self.y,v)))
        u,v=(combine(col,scale) for col in zip(*fields))
        require(np.isfinite(u).all() and np.isfinite(v).all(),'field range')
        return NS(u=u,v=v,bound=self.bound,stats=dict(total_ns=clock()-t,chart_ns=b-t,
                  frequency_ns=d-b,temporal_ns=modal,assembly_ns=clock()-d-modal,
                  output_bytes=u.nbytes+v.nbytes))

