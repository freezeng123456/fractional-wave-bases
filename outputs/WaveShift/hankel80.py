"""Signed Fourier-tail certificate for a fixed inventory of real poles."""
from circle80 import *
import ctypes as ct
from functools import lru_cache
import tempfile,subprocess
from fractions import Fraction as F
from math import ceil


@lru_cache(None)
def prepare():
    with tempfile.TemporaryDirectory() as temp:
        name=temp+'/hankel.so'
        link='-dynamiclib' if sys.platform=='darwin' else '-shared'
        subprocess.run(['cc','-O3','-std=c11','-ffp-contract=off','-fno-fast-math','-fPIC',
                        link,str(ROOT/'hankel80.c'),'-lm','-o',name],check=True)
        f=ct.CDLL(name).certificate80
    f.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_double]+[ct.c_void_p]*3
    f.restype=ct.c_int
    return f


@lru_cache(maxsize=8)
def roots(L):
    require(type(L) is int and 4<=L<=65536 and not L&(L-1),'DFT length')
    t=np.zeros((L//2+1,2))
    t[0,0]=t[-1,1]=1.
    with precision(128):
        for j in range(1,L//4+1):
            s,c=(arb(j)/L).sin_cos_pi()
            a,b=float(c),float(s)
            require(abs(a-c)<=c*2.**-52 and abs(b-s)<=s*2.**-52,'root rounding')
            t[j]=a,b
            t[L//2-j]=b,a
    # exp(-2 pi i j/L), j=0,...,L/2-1.
    w=np.vstack([t[::2],t[-3:0:-2]*np.array([-1.,1.])])
    w[:,1]*=-1.
    require(w.shape==(L//2,2),'twiddles')
    t.flags.writeable=w.flags.writeable=False
    return t,w


def layout(n,m,eta):
    # Every single allpass factor is at most 3 in modulus on this outer circle.
    r=1.+2./(2.*eta-1.)
    K=int(ceil((n*log(3.)+92*log(2.))/log(r)))
    K2=int(ceil((m*log(3.)+92*log(2.))/log(r)))
    L=1<<(K+K2-1).bit_length()
    require(L<=65536,'sample cap')
    with precision(128):
        a=arb(2*eta+1)/(2*eta-1)
        require(a**K>arb(3)**n*2**90 and a**(L-K)>arb(3)**m*2**90,'tail')
    return int(K),int(L)


def certify(x,p,h=None):
    start=tic()
    validate(x)
    validate(p)
    if h is None:h=base(x)
    require(type(h) is float and min(x)<=h<=max(x),'reference')
    a,b=map(float,(min(x),max(x)))
    mu=max(F(h)/F(a),F(b)/F(h))
    eta=ceil(max(mu,F(h)/F(float(min(p))),F(float(max(p)))/F(h)))
    require(1<=eta<=128,'scale')
    n,m=len(x),len(p)
    if not Counter(x.tolist())-Counter(p.tolist()):
        return NS(upper=0.,lower=0.,forced=0.,samples=0,K=0,hs=0.,rounding=0.,total_ns=tic()-start)
    K,L=layout(n,m,eta)
    t=tic()
    tab,tw=roots(L)
    root_ns=tic()-t
    v=np.concatenate((x,-p))
    f=np.empty((L,2))
    t=tic()
    status=prepare()(L,n+m,v.ctypes.data,h,tab.ctypes.data,tw.ctypes.data,f.ctypes.data)
    kernel_ns=tic()-t
    require(status==0 and np.isfinite(f).all(),'FFT kernel')
    pad=1.0000001
    u=2.**-53
    err=(36.*(n+m)+16.*(L.bit_length()-1))*u*pad+2.**-65
    A=f[1:K+1,0]**2+f[1:K+1,1]**2
    hs=sqrt(float(np.arange(1.,K+1)@A))
    col=sqrt(float(A.sum()))
    cond=float(mu*mu)*pad
    ub=cond*((hs+2.**-100)*pad+sqrt(K)*err+2.**-60)*pad
    lb=max(0.,(col/pad-err-2.**-100)/cond/pad)
    forced=max(0.,(col/pad-err-2.**-100)*sqrt(x[-1]/x.sum())/pad)
    return NS(upper=ub,lower=lb,forced=forced,hs=hs,K=K,samples=L,rounding=cond*sqrt(K)*err,
              root_ns=root_ns,kernel_ns=kernel_ns,total_ns=tic()-start)

