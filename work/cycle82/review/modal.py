"""Arb verification at selected development modes, with exact cardinal interpolation.
No coefficient, spatial basis, or output rounding is charged by this test.
"""
from arb_grid import arb,ctx,impl,np,compressed
from flint import arb_mat
import scipy.linalg
ctx.prec=256
def sites(p,a,b):
    ps=np.r_[1.,p]
    poles=compressed(ps)
    def phase(t):
        return sum(2*m*(x*t).atan() for x,m in poles)
    def dphase(t):
        return sum(2*m*x/(1+(x*t)**2) for x,m in poles)
    j=np.arange(ps.size)
    lo=np.full(ps.size,-40.)
    hi=np.full(ps.size,40.)
    for _ in range(56):
        m=.5*(lo+hi)
        left=2*np.arctan(ps[:,None]*np.exp(m)).sum(0)<np.pi*(j+.5)
        lo=np.where(left,m,lo); hi=np.where(left,hi,m)
    xs=[]; slopes=[]
    for k,est in enumerate(np.exp(lo)):
        target=arb.pi()*(2*k+1)/2
        t=arb(float(est))
        for it in range(4):
            t=(t-(phase(t)-target)/dphase(t)).mid()
        r=t*arb(2)**-204
        assert phase(t-r)<target<phase(t+r)
        t=arb(t,r)
        dx=2*(b-a)*t/(1+t*t)**2
        x=a+(b-a)*t*t/(1+t*t)
        xs.append(x)
        slopes.append((-1)**(k+1)*dx/dphase(t))
    def coeff(z):
        value=phase(((arb(z)-a)/(b-z)).sqrt()).cos()
        c=[value*w/(z-x) for x,w in zip(xs,slopes)]
        assert sum(c).contains(1)
        return c
    return xs,coeff

def response(h,nu):
    """Impulse responses with 2c=(I+S)e_l, stepped in (u,v) coordinates."""
    n=len(h)
    A=[1/(1+q*q*nu) for q in h]
    C=[2*g-1 for g in A]
    R=[2*g*q for g,q in zip(A,h)]
    T=[-nu*r for r in R]
    out=[None]*(n*(n+1)//2)
    for l in range(n):
        v=R[l]/2
        u=h[l]*v
        out[l*(l+1)//2+l]=u
        for j in range(l+1,n):
            u,v=C[j]*u+R[j]*v,T[j]*u+C[j]*v
            if j==l+1:
                u+=h[j]*R[j]/2
                v+=R[j]/2
            out[j*(j+1)//2+l]=u
    return out

def diff(h):
    n=len(h)
    D=arb_mat(n,n)
    for j in range(n):
        D[j,j]=1/h[j]
        if j:
            D[j,j-1]=-D[j-1,j-1]-1/h[j]
            for l in range(j-1): D[j,l]=-D[j-1,l]
    return D
def f64(A):
    return np.asarray([[float(x) for x in row] for row in A.tolist()])
def energy(y,h,D,nu):
    v=D*y
    return sum(h[j]*(nu*y[j,0]**2+v[j,0]**2) for j in range(len(h)))
def check(h,z,nu,P,D,H):
    n=len(h)
    M=arb_mat(n,n)
    I=arb_mat(n,n)
    for j in range(n):
        I[j,j]=1
        for k in range(j+1): M[j,k]=P[j*(j+1)//2+k]
    E=I-M*(H+nu*I)
    fro=sum(h[j]/h[k]*E[j,k]**2 for j in range(n) for k in range(j+1)).sqrt()
    # Candidate worst displacement in the weighted full energy, then verify in Arb.
    Dh=f64(D)
    sq=np.sqrt(np.asarray(list(map(float,h))))
    R=np.vstack((np.sqrt(float(nu))*np.diag(sq),sq[:,None]*Dh))
    Q,U=scipy.linalg.qr(R,mode='economic')
    E0=f64(E)
    S=scipy.linalg.solve_triangular(U.T,(U@E0).T,lower=True).T
    _,_,Vh=scipy.linalg.svd(S)
    y=arb_mat([[float(q)] for q in scipy.linalg.solve_triangular(U,Vh[0])])
    ratio=(energy(E*y,h,D,nu)/energy(y,h,D,nu)).sqrt()
    assert ratio<fro<arb('7.34e-8'), (ratio,fro)
    print('lambda',z,'actual witness',ratio.str(9),'all-prefix upper',fro.str(9),flush=True)

if __name__=='__main__':
    h,p=impl.demo()
    xs,card=sites(p,17,2**29)
    h=[arb(float(x)) for x in h]
    D=diff(h)
    H=D*D
    modes=[17,2**16,2**24,2**28]
    coeff=arb_mat([card(z) for z in modes])
    for alpha in [arb(175)/256,arb(1),arb(2)**-32]:
        print('order',alpha,flush=True)
        A=arb_mat([response(h,x**alpha) for x in xs])
        C=(coeff*A).tolist()
        del A
        for z,P in zip(modes,C):
            check(h,z,arb(z)**alpha,P,D,H)
