"""Independent interval LDL tests and separate direct SVD for the tridiagonal gain."""
from check import np,w,arb,ctx,math,json,hashlib,src,eigvalsh_tridiagonal
import itertools
from scipy.linalg import svdvals

def check_psd(s,h,b):
    g=w.gains(s,h,b)
    v=list(map(arb,s.tolist()))
    H=arb(float(h))
    rhs=(arb(g.inp)**2,(arb(g.coef)/(1+arb(float(b))))**2)
    # Backward Schur complement for diag(h_j) * gain^2 - D^* diag(w_j) D.
    # D has diagonal 1 and subdiagonal 1. All pivots must be positive.
    t=arb(0)
    cross=[arb(0)]*4
    lower=[arb(0)]*4
    for a in reversed(v):
        t+=a
        r=a/H
        for k,omega in enumerate([a,a*r*r,t/r,t*r]):
            d=rhs[k//2]*a-omega-cross[k]-lower[k]
            assert d>0,(len(s),h,b,k,d)
            cross[k]=omega
            lower[k]=omega**2/d
    # Compare tightness by floating-point eigenvalues only.
    T=np.cumsum(s[::-1])[::-1]
    r=s/h
    vals=[]
    for row in [s,s*r**2,T/r,T*r]:
        diag=(row+np.r_[row[1:],0.])/s
        off=row[1:]/np.sqrt(s[1:]*s[:-1])
        vals.append(math.sqrt(eigvalsh_tridiagonal(diag,off,select='i',select_range=(len(s)-1,len(s)-1))[0]))
    if len(s)<=8:
        # Independent direct scalar map x(lambda) -> y, including interior phases.
        left=np.eye(len(s),k=-1)
        q=(s-h)/(s+h)
        for theta in np.linspace(0.,np.pi,9):
            lam=np.exp(1j*theta)
            J=(np.eye(len(s))+q[:,None]*left-lam*(np.diag(q)+left))/(1-q)[:,None]
            J=J/np.sqrt(s)[None,:]
            assert svdvals(np.sqrt(s)[:,None]*J)[0] <= g.inp
            assert svdvals(np.sqrt(T/r)[:,None]*J)[0]*(1+b) <= g.coef
    return [g.inp/max(vals[:2]),g.coef/(1+b)/max(vals[2:])]

def grids():
    for k in range(1,8):
        for v in itertools.product([1.,4.],repeat=k):
            yield np.array(v)*2.**-12
    rng=np.random.default_rng(13797)
    for n in [8,11,15,16,63,129,255,256]:
        for a in [2.**-12,2.**-7]:
            yield np.full(n,a)
            yield np.r_[a*4,np.full(n-1,a)]
            yield np.r_[a,np.full(n-1,a*4)]
            yield np.resize([1.,4.,1.,1.],n)*a
            yield np.resize([1.,np.nextafter(1.,2.)],n)*a
            for _ in range(3):
                yield (1+3*rng.random(n))*a
                yield rng.choice([1.,4.],n)*a

if __name__=='__main__':
    ctx.prec=256
    print(json.dumps({'wave79':hashlib.sha256((src/'wave79.py').read_bytes()).hexdigest()}))
    count=pivots=phases=0
    ratios=[]
    for s in grids():
        refs=set([float(s.min()),float(s.max()),math.sqrt(float(np.sum(s)/np.sum(1/s)))])
        for H in sorted(refs):
            h=min(float(s.max()),max(float(s.min()),H))
            b=0. if s.min()==s.max() else 1.25e-7
            ratios.append(check_psd(s,h,b))
            count+=1
            pivots+=len(s)*4
            if len(s)<=8:phases+=9
    print(json.dumps(dict(cases=count,psd_pivots=pivots,svd_phases=phases,
          ratio_min=np.min(ratios,axis=0).tolist(),ratio_median=np.median(ratios,axis=0).tolist(),
          ratio_max=np.max(ratios,axis=0).tolist())))
