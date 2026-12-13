"""Variable-step midpoint ParaDiag controls, real A,B,C. No accuracy inferred from roots."""
import numpy as np
from scipy import sparse
from scipy.linalg import eigvals
from scipy.sparse.linalg import splu


def spectrum(h, alpha):
    """Polished spectrum of (I-S)x = mu diag(h)(I+S)x. Use symmetry for real wraps."""
    h = np.asarray(h, dtype=float)
    n = h.size
    real = np.isreal(alpha)
    if h.ndim != 1 or not n or not np.all(h > 0) or not (0 < abs(alpha) < 1):
        raise ValueError("invalid halfsteps or wrap")
    ratio = (h.max()-h.min())/(h.max()+h.min())
    if real and abs(alpha) <= ratio**n:
        raise ArithmeticError("outside sufficient simple-pole region")
    I = np.eye(n,dtype=float if real else complex)
    S = np.roll(I, 1, axis=0)
    S[0, -1] = np.real(alpha) if real else alpha
    mu = eigvals(I-S, h[:, None]*(I+S))
    scale = np.ones(len(mu))
    if real:
        mu = mu[mu.imag >= 0]
        scale = (1.+(mu.imag > 0).astype(float))
    if scale.sum() != n:
        raise ArithmeticError("non-conjugate spectrum")
    for it in range(7):
        x = mu[:, None]*h
        q = np.prod((1+x)/(1-x), axis=1)
        d = np.sum(2*h/(1-x*x), axis=1)
        if it < 6:
            mu -= (1-1/(alpha*q))/d
    gap = abs(mu[:, None]-mu) + np.eye(mu.size)
    if (not np.all(mu.real > 0) or (real and not np.all(mu.imag >= 0))
            or not np.max(abs(1-alpha*q)) < 1.e-10 or not np.min(gap) > 0):
        raise ArithmeticError("poor roots")
    return mu, d, scale


def laurent(h, mu, d, k):
    """Coefficients of t**(-p), p=1,...,k in 1-(1-R(mu-t))**k."""
    if k not in (1, 2, 3):
        raise ValueError("order must be 1, 2 or 3")
    if k == 1:
        return np.array([1/d])
    x = mu[:, None]*h
    e = np.sum(4*h*h*x/(1-x*x)**2, axis=1)
    c = .5*(1+e/d**2)
    if k == 2:
        return np.array([2*(1-c)/d, -1/d**2])
    f = np.sum(4*h**3*(1+3*x*x)/(1-x*x)**3, axis=1)
    r1 = d/12+e**2/(4*d**3)-f/(6*d**2)
    return np.array([3*((1-c)**2/d+r1/d**2), 3*(c-1)/d**2, 1/d**3])


def _inputs(A,B,h):
    if np.iscomplexobj(A) or np.iscomplexobj(B) or np.iscomplexobj(h):
        raise ValueError("real inputs required")
    A = sparse.csc_matrix(A, dtype=float)
    B = np.asarray(B,dtype=float).reshape(A.shape[0],-1)
    return A,B,np.array(h,dtype=float)


def _forcing(c,n,b):
    if np.iscomplexobj(c):
        raise ValueError("real coefficients required")
    return np.asarray(c,dtype=float).reshape(n,b)


def _plan(A,mu):
    I = sparse.eye(A.shape[0],format='csc')
    for s in mu:
        yield splu(A+s*s*I)


def _shift(factor,s,u,v):
    x = factor.solve(v+s*u)
    return x, s*x-u


def _real_table(M):
    """Complex table as a stack of two real matrices for a single real GEMM."""
    M = M.reshape(-1, M.shape[-1])
    return np.ascontiguousarray(np.vstack((M.real,M.imag)))


def _synthesis(Y,table,n):
    Y = Y.reshape(len(Y),-1)
    Z = np.hstack((Y.real,-Y.imag)) @ table
    return Z[:,:n],Z[:,n:]


class Causal:
    """Causal variant. Nonreal alpha implies averaging alpha and its conjugate."""
    def __init__(self,A,B,h,alpha=2.**-10,k=3):
        A,B,h = _inputs(A,B,h)
        self.n, self.b = B.shape
        self.h, self.k = h, k
        mu, d, weights = spectrum(h,alpha)
        self.nfactor = len(mu)
        self.nblock = len(mu)*k
        a = laurent(h,mu,d,k)*weights
        T = np.empty((k,len(mu),self.b,2*self.n),dtype=complex)
        for i, (s,fac) in enumerate(zip(mu,_plan(A,mu))):
            u,v = np.zeros_like(B),B
            shifts = []
            for p in range(k):
                u,v = _shift(fac,s,u,v)
                shifts.append(np.hstack((u.T,v.T)))
            for r in range(k):
                T[r,i] = sum(a[r+p,i]*shifts[p] for p in range(k-r))
        self.table = _real_table(T)
        X = h[:,None]*mu
        self.g = (1+X)/(1-X)
        self.q = h[:,None]/(1-X)

    def __call__(self,c):
        c = _forcing(c,len(self.h),self.b)
        y = np.zeros((self.k,self.nfactor,self.b),dtype=complex)
        Y = np.empty((len(self.h),)+y.shape,dtype=complex)
        for j,force in enumerate(c):
            g,q = self.g[j,:,None],self.q[j,:,None]
            z = Y[j]
            z[0] = g*y[0]+2*q*force
            for r in range(1,self.k):
                z[r] = g*y[r]-q*(z[r-1]+y[r-1])
            y = z
        return _synthesis(Y,self.table,self.n)


class Stationary:
    """Ordinary periodic feedback, final reconstruction only. Caches all factors."""
    def __init__(self,A,B,h,alpha=2.**-10):
        if not np.isreal(alpha):
            raise ValueError("the stationary control requires a real wrap")
        A,B,h = _inputs(A,B,h)
        self.n,self.b = B.shape
        self.B,self.h = B,h
        self.mu,d,weights = spectrum(h,alpha)
        self.nfactor = len(self.mu)
        self.factors = list(_plan(A,self.mu))
        x = h[:,None]*self.mu
        g = (1+x)/(1-x)
        self.a = (alpha*weights/d)*np.cumprod(g,axis=0)
        self.c0 = (-1.)**np.arange(len(h))*alpha/(1-alpha*(-1.)**len(h))
        self.g = g
        self.q = (2*h[:,None])/(1-x)

    def __call__(self,c,k=3):
        c = _forcing(c,len(self.h),self.b)
        if k<1:
            raise ValueError("at least one sweep")
        self.nblock = k*self.nfactor
        Y = np.zeros((self.nfactor,self.b),dtype=complex)
        for j,force in enumerate(c):
            Y = self.g[j,:,None]*Y+self.q[j,:,None]*force
        # Terminal scalar filters are the only time transform needed on the RHS.
        b = np.zeros(2*self.n)
        modes = np.empty((len(self.mu),2*self.n),dtype=complex)
        for it in range(k):
            for i,(s,fac) in enumerate(zip(self.mu,self.factors)):
                u,v = _shift(fac,s,-b[:self.n],self.B@Y[i]-b[self.n:])
                modes[i,:self.n],modes[i,self.n:] = u,v
            if it<k-1:
                b = self.c0[-1]*b+(self.a[-1]@modes).real
        Z = self.c0[:,None]*b + (self.a@modes).real
        return Z[:,:self.n],Z[:,self.n:]
