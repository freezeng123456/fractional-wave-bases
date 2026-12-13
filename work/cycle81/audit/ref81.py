"""Independent dyadic audit of a two-source midpoint wave trajectory.

steps contains FULL time steps. See README.md for the enclosure. A floating
correction is optional. No correctness property of SuperLU is required.
"""
from math import inf, isfinite, isqrt, nextafter
from numbers import Integral

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def _operator(A):
    """Check symmetric integral diagonal dominance and exclude null components."""
    if (not sp.issparse(A) or A.format != 'csr' or A.shape[0] != A.shape[1]
            or not A.shape[0] or A.dtype.kind not in 'iuf'
            or (A.dtype.kind == 'f' and A.dtype != np.float64)):
        raise ValueError('Expected integral real square CSR matrix')
    A = A.copy()
    A.check_format(full_check=True)
    n = A.shape[0]
    rows = []
    for start, stop in zip(A.indptr[:-1], A.indptr[1:]):
        row = {}
        for j, a in zip(A.indices[start:stop].tolist(), A.data[start:stop].tolist()):
            if j in row or not isfinite(a) or a != int(a):
                raise ValueError('Duplicate column or noninteger coefficient')
            row[j] = int(a)
        rows.append({j: a for j, a in row.items() if a})
    sign = [0]*n
    for root in range(n):
        if sign[root]:
            continue
        sign[root], todo, pinned = 1, [root], False
        while todo:
            i = todo.pop()
            slack = rows[i].get(i, 0)
            for j, a in rows[i].items():
                if j == i:
                    continue
                if rows[j].get(i) != a:
                    raise ValueError('Nonsymmetric stiffness')
                slack -= abs(a)
                s = -sign[i] if a > 0 else sign[i]
                if sign[j]:
                    pinned |= sign[j] != s
                else:
                    sign[j] = s
                    todo.append(j)
            if slack < 0:
                raise ValueError('Not diagonally dominant')
            pinned |= slack > 0
        if not pinned:
            raise ValueError('Singular component')
    return [tuple(r.items()) for r in rows]


def _array(x, shape):
    a = np.asarray(x)
    if (a.shape != shape or a.dtype not in (np.float64, np.complex128)
            or not np.isfinite(a).all()):
        raise ValueError(f'Expected finite binary64 array of shape {shape}')
    return a


def _parts(x, complex_case):
    return np.stack((x.real,x.imag)) if complex_case else x[None,...]


def _lift(values, p, exact=True):
    # Exact at the input scale. For trial corrections truncation is harmless.
    z = []
    for value in values:
        a, b = value.as_integer_ratio()
        shift = p+1-b.bit_length()
        if shift < 0 and exact:
            raise ArithmeticError('Unresolved input scale')
        z.append(a << shift if shift >= 0 else a >> (-shift))
    return z


def _matvec(rows, x):
    return [sum(a*x[j] for j,a in row) for row in rows]


def _energy(rows, x, y):
    return sum(a*b for a,b in zip(x,_matvec(rows,x))) + sum(a*a for a in y)


def _defect(rows, h, s, u, v, x, y, f=None):
    # h / 2**s is the halfstep. Inputs x,y are previous nodal values.
    ru = [((a-b) << s)-h*(c+d) for a,b,c,d in zip(u,x,v,y)]
    ax = _matvec(rows,[a+b for a,b in zip(u,x)])
    if f is not None:
        ax = [a-2*b for a,b in zip(ax,f)]
    rv = [((c-d) << s)+h*a for a,c,d in zip(ax,v,y)]
    return ru,rv


def _trial(A, eye, t, scale, residual, old):
    # Any finite vectors are valid. A failed solve leaves a zero proposal.
    u,v = old
    try:
        with np.errstate(over='raise', invalid='raise', under='ignore'):
            h = t*0.5
            a,b = (np.array([x/scale for x in r]).reshape(u.T.shape).T
                   for r in residual)
            L = splu(eye + (h*h)*A)
            w = L.solve(v + 0.5*b - h*(A@(u + 0.5*a)))
            x,y = u+a+t*w, 2*w-v
            if np.isfinite(x).all() and np.isfinite(y).all():
                return x,y
    except (ArithmeticError, RuntimeError, ValueError):
        pass
    return np.zeros_like(u), np.zeros_like(v)


def _ceilroot(x):
    return 0 if not x else isqrt(x-1)+1


def _float_ratio(a,b,up):
    try:
        x = a/b
    except OverflowError:
        return inf if up else 0.
    if not isfinite(x):
        return inf if up else 0.
    p,q = x.as_integer_ratio()
    if up and p*b < a*q:
        x = nextafter(x,inf)
    if not up and p*b > a*q:
        x = nextafter(x,0.)
    if isfinite(x):
        p,q = x.as_integer_ratio()
        if (up and p*b < a*q) or (not up and p*b > a*q):
            return inf if up else 0.
    return x


def _bounds(E2, X2, T2, shift):
    # E = distance from returned to trial, X = trial norm, T = tail bound.
    a, b = E2 << (2*shift), X2 << (2*shift)
    t = _ceilroot(T2)
    lo = _float_ratio(max(0,isqrt(a)-t),_ceilroot(b)+t,False)
    d = isqrt(b)-t
    hi = _float_ratio(_ceilroot(a)+t,d,True) if d > 0 else inf
    return lo,hi


def intervals(A,B,steps,C,u,v,prec=192):
    """Return outward binary64 endpoints for each weighted prefix error."""
    if not isinstance(prec,Integral) or prec < 64:
        raise ValueError('Need at least 64 guard bits')
    prec = int(prec)
    rows = _operator(A)
    n = len(rows)
    B,steps = np.asarray(B),np.asarray(steps)
    N = steps.size
    if B.shape != (n,2) or B.dtype.kind not in 'iu':
        raise ValueError('Expected two integer source columns')
    if (steps.shape != (N,) or not N or steps.dtype != np.float64
            or not (np.isfinite(steps) & (steps>0)).all()):
        raise ValueError('Expected positive full binary64 time steps')
    C,u,v = _array(C,(N,2)),_array(u,(n,N)),_array(v,(n,N))
    complex_case = any(np.iscomplexobj(x) for x in (C,u,v))
    C,u,v = (_parts(x,complex_case) for x in (C,u,v))
    if complex_case:
        rows += [tuple((i+n,a) for i,a in row) for row in rows]
    b0,b1 = B.T.tolist()
    # All input fields and C are integer multiples of 2**-p.
    p = max(0,53-min(int(np.frexp(x)[1].min()) for x in (u,v,C)))
    tau = steps.tolist()
    s = max(x.as_integer_ratio()[1].bit_length() for x in tau)
    half = _lift(tau,s-1)
    q = p+prec
    F = A.astype(np.float64).tocsc()
    I = sp.eye(n,format='csc')
    old = (np.zeros((n,len(C))),)*2
    x = y = ex = ey = [0]*len(rows)
    E2 = X2 = T2 = tail = 0
    active = mismatch = False
    out = []
    for j,(t,h) in enumerate(zip(tau,half)):
        U,V = (_lift(z[:,:,j].ravel().tolist(),p) for z in (u,v))
        f = [a*m+b*k for z in C[:,j,:] for a,b in [_lift(z.tolist(),p)]
             for m,k in zip(b0,b1)]
        active |= any(f)
        mismatch |= any(U) or any(V)
        if not active and not mismatch:
            out.append((0.,0.))
            continue
        R = _defect(rows,h,s,U,V,x,y,f)
        old = _trial(F,I,t,1 << (p+s),R,old)
        eu,ev = (_lift(z.T.ravel().tolist(),q,False) for z in old)
        D = _defect(rows,h,s,eu,ev,ex,ey)
        ru,rv = ([(a << prec)-b for a,b in zip(r,d)] for r,d in zip(R,D))
        xu,xv = ([(a << prec)-b for a,b in zip(r,d)]
                 for r,d in ((U,eu),(V,ev)))
        E2 += h*_energy(rows,eu,ev)
        X2 += h*_energy(rows,xu,xv)
        tail += _ceilroot(_energy(rows,ru,rv) << (2*prec))
        T2 += h*tail*tail
        out.append(_bounds(E2,X2,T2,s+prec) if active else (inf,inf))
        x,y,ex,ey = U,V,eu,ev
    return np.array(out)


def check(A,B,steps,C,u,v,prec=192):
    """Return (maximum upper bound, number of prefixes), inf on unresolved."""
    r = intervals(A,B,steps,C,u,v,prec)
    return float(r[:,1].max()), len(r)
