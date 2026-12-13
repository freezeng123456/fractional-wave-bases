"""Exact-rational minimum redundant-coordinate planner. Rows are 1-based.

The simple binary64 encoder/decoder illustrates formulas on moderate data.
No claim of automatic roundoff certification, range safety, or fast timings.
"""
from fractions import Fraction as Q
from math import sqrt, hypot
from typing import NamedTuple


class Plan(NamedTuple):
    rows: tuple
    witnesses: tuple
    capacities: tuple
    future: tuple


def coeff(h, k, c, e):
    f = 2*h/(h+k)**2
    return f*(c+e*k*k), f*(-c+e*h*k), f*(c+e*h*h), f*2*h*c*e


def step(h, k, b, p):
    A, _, C, det = coeff(h, k, 1, b*b)
    return (det+A*p)/(C+p)


def plan(h, a, b, D, allowed=None):
    """Return Plan or None for infeasible. Binary64 inputs treated as exact rationals."""
    a, b, D = map(Q, (a,b,D))
    h = [Q(0), *map(Q,h), Q(0)]
    n = len(h)-2
    if n < 1 or min(h[1:-1]) <= 0 or not (0 < a <= b):
        raise ValueError("need positive steps and 0<a<=b")
    if D < 1:
        return None
    allowed = set(range(2,n+1) if allowed is None else allowed)
    F = [Q(0)]
    for j in range(1,n+1):
        A,B,C,det = coeff(h[j],h[j+1],D-1,D*a*a-b*b)
        if j == 1:
            f = C
        else:
            G = F[-1]+A
            if G < 0 or (G == 0 and B != 0):
                return None
            f = C if G == 0 else (det+C*F[-1])/G
        if f < 0:
            return None
        F.append(f)
    rows, windows = [], []
    q = last = n+1
    p = K = Q(0)
    for j in range(n,1,-1):
        p = step(h[j],h[j+1],b,p)
        if j in allowed:
            K, q = Q(0), j
        else:
            K = step(h[j],h[j+1],b,K)
        if p > F[j-1]:
            if K > F[j-1]:
                return None
            assert j <= q < last
            windows.append((j,last-1))
            rows.append(q)
            last, p = q, K
    P = [Q(0)]*(n+2)
    chosen = set(rows)
    for j in range(n,0,-1):
        if j not in chosen:
            P[j] = step(h[j],h[j+1],b,P[j+1])
        assert P[j+1] <= F[j]
    return Plan(tuple(reversed(rows)),tuple(reversed(windows)),tuple(F[1:]),tuple(P[1:]))


def blocks(h, b, result):
    """Return ordinary and extra coefficients plus isometric synthesis columns."""
    h = list(map(float,h))+[0.]
    b = float(b)
    chosen = set(result.rows)
    for j, (t,k) in enumerate(zip(h,h[1:]),1):
        s = t+k
        p = float(result.future[j])
        alpha, beta, gamma = sqrt(2*t), b*sqrt(2*t), sqrt(p)
        L = hypot(alpha,t*beta,s*gamma)
        J = hypot(k*beta*gamma,alpha*gamma,alpha*beta)
        d = (alpha/L,t*beta/L,s*gamma/L)
        n = (-k*beta*gamma/J,-alpha*gamma/J,alpha*beta/J)
        m = tuple(n[i-2]*d[i-1]-n[i-1]*d[i-2] for i in range(3))
        yield ((2*t+p*s*k)/L,(2*t*t*b*b+p*s)/L,J/L if j in chosen else None,d,m)


def encode(h,b,result,v,u):
    for t, (g,f,extra,_,_), vi,ui in zip(h,blocks(h,b,result),v,u):
        yield (g*vi+f*ui, None if extra is None else extra*(ui-float(t)*vi))


def decode(h,b,result,code):
    """Output sqrt(2h)*v, b sqrt(2h)*u and terminal scaled state at each prefix."""
    state = 0.
    for (_,_,_,d,m),(y,r) in zip(blocks(h,b,result),code):
        w = state if r is None else r
        V,U,state = (x*y+z*w for x,z in zip(d,m))
        yield V,U,state
