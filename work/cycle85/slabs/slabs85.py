"""Uniform h=1/64. Rowwise C84 ellipse cutoffs, analytic error only."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]/'outputs'/'WavePairs'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ellipse84 import arb, precision, require, terms, check, C, D


def _arc_bounds(r, p, count):
    """Yield lower pair attenuation and upper angle, bounding both half-ellipses."""
    m, w = D*(r+1/r)/2, D*(r-1/r)/2
    a, b, r2, _ = next(terms(p))
    d, x, y = 1+r*r*r2, 2*r*a, 2*r*b
    c = (r*r-1)*(1-r2)
    phi_star = (w/(C*C-m*m).sqrt()).atan()

    def node(t, u):
        re, im, T = C-m*t, w*u, d-x*t
        return t, T, T*T-y*y*u*u, (re*re+im*im).sqrt(), (im/re).atan()

    step = arb.pi()/count
    left = node(arb(1), arb(0))
    for j in range(1, count+1):
        if j == count:
            right = node(arb(-1), arb(0))
        else:
            u, t = (step*j).sin_cos()
            right = node(t, u)
        t0, v0, d0, lo, phi0 = left
        t1, v1, d1, hi, phi1 = right
        den = d0.max(d1)
        require(den>0 and lo>1 and hi>lo, 'arc geometry')
        gain = (1+c*(2*v0.min(v1)+c)/den).log()/2
        require(gain>0, 'pair attenuation')
        phi = phi1 if C*t1>m else phi0 if C*t0<m else phi_star
        require(phi>0 and phi<arb.pi()/2, 'arc angle')
        yield gain, lo, hi, phi
        left = right


def _stops(N, scale, p, R, budget, bins, sizes):
    r = arb(R)
    m = D*(r+1/r)/2
    h = arb(1)/64
    pre = 4*m*arb(2*scale).sqrt()*N*h/((C-m).sqrt()*(1-1/r**2))
    margin = r.log()+(arb(budget)/pre).log()
    center = -h.log()
    q0, q1 = arb(4.39), arb(4.391)
    require(center<q0 and q0*(q0-center).tanh()<1 and q1*(q1-center).tanh()>1,
            'speed bracket')
    peak = q1/(q0-center).cosh()
    alpha = [arb(i)/bins for i in range(bins+1)]
    limits = [[arb(N-1)]*len(sizes) for _ in range(bins)]
    for gain, lo, hi, phi in _arc_bounds(r, p, 48):
        allowances = [margin+size*gain for size in sizes]
        low, high = (scale*lo).log()/2, (scale*hi).log()/2
        if scale == 1:
            require(high<center, 'monotone speed')
        for j, (beta, eta) in enumerate(zip(alpha, alpha[1:])):
            ql, qu = beta*low, eta*high
            if scale == 1:
                z = (eta*phi/2).sin()/(qu-center).cosh()
            else:
                if qu<q0:
                    speed = qu/(qu-center).cosh()
                elif ql>q1:
                    speed = ql/(ql-center).cosh()
                else:
                    speed = peak
                z = speed*phi/(2*low)
            require(z>0 and z<1, 'propagation growth')
            g = z.atanh()
            for k, amount in enumerate(allowances):
                if not amount>=0:
                    limits[j][k] = arb(-1)
                elif limits[j][k]>=0:
                    limits[j][k] = limits[j][k].min(amount/g)
    return [[1+int(b.lower().floor().unique_fmpz()) for b in row] for row in limits]


def cuts(N, scale, p, R, budget=5e-7, bits=4, levels=(.25,.5,.75,1.)):
    """Pair counts and inclusive 1-based stopping steps. Zero means no approved row.

    Row j covers the closed interval [j/2**bits, (j+1)/2**bits]. For every
    returned row t, synthesize from its own table using the full history 1:t.
    Combine with a separate numerical certificate as in SLABS.md.
    """
    require(type(N) is int and 1<=N<=1536 and type(bits) is int and 0<=bits<=6,
            'history or order subdivision')
    require(type(scale) is int and scale in (1,65536), 'spectral scale')
    require(type(p) is np.ndarray and p.dtype==np.complex128 and p.ndim==1 and
            1<=len(p)<=256 and np.all(p==p[0]), 'one repeated upper-half pair')
    require(type(R) in (float,np.float64) and type(budget) in (float,np.float64),
            'binary64 radius and budget')
    R, budget, p = float(R), float(budget), p.copy()
    lev = tuple(float(v) for v in levels)
    require(1<=len(lev)<=256 and lev[-1]==1 and all(a<b for a,b in zip((0.,)+lev,lev)),
            'increasing levels ending at one')
    def pairs(v):
        a,b = v.as_integer_ratio()
        return (len(p)*a+b-1)//b
    sizes = list(map(pairs, lev))
    full = check(np.full(N,1./64.),p,R,budget=budget,scale=scale)
    bins = 1<<bits
    short = sorted(set(sizes)-{len(p)})
    stops = np.full((bins,len(sizes)),N,dtype=np.int64)
    if short:
        with precision(144):
            ranges = np.array(_stops(N,scale,p,R,budget,bins,short),dtype=np.int64)
        for k, m in enumerate(sizes):
            if m!=len(p):
                stops[:,k] = ranges[:,short.index(m)]
    require(np.all((stops>=0)&(stops<=N)) and np.all(stops[:,1:]>=stops[:,:-1])
            and np.all(stops[:,-1]==N) and 0<full.bound<=budget, 'cutoff check')
    sizes = np.asarray(sizes, dtype=np.int64)
    stops.flags.writeable = sizes.flags.writeable = False
    return NS(stops=stops, sizes=sizes, bound=budget, full_bound=full.bound, bits=bits)
