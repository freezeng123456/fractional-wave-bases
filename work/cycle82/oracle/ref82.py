"""Independent Arb reference for weighted fractional midpoint wave histories.

The proof in README.md covers both transform and roundoff errors. This imports
only the C76 and C74 reference routines, never solver code or shift tables.
"""
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from math import inf
from pathlib import Path
from time import perf_counter

import numpy as np
from flint import arb, arb_mat


_spec = spec_from_file_location('_c76ref', Path(__file__).resolve().parents[2]
                                / 'cycle76/oracle/ref76.py')
_c76 = module_from_spec(_spec)
_spec.loader.exec_module(_c76)
_precision = _c76._ref._precision
_frac, _rational, _interval = _c76._frac, _c76._rational, _c76._ref._interval


def _array(x, shape):
    x = np.asarray(x)
    if (x.shape != shape or x.dtype not in (np.float64, np.complex128)
            or not np.all(np.isfinite(x))):
        raise ValueError(f'Expected finite float64 or complex128 array of shape {shape}')
    return x


def _weights(w):
    w = np.asarray(w)
    return np.empty(0, dtype=int) if w.shape == (0,) else w


def _energy(u, v, s):
    return sum(l*x*x+y*y for x,y,l in zip(u,v,s)).nonnegative_part()


def _outward(num, target, defect, distortion):
    # num and target are norms of differences and states, not squared norms.
    if not target > defect:
        raise ArithmeticError('Unresolved nonzero target, increase precision')
    scale = (1+distortion)/(1-distortion)
    low = (num-defect).nonnegative_part()/((target+defect)*scale)
    high = scale*(num+defect)/(target-defect)
    if not (low.is_finite() and high.is_finite()):
        raise ArithmeticError('Nonfinite error enclosure')
    if high.upper() > arb(float.fromhex('0x1.fffffffffffffp+1023')):
        return 0., inf
    return _interval(low)[0], _interval(high)[1]


class Oracle:
    """Enclose relative prefix errors for a specified order and history.

    Construct with integer path weights, integer (n,2) source columns and a
    positive binary64 vector h of N HALFsteps. check takes a Fraction or
    integer order, float64 or complex128 forcing c (N,2) and fields u,v (n,N).
    last_interval has shape (N,2). See README.md for conventions and proof.
    """

    def __init__(self, w0, w1, B, h, bits=192):
        start = perf_counter()
        h = np.asarray(h)
        self.N = N = h.size
        h = _c76._float64(h, (N,))
        if not N or np.any(h <= 0):
            raise ValueError('Expected a nonempty vector of positive halfsteps')
        spatial = _c76.Oracle(_weights(w0), _weights(w1), B, bits)
        self.bits, self.n = spatial.bits, spatial.n
        self.n0, self.n1 = spatial.n0, spatial.n1
        self.delta, self.rho = spatial.delta, spatial.rho
        self._s, self._q = spatial._s, spatial._q
        self._nonzero = spatial._nonzero
        self._modal, self._original = spatial._modal, spatial._original
        with _precision(self.bits):
            self._xt, self._y = spatial._x.transpose(), spatial._yt.transpose()
            self._h = list(map(arb,h.tolist()))
            self._distortion = (self.delta + self.rho).upper()
            self._transfer = (self.rho / (1-self.delta).sqrt()).upper()
            if not (self._distortion < 1 and self._transfer < 1):
                raise ArithmeticError('Unresolved spatial transform')
        self.last_interval = self.last_seconds = self.last_target_seconds = None
        self.clear_cache()
        self.setup_seconds = perf_counter()-start

    def clear_cache(self):
        self._cache = self._key = None

    def _shear(self, c):
        # Binary64 -> exact Fractions, then cancel before converting to Arb.
        q = self._q
        l, r = map(Fraction.from_float, c)
        return (l+q*r if self._nonzero[0] else Fraction(0),
                r/q.denominator if self._nonzero[1] else Fraction(0))

    def _build(self, alpha, c):
        start = perf_counter()
        if alpha:
            a = _rational(alpha)
            s = self._s if alpha == 1 else [z**a for z in self._s]
            g0, g1 = self._modal
            transfer = self._transfer
        else:
            s = [arb(1)]*self.n
            g0, g1 = self._original
            transfer = arb(0)
        parts = [c.real.tolist()]
        if np.any(c.imag):
            parts.append(c.imag.tolist())
        zeros = [arb(0)]*self.n
        state = [(zeros,zeros)]*len(parts)
        den = loss = previous = error = arb(0)
        samples = []
        skip = True
        for t,rows in zip(self._h, zip(*parts)):
            force = [self._shear(row) for row in rows]
            if skip and not any(l or r for l,r in force):
                samples.append(None)
                continue
            skip = False
            t2, dt = t*t, 2*t
            step = []
            for z in s:
                k = t2*z
                inv = 1/(1+k)
                step.append(((1-k)*inv,dt*inv))
            now = radii = arb(0)
            next_state = []
            for (u,v), (l,r) in zip(state,force):
                l,r = _rational(l),_rational(r)
                U,V = [],[]
                for x,y,z,g,b,(d,f) in zip(u,v,s,g0,g1,step):
                    load = g*l+b*r
                    X = d*x+f*(y+t*load)
                    Y = d*y+f*(load-z*x)
                    a0,b0 = X.mid(),Y.mid()
                    ra,rb = X.rad(),Y.rad()
                    now += z*a0*a0+b0*b0
                    radii += z*ra*ra+rb*rb
                    U.append(a0)
                    V.append(b0)
                next_state.append((U,V))
            # A modal midpoint update is an energy isometry. Propagate a
            # scalar norm bound, avoiding exponential interval wrapping.
            now = now.nonnegative_part()
            norm = now.sqrt().upper()
            rounding = radii.nonnegative_part().sqrt().upper()
            b = (min(arb(1),t)*transfer).upper()
            error = (((1+b)*error + rounding + b*(previous+norm))/(1-b)).upper()
            den += dt*now
            loss += dt*error*error
            target = den.nonnegative_part().sqrt()
            defect = loss.nonnegative_part().sqrt().upper()
            if not target > defect:
                raise ArithmeticError('Unresolved nonzero target, increase precision')
            state, previous = next_state, norm
            samples.append((state,target,defect))
        self.last_target_seconds = perf_counter()-start
        return s,samples

    def _project(self, x, alpha):
        if not alpha:
            return list(map(arb,x.tolist()))
        return (self._xt*arb_mat(self.n0,self.n1,x.tolist())*self._y).entries()

    def check(self, alpha, c, u, v):
        """Return a float64 upper bound per prefix. Exact zero is required
        on zero target prefixes. A mismatch there yields infinity.
        """
        start = perf_counter()
        self.last_interval = self.last_seconds = self.last_target_seconds = None
        alpha = _frac(alpha)
        if not 0 <= alpha <= 1:
            raise ValueError('Expected 0 <= alpha <= 1')
        c = _array(c, (self.N,2))
        u = _array(u, (self.n,self.N))
        v = _array(v, (self.n,self.N))
        key = alpha, c.dtype.str, c.tobytes()
        with _precision(self.bits):
            if key != self._key:
                self.clear_cache()
                self._cache = self._build(alpha,c)
                self._key = key
            else:
                self.last_target_seconds = 0.
            s, samples = self._cache
            distortion = self._distortion if alpha else arb(0)
            total = arb(0)
            bounds = []
            mismatch = False
            for t,x,y,item in zip(self._h,u.T,v.T,samples):
                state = () if item is None else item[0]
                parts = [(x.real,y.real)]
                if len(state)>1 or np.any(x.imag) or np.any(y.imag):
                    parts.append((x.imag,y.imag))
                for i,(a,b) in enumerate(parts):
                    if i>=len(state) and not (np.any(a) or np.any(b)):
                        continue
                    u0,v0 = self._project(a,alpha), self._project(b,alpha)
                    if i<len(state):
                        U,V = state[i]
                        u0 = [r-w for r,w in zip(u0,U)]
                        v0 = [r-w for r,w in zip(v0,V)]
                    total += (2*t)*_energy(u0,v0,s)
                if item is None:
                    mismatch = mismatch or np.any(x) or np.any(y)
                    bounds.append((inf,inf) if mismatch else (0.,0.))
                else:
                    _,target,defect = item
                    bounds.append(_outward(total.nonnegative_part().sqrt(),
                                            target,defect,distortion))
        self.last_interval = np.array(bounds, dtype=np.float64)
        self.last_seconds = perf_counter()-start
        return self.last_interval[:,1].copy()
