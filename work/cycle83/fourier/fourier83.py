"""Synthetic, unverified binary64 illustration of UPPER.md. No held inputs."""
from dataclasses import dataclass
import numpy as np
from scipy.special import erf


@dataclass
class Warp:
    a: float
    b: float
    h: np.ndarray
    eps: float

    def __post_init__(self):
        a, b, h = self.a, self.b, np.asarray(self.h)
        assert 0 < a < b and h.ndim == 1 and np.all(h > 0)
        h0, h1 = min(h), max(h)
        n = len(h)
        P = 44.
        m = 1 / np.cosh(max(abs(np.log(h0)), abs(np.log(h1) + b + 2)))
        cf = 2*np.sqrt((h1/h0)*(1+np.exp(2*b))*(1+h1*h1*np.exp(2*b)))
        cw = np.e*(b-a+14)
        low, high = m*(b-a), P*(b-a+4)
        C = cf*(1+np.exp(2)+(2+high/np.pi)*2*np.exp(2)/(-np.expm1(-low/P))
                +16*P*cw*(1/low+1/(np.pi*m)))
        self.L = np.log(C*n**2/self.eps)
        self.d = self.L/n
        self.sig = self.d**(1/3)
        if self.L < 1 or self.sig > min(1, a/4):
            raise ValueError('N too small for this asymptotic construction')
        dx = self.sig/np.sqrt(1+4/a)
        i0 = int(np.ceil(a/(2*dx)))
        x = np.arange(int(np.ceil((b+1)/dx))+1)*dx
        hdistinct, hcounts = np.unique(h, return_counts=True)
        g = sum(count/np.cosh(np.log(hj)+x)
                for hj, count in zip(hdistinct, hcounts))/n
        self.knots = x[i0:]
        q = np.maximum.accumulate(x*g)[i0:]/self.knots
        self.steps = np.array([q[0]-1, 1-q[-1]])
        self.hinges = np.diff(np.r_[0, np.diff(q)/dx, 0])
        self.lo, self.hi = a-2*self.d, b+2*self.d
        self.base = self.primitive(self.lo)
        self.T = self.s(self.hi)
        self.M = 2*int(n*self.T/(2*np.pi))+1
        self.bound = cf*n*np.exp(-self.L)*(1+np.exp(2)
                    +(1+self.M)*2*np.exp(2)/(-np.expm1(-self.T/P))
                    +16*P*cw*(1/self.T+1/(np.pi*m*self.d)))

    def primitive(self, x):
        x = np.asarray(x)
        t, sig, d = x[..., None]-self.knots, self.sig, self.d
        F = np.arctan2(sig, -t)/np.pi
        H = t*F+sig/np.pi
        J = ((t*t+sig*sig)*F+t*sig/np.pi)/2
        return ((1+7*sig**2)*x + J@self.hinges + H[...,[0,-1]]@self.steps
                +12*d*(np.arcsinh((x-self.a)/d)+np.arcsinh((x-self.b)/d)))

    def s(self, x):
        return self.primitive(x)-self.base

    def p(self, z):
        z = np.asarray(z)
        t, sig, d = z[..., None]-self.knots, self.sig, self.d
        F = .5+np.arctan(t/sig)/np.pi
        H, Hp = t*F+sig/np.pi, F+t*sig/(np.pi*(t*t+sig*sig))
        return (1+7*sig**2 + H@self.hinges + Hp[...,[0,-1]]@self.steps
                +12*d*(1/np.sqrt((z-self.a)**2+d*d)+1/np.sqrt((z-self.b)**2+d*d)))

    def sample(self):
        target = self.T*np.arange(self.M)/self.M
        lo, hi = np.full(self.M, self.lo), np.full(self.M, self.hi)
        for _ in range(54):
            mid = lo+(hi-lo)*.5
            left = self.s(mid) < target
            lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
        self.t = (lo+hi)*.5
        self.t[0] = self.lo
        k = np.sqrt(self.L)/self.d
        self.w = .5*(erf(k*(self.t-self.a+self.d))-erf(k*(self.t-self.b-self.d)))
        return np.max(np.abs(self.s(self.t)-target))

    def cardinal(self, x, window=True):
        z = self.s(x)[..., None]/self.T - np.arange(self.M)/self.M
        z -= np.rint(z)
        raw = np.sinc(self.M*z)/np.sinc(z)
        return self.w*raw if window else raw


def diagnostic():
    # Repeated deterministic profiles make the density maximum move with x.
    n, a, b = 512, 2.5, 6.
    h = np.resize([1/16, 1/64, 1/128, 1/16, 1/16], n)
    w = Warp(a, b, h, 1e-6)
    residual = w.sample()
    print('N M L sigma upper_indicator', n, w.M, w.L, w.sig, w.bound)
    print('max warp residual', residual)
    assert w.bound < 1e-6 and residual < 1e-11
    grid = np.linspace(a, b, 2001)
    order = np.linspace(0., 1., 1001)[:, None]
    vals = np.zeros((len(order), len(grid)))
    for hj, count in zip(*np.unique(h, return_counts=True)):
        vals += count*order/np.cosh(np.log(hj)+order*grid)
    S = vals.max(axis=0)/n
    D = np.minimum(grid-a, b-grid)
    Y = .5*np.minimum(w.sig, w.d+D)
    margin = w.p(grid+1j*Y).real-S-6.25*w.sig**2-6*w.d/(w.d+D)
    print('sampled phase count', np.trapz(S, grid)*n/np.pi,
          'maximizer range', order[vals.argmax(axis=0)].min(), order[vals.argmax(axis=0)].max())
    print('minimum sampled contour slack', min(margin))
    assert min(margin) >= 0
    x = a+(b-a)*np.linspace(0., 1., 19)**1.3
    assert np.max(abs(np.linalg.norm(w.cardinal(x, False), axis=1)-1)) < 3e-12
    C = w.cardinal(x)
    print('max cardinal row sums', np.linalg.norm(C, axis=1).max(), abs(C).sum(axis=1).max())
    # Time propagation in physical site coordinates via a complex impulse.
    # Reference on x uses the separate real 2-by-2 recurrence.
    for alpha in (0., .61, 1.):
        freq = np.exp(alpha*x)
        sites = np.exp(alpha*w.t)
        z = np.zeros(w.M, complex)
        dU = np.zeros_like(x)
        dV = np.zeros_like(x)
        outputs, refs = [], []
        for j, hj in enumerate(h):
            load = 2*hj if j == 2 else 0.
            r = 1j*hj*sites
            z = ((1+r)*z+load)/(1-r)
            outputs.append(np.stack([z.imag/sites, z.real], axis=-1))
            q = hj*freq
            dU, dV = (((1-q*q)*dU+2*q*dV+q*load)/(1+q*q),
                      ((1-q*q)*dV-2*q*dU+load)/(1+q*q))
            refs.append(np.stack([dU, dV], axis=-1))
        refs = np.array(refs).transpose(1, 0, 2)
        F = np.stack(outputs, axis=1).reshape(w.M, 2*n)
        def prefix(X, goal):
            X = X.reshape(goal.shape).copy()
            X[..., 0] *= freq[:, None]
            assert np.all(X[:, :2] == 0)
            def norm(Z):
                return np.sqrt(np.cumsum(np.sum(Z**2, axis=(0, 2))*2*h))
            return np.max(norm(X-goal)[2:]/norm(goal)[2:])
        single = prefix(C@F, refs)
        # Naive combination loses near cancellation. Exactly exposing the
        # small difference of these particular dyadic loads restores it.
        B1 = np.ones_like(x)
        B2 = B1+2.**-35*(np.arange(len(x))-9)
        diff = B1-B2
        goal = diff[:, None, None]*refs
        raw = prefix(np.hstack([C*B1[:, None], C*B2[:, None]])@np.vstack([F, -F]), goal)
        reduced = prefix((C*diff[:, None])@F, goal)
        print('order', alpha, 'max prefix errors single / naive pair / exposed difference',
              single, raw, reduced)
        assert max(single, reduced) < 1e-9
    print('These are binary64 smoke tests, not enclosures.')


if __name__ == '__main__':
    diagnostic()
