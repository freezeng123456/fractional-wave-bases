"""Tiny exact checks for MINIMAX.md. Standard library only."""
from fractions import Fraction as Q
from itertools import permutations


def transpose(A):
    return list(zip(*A))


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def matmul(A, B):
    return [[dot(row, col) for col in transpose(B)] for row in A]


def times(A, x):
    return [dot(row, x) for row in A]


def difference(A, B):
    return [[x-y for x, y in zip(r, s)] for r, s in zip(A, B)]


def determinant(A):
    def term(p):
        value = 1
        for j, k in enumerate(p):
            value *= A[j][k] * (-1)**sum(i > k for i in p[:j])
        return value
    return sum(term(p) for p in permutations(range(len(A))))


def three_steps():
    R = [[0, 0, 0], [1, Q(1, 2), 0], [Q(-1, 2), Q(3, 4), Q(1, 2)]]
    W = [[1, 0, 0], [0, 3, 0], [0, 0, 3]]
    X = [[9, 4, 0], [4, 9, 2], [0, 2, 4]]
    assert difference(X, matmul(transpose(R), matmul(X, R))) == W
    T = difference([[10*v for v in row] for row in W], X)
    assert [determinant([row[:j] for row in T[:j]]) for j in (1, 2, 3)] == [1, 5, 126]
    x, y = [1, Q(1, 6), Q(7, 8)], [0, 1, 0]
    p = dot(y, times(X, times(R, x)))
    d = dot(x, times(X, x)) - 3*x[2]**2
    assert p == Q(79, 8) and d == Q(2291, 192)
    assert p*p/(d*dot(y, times(X, y))) == Q(79, 87) > Q(9, 10)
    print("Three-step analytic causal squared lower bound", Q(79, 87))


def two_steps():
    a, b, c = Q(1, 2), Q(-1, 2), Q(5, 12)
    A = [[a, 0], [c, b]]
    v = [1, Q(-2, 3)]
    h = times(A, v)
    assert h == [a, Q(3, 4)]
    assert times(transpose(A), h) == [Q(9, 16)*u for u in v]
    assert matmul(A, A) == [[Q(1, 4), 0], [0, Q(1, 4)]]
    # The determinant gives the smaller squared singular value 1/9.
    assert determinant(A)**2 / Q(9, 16) == Q(1, 9)
    gamma2 = (Q(9, 16) + Q(1, 16)) / (1 + Q(9, 16))
    assert gamma2 == Q(2, 5)
    g2, h2 = [v[1], h[1]], [h[1], a*a*v[1]]
    assert -h2[0]/h2[1] == Q(9, 2)
    # Fit p(z)=b+t(z-b). Suppress common Fourier norm factor 1/(1-a^4).
    def inner(x, y):
        return dot(x, y) + a*a*(x[0]*y[2]+x[2]*y[0])
    u = [b*x-gamma2*y for x, y in zip(h2, g2)] + [0]
    w = [-b*h2[0], h2[0]-b*h2[1], h2[1]]
    err = inner(u, u) - inner(u, w)**2/inner(w, w)
    lower = gamma2 + err/(gamma2*(dot(v, v) + dot(h, h)))
    assert lower == Q(5399, 13400)
    print("Two-step finite squared lower bound from least squares", lower)


class I:
    """Rational intervals for signs on the full initial root bracket."""
    def __init__(self, x, y=None):
        self.lo, self.hi = Q(x), Q(x if y is None else y)
        assert self.lo <= self.hi

    def __add__(self, other):
        b = interval(other)
        return I(self.lo+b.lo, self.hi+b.hi)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-interval(other))

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        b = interval(other)
        products = [x*y for x in (self.lo, self.hi) for y in (b.lo, b.hi)]
        return I(min(products), max(products))

    __rmul__ = __mul__

    def reciprocal(self):
        assert self.lo*self.hi > 0
        return I(1/self.hi, 1/self.lo)

    def __truediv__(self, other):
        return self * interval(other).reciprocal()

    def __rtruediv__(self, other):
        return self.reciprocal() * other


def interval(x):
    return x if isinstance(x, I) else I(x)


def strict_example():
    a, b, c = Q(1, 2), Q(-1, 2), Q(5, 12)

    def optimum(r):
        return 2*(1-r*r)*(1-r*r)/(9*r)

    def equation(r):
        S = optimum(r)
        return S*(1+9/(16*(1-r*r)))-Q(5, 16)-r/4-(1-S)*S/(S-a*a)*c*c

    lo, hi = Q(39149, 10**5), Q(39150, 10**5)
    assert equation(lo) > 0 > equation(hi)
    r = I(lo, hi)
    S = optimum(r)
    assert S.lo > Q(5399, 13400) > a*a
    m = -r
    lam = S/(S-a*a)
    D = 1-2*a*m+a*a
    H = b*b + lam*c*c*(1-m*m)/D
    e = (H-b*m)/(1+H-2*b*m)
    f = c*(1-e)*(a-m)/D
    q = c*(1-e)-a*f
    assert (q*f).lo > 0
    R = q*q + f*f
    n = (a*(R+2*q*f*m)-R*m)/(2*q*f)
    assert (m*m).hi < n.lo and n.hi < 1
    assert Q(73, 100) < n.lo and n.hi < Q(74, 100)
    for _ in range(52):
        mid = (lo+hi)/2
        if equation(mid) > 0:
            lo = mid
        else:
            hi = mid
    assert equation(lo) > 0 > equation(hi)
    assert Q(406962836774, 10**12) < optimum(hi) < optimum(lo) < Q(406962836775, 10**12)
    print("Exact two-step finite optimum squared in (0.406962836774, 0.406962836775)")


if __name__ == "__main__":
    three_steps()
    two_steps()
    strict_example()
