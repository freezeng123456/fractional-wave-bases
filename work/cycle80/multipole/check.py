"""Tiny deterministic controls using only the Python standard library."""
from fractions import Fraction as F
from math import sqrt


def moments(ratios, contact):
    t = [a*a for a in ratios]
    w = [1/(a*(u+contact)**2) for a, u in zip(ratios, t)]
    m0, m1, m2, m3 = (sum(v*u**k for u, v in zip(t, w)) for k in range(4))
    den = m0*m2 - m1**2
    return (m0*m3-m1*m2)/den, (m1*m3-m2**2)/den


def design(ratios, iterations=48):
    low = min(ratios)**2
    high = max(ratios)**2
    for _ in range(iterations):
        c = (low+high)/2
        S, P = moments(ratios, c)
        if P == c*c:
            low = high = c
            break
        if P > c*c:
            low = c
        else:
            high = c
    assert moments(ratios, low)[1] >= low*low
    assert moments(ratios, high)[1] <= high*high
    A, B = sum(ratios), sum(1/a for a in ratios)
    c = (low+high)/2
    S, P = moments(ratios, c)
    # Spot checks of the exact majorant at rational frequencies.
    for x in (F(0), F(1,11), F(1), F(9,4), F(22), c):
        g = (A*x+B*P)/(x*x+S*x+P)
        f = sum(a/(x+a*a) for a in ratios)
        assert g >= f and ((g == f) == (x == 0 or x == c))
    cost = (A+B*sqrt(P))/sqrt(S+2*sqrt(P))
    print(f"contact {float(c):.15g}, bracket width {float(high-low):.3g}, cost {cost:.15g}")
    return S, P


def temporal(b, s, rhs):
    """Solve (I+DS-s(D+S))x = rhs independently by substitution."""
    x = []
    prev = 0
    for bj, val in zip(b, rhs):
        prev = (val + (s-bj)*prev)/(1-s*bj)
        x.append(prev)
    return x


def projection_check(r, a, y, z):
    b = [(v-1)/(v+1) for v in r]
    s = [(v-1)/(v+1) for v in a]
    n = len(r)
    h = [(1-bj)*yj for bj, yj in zip(b, y)]
    x = temporal(b, z, h)
    approx = [0]*n
    node_product = 1
    # Project the input series by successively peeling off one rational basis function.
    for si in s:
        v = temporal(b, si, h)
        approx = [w + node_product*(1-si*si)*u/(1-si*z) for w, u in zip(approx, v)]
        node_product *= (z-si)/(1-si*z)
        h = [(bj-si)*v[j] + (1-bj*si)*(v[j-1] if j else 0) for j, bj in enumerate(b)]
    # Apply the temporal product in reverse order directly to the exact history.
    q = x
    for si in reversed(s):
        rhs = [(bj-si)*q[j] + (1-bj*si)*(q[j-1] if j else 0) for j, bj in enumerate(b)]
        q = temporal(b, si, rhs)
    return max(abs(v-p-node_product*u) for v, p, u in zip(x, approx, q))


if __name__ == "__main__":
    symmetric = [F(1,2), F(1), F(2)]
    design(symmetric)
    S, P = moments(symmetric, F(1))
    assert P == 1 and S+2 == F(70,13)
    assert (sum(symmetric)+sum(1/a for a in symmetric))**2/(S+2) == F(91,10)
    assert sum(2*a/(1+a*a) for a in symmetric) - F(18,7) == F(1,35)
    r = [F(v) for v in ("1", "1/2", "5/2", "1", "7/4", "3", "2/3", "1")]
    design(r)
    a = [F(v) for v in ("3/4", "7/3", "3/4", "7/3", "3/4")]
    y = [3, 0, -5, 4, -7, 1, -1, 2]
    assert projection_check(r, a, y, F(3,5)) == 0
    print("rational off-circle projection exact")
    defect = projection_check(r, a, y, complex(0.6, 0.8))
    print(f"unit-circle projection max absolute defect {defect:.3g}")
    assert defect < 1e-12
