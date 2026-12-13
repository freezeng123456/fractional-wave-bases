"""Rational checks of the constant-step examples in POLES.md."""
from fractions import Fraction as Q
from math import isqrt


def root_bounds(x):
    # Floor after scaling, with no dependence on binary floating point.
    x = Q(x)
    scale = 10**30
    floor = isqrt((x.numerator * scale**2) // x.denominator)
    assert floor**2 <= x * scale**2 < (floor + 1)**2
    return Q(floor, scale), Q(floor + 1, scale)


def atan_bounds(x):
    assert 0 <= x <= Q(1, 2)
    lo = sum((-1)**j * x**(2*j+1) / (2*j+1) for j in range(48))
    return lo, lo + x**97 / 97


def phase_bounds(L, H, h):
    # Machin's identity and the arctan subtraction formula.
    a, b = atan_bounds(Q(1, 5))
    c, d = atan_bounds(Q(1, 239))
    pi_lo, pi_hi = 16*a - 4*d, 16*b - 4*c
    l0, l1 = root_bounds(L)
    r0, r1 = root_bounds(H)
    t0 = h*(r0-l1) / (1+h*h*l1*r1)
    t1 = h*(r1-l0) / (1+h*h*l0*r0)
    return 2*atan_bounds(t0)[0] / pi_hi, 2*atan_bounds(t1)[1] / pi_lo


def stationary(L, H, h, x):
    return 1/(x-L) - 1/(H-x) - 1/(2*x) - h*h/(1+h*h*x)


def enclose(L, H, h):
    L, H, h = map(Q, (L, H, h))
    assert h*h*H <= 1
    u, v = L, H
    for _ in range(100):
        t = (u + v) / 2
        if stationary(L, H, h, t) > 0:
            u = t
        else:
            v = t
    assert stationary(L, H, h, u) >= 0 >= stationary(L, H, h, v)
    q0 = 2*h*(u-L)*(H-v) / ((H-L)*root_bounds(v)[1]*(1+h*h*v))
    q1 = 2*h*(v-L)*(H-u) / ((H-L)*root_bounds(u)[0]*(1+h*h*u))
    a0, a1 = phase_bounds(L, H, h)
    print(f"L={L} H={H} h={h}")
    for name, lower, upper in [
            ("lambda_star", u, v), ("p_star_squared", (H-v)/(v-L), (H-u)/(u-L)),
            ("Q", q0, q1), ("A", a0, a1), ("Q/A", q0/a1, q1/a0)]:
        scale = 10**12
        a, b = int(lower*scale), -((-upper*scale)//1)
        print(f"  {a//scale}.{a%scale:012d} <= {name} <= {b//scale}.{b%scale:012d}")
    return q0, q1, a0, a1


q0, q1, a0, a1 = enclose(512, 2048, Q(1, 64))
assert Q("0.26954980") < q0 <= q1 < Q("0.26954981")
assert Q("0.17547965") < a0 <= a1 < Q("0.17547966")
assert q0/a1 > Q("1.536")

L, H, h, x = map(Q, (338, 1196, Q(1, 52), 676))
q0, q1, a0, a1 = enclose(L, H, h)
assert stationary(L, H, h, x) == 0
assert (H-x)/(x-L) == Q(20, 13)
assert 2*h*(x-L)*(H-x)/((H-L)*26*(1+h*h*x)) == Q(8, 33)
assert q0 <= Q(8, 33) <= q1
assert Q("0.15727950") < a0 <= a1 < Q("0.15727951")
