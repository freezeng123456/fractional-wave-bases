"""Tiny exact rational regressions for the compiled coeff80 kernel, no datasets."""
import ctypes as ct
from fractions import Fraction as F
from math import inf, nextafter, sqrt
from pathlib import Path
import subprocess
import sys
import tempfile

from cells81 import defect

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parents[1] / 'cycle80/apply/apply80.c'
PTR = ct.POINTER(ct.c_double)


def prepare():
    flag = '-dynamiclib' if sys.platform == 'darwin' else '-shared'
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        lib = Path(tmp) / 'coeff.so'
        subprocess.run(['cc', '-O3', '-std=c11', '-ffp-contract=off', '-fno-fast-math',
                        '-fPIC', flag, str(KERNEL), '-lm', '-o', str(lib)], check=True)
        run = ct.CDLL(str(lib)).coeff80
    run.argtypes = [ct.c_int, ct.c_int, PTR, PTR, PTR, PTR]
    run.restype = ct.c_int
    return run


def vector(a):
    return (ct.c_double * len(a))(*(float(x) for x in a))


def g2(H, w):
    # Row sums of diag(H)^-1 times the adjacent-sum Gramian.
    return max(((1 + (i > 0)) * x + 2 * y) / a
               for i, (a, x, y) in enumerate(zip(H, w, w[1:] + [0])))


def oscillator(H, y, w):
    # Energy through each prefix of the exact midpoint march, stiffness w².
    x = v = energy = F(0)
    for a, t in zip(H, y):
        z = (w * a)**2
        x, v = (((1-z)*x + a*(2*v+t))/(1+z),
                ((1-z)*v - 2*a*w*w*x + t)/(1+z))
        energy += a * ((w*x)**2 + v**2)
        yield energy


def check(kernel, label, steps, poles, c):
    N, M = len(steps), len(poles)
    assert len(c) == N
    A = F(defect(steps, poles))
    H, P = list(map(F, steps)), list(map(F, poles))
    c = list(map(F, c))
    assert all(x == 0 or F(2)**-700 <= abs(x) <= 1 for x in c)
    buf = (ct.c_double * (M*N))()
    assert kernel(M, N, vector(H), vector(P), vector(c), buf) == 0
    exact = y = [2*a*x for a, x in zip(H, c)]
    edge = [F(0)] * N
    conserved = [F(0)] * N
    worst = F(0)
    vanished = 0
    for i, p in enumerate(P):
        d = rin = rout = F(0)
        new = []
        for j, (a, z) in enumerate(zip(H, y)):
            q = (a-p)/(a+p)
            transformed = q*(z+d)
            new.append(d+transformed)
            d = z-transformed
            emitted = F(buf[i*N+j])
            vanished += (emitted == 0 and d != 0)
            edge[j] += (emitted-d)**2 / p
            rin += exact[j]**2 / a
            rout += new[j]**2 / a
            assert edge[j] <= A*A*rin
            if rin:
                worst = max(worst, edge[j] / (A*A*rin))
            conserved[j] += d*d/p
            assert conserved[j] + rout == rin
        y = new
    count = sum(0 < abs(x) < 2.**-1022 for x in buf)
    if label == 'subnormal':
        assert count and vanished
    rel = F(0)
    for h in (min(H+P), max(H+P)):
        T = [sum(H[i:]) for i in range(N)]
        G2 = max(g2(H, [t*h/a for t, a in zip(T,H)]),
                 g2(H, [t*a/h for t, a in zip(T,H)]))
        for w in (1, 1<<9, 1<<30):
            total = F(0)
            for i, energy in enumerate(oscillator(H, exact, w)):
                total += H[i]*h*edge[i]
                limit = A*A*G2*energy*(1+(w*h)**2)
                assert total <= limit
                if limit:
                    rel = max(rel, total / limit)
    print(f'{label:16s} {N}x{M} A={float(A):.4e} edge/A={sqrt(worst):.4g} '
          f'physical/bound={sqrt(rel):.4g} subnormals={count} vanished={vanished}')


if __name__ == '__main__':
    kernel = prepare()
    low = 2.**-14
    tie = F(1,2)+F(2)**-54
    check(kernel, 'uniform', [.001]*5, [.001]*5, [0, tie, -tie, F(3,7), -F(5,9)])
    check(kernel, 'contrast', [low, 64*low, low, low, 64*low],
          [64*low]*3 + [low]*2, [1, -F(1,64), -1, 1, -F(1,64)])
    check(kernel, 'oscillatory', [.001, .015, .04, .002, .05, .003],
          [.008]*3+[.049]*2+[.0011], [F(-1,3), F(1,17), tie, -1, -tie, F(2)**-700])
    check(kernel, 'subnormal', [2.**-10], [2.**-10*(1+2.**-50)]*12,
          [2*tie*F(2)**-700])
    check(kernel, 'zero', [low]*3, [low*64]*2, [0]*3)
    for H, P in (([0.0], [low]), ([low], [float('nan')]), ([low], [inf]),
                 ([low], [nextafter(64*low,inf)]), ([], [low]), ([low]*257, [low])):
        try:
            defect(H, P)
        except ValueError:
            continue
        raise AssertionError("invalid domain accepted")
    print('worst envelope', defect([low]*256, [64*low]*512))
