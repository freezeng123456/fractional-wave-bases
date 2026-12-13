"""Tiny dense checks for the capacitated extension. No timings or PDE loads."""
from fractions import Fraction as Q
from itertools import product
from check import required
from reset import plan
from slots import slots
import random


def check(h,a,b,D,d):
    h = tuple(map(Q,h))
    a,b,D = map(Q,(a,b,D))
    n = len(h)
    bad = required(h,a,b,D)
    cases = [(0,)+c for c in product(range(d+1),repeat=n-1)]
    valid = [p for p in cases if all(sum(p[j-1] for j in w)>=d for w in bad)]
    for c in cases:
        best = min((sum(p) for p in valid if all(v<=q for v,q in zip(p,c))),default=None)
        out = slots(h,a,b,D,d,c)
        assert (best is None) == (out is None), (h,D,c,out,best)
        if out is None:
            continue
        assert out in valid and sum(out)==best and all(v<=q for v,q in zip(out,c))
        colors = [set() for _ in range(d)]
        i = 0
        for j,m in enumerate(out,1):
            for _ in range(m):
                colors[i%d].add(j)
                i += 1
        assert all(plan(h,a,b,D,R) is not None for R in colors)
    return len(cases)


if __name__ == '__main__':
    rng = random.Random(870)
    cases = [([1]*4,1,1,1,2),([1]*4,1,1,2,2),([Q(1,2)]*5,1,1,Q(19,10),3),
             ([Q(1,4)]*5,1,1,Q(3,2),2)]
    for _ in range(20):
        h = [Q(2)**rng.randint(-3,2) for _ in range(rng.randint(1,5))]
        cases.append((h,1,rng.choice([1,1,2]),rng.choice([Q(3,2),2,4,6]),2))
    count = sum(check(*c) for c in cases)
    print(len(cases),'tiny rational instances,',count,'capacity profiles. Dense integer optimum and coloring checks pass.')
    print('h=1/2, D=1.9, d=3, capacities [0,1,2,1,2,1,2], picked',
           slots([Q(1,2)]*7,1,1,Q(19,10),3,[0,1,2,1,2,1,2]))
