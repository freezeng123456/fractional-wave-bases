"""Small development checks, no PDE workloads or external dependencies."""
from fractions import Fraction as Q
from itertools import combinations
from math import sqrt
import random
from reset import plan,encode,decode


def gram(h,w):
    n = len(h)
    U = [Q(0)]*n
    E = [[Q(0)]*n for _ in range(n)]
    for i,t in enumerate(h):
        U[i] += t
        if i > 0:
            U[i-1] += t
        E[i][i] += 2*t
        for j in range(i+1):
            for k in range(i+1):
                E[j][k] += 2*t*w*w*U[j]*U[k]
        yield [row[:i+1] for row in E[:i+1]]


def psd(M):
    while M:
        p = M[-1][-1]
        if p < 0 or (p == 0 and any(M[-1])):
            return False
        if p == 0:
            M = [r[:-1] for r in M[:-1]]
        else:
            M = [[x-r[-1]*y/p for x,y in zip(r[:-1],M[-1])] for r in M[:-1]]
    return True


def required(h,a,b,D):
    """Every bad (i,t) forces a coordinate in (i,t]. Dense Schur using v variables."""
    Ga,Gb = list(gram(h,a)),list(gram(h,b))
    bad = []
    for t,M in enumerate(Gb,1):
        for i in range(t,0,-1):
            if not psd([[D*x-y for x,y in zip(r,s)] for r,s in zip(Ga[i-1],M)]):
                bad.append(set(range(i+1,t+1)))
            p = M[-1][-1]
            M = [[x-r[-1]*y/p for x,y in zip(r[:-1],M[-1])] for r in M[:-1]]
    return bad


def subsets(n):
    return [set(s) for k in range(n) for s in combinations(range(2,n+1),k)]


def check(h,a,b,D):
    h = tuple(map(Q,h))
    a,b,D = map(Q,(a,b,D))
    choices = subsets(len(h))
    bad = required(h,a,b,D)
    valid = [s for s in choices if all(s & w for w in bad)]
    for S in choices:
        best = next((s for s in valid if s <= S),None)
        result = plan(h,a,b,D,S)
        assert (result is None) == (best is None), (h,a,b,D,S,result,best)
        if best is None:
            continue
        assert len(result.rows) == len(best)
        assert set(result.rows) in valid and set(result.rows) <= S
        used = set()
        for q,(l,r) in zip(result.rows,result.witnesses):
            W = set(range(l,r+1))
            assert W in bad and min(W & S) == q and not (used & W)
            used.update(W & S)
    return len(choices)


def numeric(h,a,b,D,rng):
    result = plan(h,a,b,D)
    if result is None:
        return 0.
    v = [complex(rng.uniform(-1,1),rng.uniform(-1,1)) for _ in h]
    h = list(map(float,h))
    u = []
    for j,t in enumerate(h):
        u.append((u[-1] if j else 0.) + t*(v[j]+(v[j-1] if j else 0.)))
    code = list(encode(h,b,result,v,u))
    decoded = list(decode(h,b,result,code))
    Y=Ea=Eb=err=0.
    for t,w,z,(y,r),(V,U,state) in zip(h,v,u,code,decoded):
        Ea += 2*t*(abs(w)**2+(float(a)*abs(z))**2)
        Eb += 2*t*(abs(w)**2+(float(b)*abs(z))**2)
        Y += abs(y)**2 + abs(r or 0.)**2
        err = max(err,abs(V-sqrt(2*t)*w)/sqrt(Eb),abs(U-float(b)*sqrt(2*t)*z)/sqrt(Eb),
                  abs(Y-Eb-abs(state)**2)/Y)
        assert Eb <= Y*(1+1.e-12) and Y <= float(D)*Ea*(1+1.e-12)
    assert err < 1.e-12
    return err


if __name__ == '__main__':
    rng = random.Random(87)
    cases = [([1]*6,1,1,d) for d in [1,Q(3,2),2]]
    cases += [([1],1,2,Q(5,2)),([1,2,3],1,2,Q(5,2)),([Q(1,2)]*7,1,1,Q(19,10))]
    for _ in range(40):
        n = rng.randint(2,7)
        h = [Q(2)**rng.randint(-4,2) for _ in range(n)]
        b = rng.choice([1,1,2])
        D = rng.choice([Q(5,4),Q(3,2),2,3,4,5,8])
        cases.append((h,1,b,D))
    cardinality = sum(check(*case) for case in cases)
    err = max(numeric(*case,rng) for case in cases)
    print(len(cases),'small rational instances,',cardinality,'availability masks. All dense comparisons pass.')
    print('Maximum scaled field or prefix energy identity discrepancy',format(err,'.3g'))
    for h,a,b,D in [([1]*6,1,1,Q(3,2)),([1]*6,1,1,2),([Q(1,2)]*7,1,1,Q(19,10)),
                    ([Q(1,8),Q(1,2),Q(1,8),1,Q(1,4),2],1,1,Q(3,2))]:
        result = plan(h,a,b,D)
        print('Steps',list(map(float,h)), 'D',D,'rows',result.rows,'mandatory intervals',result.witnesses)
