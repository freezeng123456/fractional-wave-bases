"""Independent interval replay of the four saved witnesses. No optimizer or BLAS."""
from pathlib import Path
from fractions import Fraction
import json
import sys
import hashlib
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "work/cycle63/deps"))
from flint import arb as R, ctx

def insist(truth):
    if not truth:
        raise ArithmeticError('Inconclusive interval comparison')

def cases():
    # Include both exact schedules and the local binary64 schedules.
    h = [(R(3)/5000 * (R(50).log()*j/95).exp()).union(R(float(q)))
         for j,q in enumerate(np.geomspace(.0006,.03,96))]
    c = [(R(1)/64)]
    return dict(broad=(17, 2**28, h), single=(17, 2**28, c),
                narrow=(338,1196,[(R(1)/52).union(R(1./52))]), matched=(512,2048,c))

def kernel(x):
    return 2*x/(1+x*x)

def replay(row, L,H,h):
    a,b = R(L).log()/2, R(H).log()/2
    P = (b-a).exp()
    def average(y):
        e = y.exp()
        return sum(kernel(t*e) for t in h) / len(h)
    # Sample running maxima at step 10/8192, with exact endpoint per call.
    count = 8192
    h_y = R(10)/count
    ymax = R(0)
    table = []
    for j in range(count+1):
        y = 1 + j*h_y
        ymax = ymax.max(y*average(y))
        table.append(ymax)
    overhead = (h_y*h_y/4).exp()
    def sample(x):
        j = int(float((x-1)/h_y))
        insist(0<=j<count and 1+j*h_y <= x and x<1+(j+1)*h_y)
        return average(x).max(table[j]/x)
    def f(t):
        z = t*t
        x = ((L+H*z)/(1+z)).log()/2
        return (H-L)*z/((L+H*z)*(1+z))*sample(x)
    # Volume trapezoidal bound from semiconvexity and one-sided slopes.
    n = 4096
    dx = (b-a)/n
    T = dx*((sample(a)+sample(b))/2 + sum(sample(a+i*dx) for i in range(1,n)))
    err = (b-a+2)*dx*dx/8
    vlo,vhi = (T-err)/R.pi(), (T*overhead+err)/R.pi()
    insist(R(row['V'][0]) < vlo and vhi < R(row['V'][1]))
    p,w,t,d = [list(map(R, row[key])) for key in ('p','w','td','dual')]
    insist(len(p)==len(w)>0 and len(t)==len(d)>0)
    insist(all(1<=q<=P for q in p) and all(q>0 for q in w+t+d))
    # Independently rescale each witness by the worst interval grid bound.
    u = R(0)
    v = R(0)
    dz = (b-a+1)/count
    dp = (b-a)/count
    for i in range(count+1):
        x = (a-b-R(1)/2+dz*i).exp()
        u = u.max(f(x)/sum(q*kernel(x*r) for r,q in zip(p,w)))
        y = (dp*i).exp()
        v = v.max(sum(q*kernel(y*r) for r,q in zip(t,d)))
    u *= overhead*(9*dz*dz/16).exp()
    v *= (dp*dp/8).exp()
    value = sum(q*f(r) for r,q in zip(t,d))
    insist(R(row['lower'])<value and sum(w)<=R(row['upper']))
    lo = value/v
    hi = sum(w)*u
    insist(u<1 and v<1)
    insist(R(row['lower'])<lo<=hi<R(row['upper']))
    insist(lo-vhi>R(row['strict']))
    excess = sum(map(Fraction,row['w']))-Fraction(row['upper'])
    print(row['name'], 'exact excess',excess)
    print('  V',vlo.str(16),vhi.str(16))
    print('  Q',lo.str(16),hi.str(16))
    print('  primal and dual scale',u.str(14),v.str(14),flush=True)

if __name__ == '__main__':
    ctx.prec = 128
    data = (ROOT/'outputs/WaveOrder/results/leading.jsonl').read_bytes()
    print('witness hash',hashlib.sha256(data).hexdigest())
    todo=cases()
    for line in data.splitlines():
        row=json.loads(line)
        replay(row,*todo.pop(row['name']))
    insist(not todo)
