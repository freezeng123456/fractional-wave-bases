"""Public menu, independent sampled diagnostics only. No matrix or history data."""
import json
import numpy as np
import slabs85 as s
from ellipse84 import decode


def validate(d, levels, bits=4):
    N, scale, R, p = d['N'],d['scale'],d['R'],decode(d)
    cut = s.cuts(N,scale,p,R,levels=levels,bits=bits)
    assert cut.stops.shape==(1<<bits,len(levels))
    assert np.all(cut.stops[:,-1]==N)
    z = R*np.exp(1j*np.linspace(0,np.pi,1025))
    xi = 1280-384*(z+1/z)
    u = (z-1)/(z+1)
    ob = (1+p[0]*u)/(1-p[0]*u)
    co = (1+p[0].conjugate()*u)/(1-p[0].conjugate()*u)
    G = np.log(np.abs(ob*co))
    major = 384*(R+1/R)
    pre = 4*major*np.sqrt(2*scale)*N/(64*np.sqrt(1280-major)*(1-R**-2))
    alpha = np.linspace(0,1,8*(1<<bits)+1)
    om = (scale*xi[None,:])**(.5*alpha[:,None])
    # Both Cayley eigenvalues are reciprocal.
    g = np.abs(np.log(np.abs((64+1j*om)/(64-1j*om))))
    worst = -np.inf
    for j,stops in enumerate(cut.stops):
        for length,n in zip(cut.sizes,stops):
            if n==0:continue
            q = np.max((n-1)*g[j*8:j*8+9,:] - np.log(R) - length*G)
            worst = max(worst, q)
    ratio = float(np.exp(worst)*pre/cut.bound)
    assert ratio<1
    return dict(N=N,scale=scale,bits=bits,pairs=cut.sizes.tolist(),stops=cut.stops.tolist(),
                sampled_ratio=ratio,full=cut.full_bound,bound=cut.bound)


if __name__=='__main__':
    menu = [json.loads(row) for row in (s.ROOT/'results/menu.jsonl').read_text().splitlines()]
    for d in menu:
        if d['kind']!='pair':continue
        for levels in ((.25,.5,.75,1.),(.36,.55,.75,1.)):
            print(json.dumps(validate(d,levels)))
    d = next(r for r in menu if r['kind']=='pair' and r['scale']==1 and r['N']==1024)
    p = decode(d)
    for b in (0,6):
        print(json.dumps(validate(d,(.991,.999,1.),bits=b)))
    options = dict(N=1024,scale=1,p=p,R=d['R'])
    for label,update in [
        ('short',dict(p=p[:3])),
        ('mixed',dict(p=np.r_[p[:-1],p[-1]+.01])),
        ('badband',dict(scale=2)),('zerostep',dict(N=0)),
        ('nan',dict(R=float('nan'))),('unordered',dict(levels=(.5,.4,1.))),
        ('missingfull',dict(levels=(.5,.75))),('badbudget',dict(budget=1.1e-6))]:
        try:s.cuts(**dict(options,**update))
        except ArithmeticError:print(json.dumps(dict(refused=label)))
        else:raise AssertionError(label)
