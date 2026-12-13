"""Replay signed physical fields and verify every distinct prefix."""
from bench85 import *
from audit84 import differential,dense84
import gc

def read():
    return {m:[json.loads(filename(m,r).read_text()) for r in range(REPS)] for m in MODES}

def audit(bits):
    verify()
    runs=read()
    d=data()
    arms={m:construct(d,m) for m in MODES if all(v['status']=='ok' for v in runs[m])}
    require(arms,'no successful method')
    start=wall()
    oracle=dense84.Oracle(d.A*d.scale,d.B,d.h,bits=bits)
    print('oracle',bits,(wall()-start)*1.e-9,float(oracle.rho),float(oracle.delta),flush=True)
    path=HERE/'results'/'audit.jsonl'
    known={}
    if path.exists():
        for line in path.read_text().splitlines():
            row=json.loads(line)
            known[row['i'],row['j'],row['sha']]=row
    for i,alpha in enumerate(ORDERS):
        for j,c in enumerate(d.c):
            keys={}
            for m,z in arms.items():
                rows=[r for v in runs[m] for r in v['rows'] if r['i']==i and r['j']==j]
                out=evaluate(z,i,c)
                h=digest(out.u,out.v)
                require(len(rows)==REPS*CYCLES and all(r['sha']==h for r in rows),'unreproduced field')
                if h not in keys:keys[h]=NS(modes=[],out=out,bound=1.e-6,compares=0)
                a=keys[h]
                a.modes.append(m)
                a.bound=min(a.bound,min(r['bound'] for r in rows))
                a.compares+=len(rows)
            base=next(iter(keys))
            x=keys[base].out
            for h,a in keys.items():
                if (i,j,h) in known:
                    if h==base:upper=np.array(known[i,j,h]['high'])
                    continue
                t0=wall()
                direct=h==base
                y=a.out
                if not direct:
                    try:
                        interval=differential(y.u,y.v,x.u,x.v,alpha,SCALE,upper)
                        if not np.all(interval[:,1]<=a.bound):direct=True
                    except ArithmeticError:direct=True
                if direct:
                    oracle.check(alpha,c,y.u,y.v)
                    interval=oracle.last_interval
                low,high=interval.T
                if h==base:upper=high.copy()
                passed=bool(np.all(np.isfinite(interval)) and np.all(low>=0.) and
                            np.all(low<=high) and np.all(high<=a.bound))
                r=dict(i=i,j=j,sha=h,bits=bits,direct=direct,anchor=base,arms=a.modes,
                       bound=a.bound,count=a.compares,low=low.tolist(),high=high.tolist(),
                       passed=passed,wall_ns=wall()-t0)
                with path.open('a') as stream:print(json.dumps(r),file=stream)
                print(i,j,a.modes,direct,passed,max(high),r['wall_ns']*1.e-9,flush=True)
            oracle.clear_cache()
            gc.collect()

if __name__=='__main__':
    try:audit(192)
    except ArithmeticError:
        traceback.print_exc()
        audit(320)

