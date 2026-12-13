"""Verify all signed fields against independently certified wave trajectories."""
from bench87 import *
from audit84 import differential,dense84

def read():
    return {m:[json.loads(path(m,r).read_text()) for r in range(REPS)] for m in MODES}
def grid(run,s):
    return next((x for x in run['grids'] if x['grid']==s),{'status':'absent'})
def valid(rr,s):
    return all(grid(run,s)['status']=='ok' and len(grid(run,s)['rows'])==CYCLES*6 for run in rr)
def check_pair(h,alpha,y,x,anchor):
    # hmax/hmin <=256. Switch from weighted to unweighted, apply the C84
    # differential comparison and switch back. Only the upper bound is used.
    require(np.all((h>=2.**-14)&(h<=1./64)),'time weight')
    r=differential(y.u,y.v,x.u,x.v,alpha,SCALE,anchor*16.)
    return np.column_stack([np.zeros(len(h)),r[:,1]*16.])
def audit(bits):
    verify()
    runs=read()
    d=data()
    out=HERE/'results'/'audit.jsonl'
    known={}
    if out.exists():
        for line in out.read_text().splitlines():
            r=json.loads(line)
            if r['passed']:known[r['s'],r['i'],r['j'],r['sha']]=r
    for s in range(3):
        arms={m:construct(d,s,m) for m in MODES if valid(runs[m],s)}
        require(arms,'no successful mode')
        t=wall()
        oracle=dense84.Oracle(d.A*SCALE,d.B,d.h[s],bits=bits)
        print('oracle',s,bits,(wall()-t)*1.e-9,float(oracle.rho),float(oracle.delta),flush=True)
        for i,alpha in enumerate(ORDERS):
            for j,c in enumerate(d.c):
                keys={}
                for m,z in arms.items():
                    rows=[r for launch in runs[m] for r in grid(launch,s)['rows']
                          if r['i']==i and r['case']==j]
                    y=z.q[i].evaluate(c)
                    key=digest(y.u,y.v)
                    require(len(rows)==REPS*CYCLES and all(r['sha']==key and r['bound']==y.bound
                                 for r in rows),'field not reproduced')
                    if key not in keys:keys[key]=NS(modes=[],out=y,bound=TOL,count=0)
                    v=keys[key]
                    v.modes.append(m)
                    v.bound=min(v.bound,y.bound)
                    v.count+=len(rows)
                base=next(iter(keys))
                x=keys[base].out
                for key,v in keys.items():
                    t=wall()
                    if (s,i,j,key) in known:
                        if base==key:anchor=np.array(known[s,i,j,key]['high'])
                        continue
                    direct=key==base
                    y=v.out
                    if not direct:
                        try:
                            r=check_pair(d.h[s],alpha,y,x,anchor)
                            if not np.all(r[:,1]<=v.bound):direct=True
                        except ArithmeticError:direct=True
                    if direct:
                        oracle.check(alpha,c,y.u,y.v)
                        r=oracle.last_interval
                    low,high=r.T
                    if key==base:anchor=high.copy()
                    ok=bool(np.all(np.isfinite(r)) and np.all(low>=0.) and
                        np.all(low<=high) and np.all(high<=v.bound))
                    row=dict(s=s,i=i,j=j,sha=key,direct=direct,bits=bits,anchor=base,
                         modes=v.modes,count=v.count,low=low.tolist(),high=high.tolist(),
                         bound=v.bound,passed=ok,wall_ns=wall()-t)
                    with out.open('a') as f:print(json.dumps(row),file=f)
                    print(s,i,j,v.modes,direct,ok,max(high),row['wall_ns']*1.e-9,flush=True)
                    require(ok,'audit failed')
                oracle.clear_cache()
                gc.collect()
        del oracle,arms

if __name__=='__main__':
    try:audit(192)
    except ArithmeticError:
        traceback.print_exc()
        audit(320)
