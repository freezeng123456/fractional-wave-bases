"""Check all field digests, verified dyadic spectrum, independently centered Arb histories."""
from bench89 import *
from audit84 import dense84,differential

def runs():
    return {arm:[json.loads(file(arm,r).read_text()) for r in range(REPS)] for arm in ARMS}
def case(v,s):
    return next((x for x in v['cases'] if x['s']==s),dict(status='absent',rows=[]))
def complete(v,s):
    return case(v,s)['status']=='ok' and len(case(v,s)['rows'])==3*CYCLES

def checked_ratio(y,x,alpha,anchor):
    # Two separate transitions between weighted and unweighted norm.
    g=differential(y.u,y.v,x.u,x.v,alpha,S,16.*anchor)
    return np.column_stack((np.zeros_like(anchor),16.*g[:,1]))

def plan_for(d,arm):
    m=int(arm[-1])
    pool=new_pool(m)
    prepare(arm[:-1])
    p=fit(d.A,d.B,d.h,d.alpha,arm[:-1],pool,m)
    return p,pool

def audit(s,bits):
    verify()
    d=data(s)
    allruns=runs()
    require(min(d.h)>=2.**-14 and max(d.h)<=1/64,'time weight')
    dest=HERE/'results'/f'audit{s}.jsonl'
    known={}
    if dest.exists():
        for line in dest.read_text().splitlines():
            r=json.loads(line)
            if r['ok']:known[r['j'],r['sha']]=r
    t=wall()
    oracle=dense84.Oracle(d.A*S,d.B,d.h,bits=bits)
    print('oracle',s,bits,(wall()-t)/1.e9,float(oracle.rho),float(oracle.delta),flush=True)
    anchors={}
    for arm in ARMS:
        if not apply(arm,s):continue
        successes=[row for r in allruns[arm] for row in case(r,s)['rows'] if row['ok']]
        if not successes:
            print('all refused',s,arm,flush=True)
            continue
        p,pool=plan_for(d,arm)
        try:
            for j,C in enumerate(d.C):
                measured=[row for row in successes if row['j']==j]
                if not measured:continue
                y=p.evaluate(C)
                key=digest(y.u,y.v)
                require(all(x['sha']==key and x['bound']==y.bound for x in measured),
                          ('unreproduced',arm,s,j))
                direct=j not in anchors
                if (j,key) in known:
                    row=known[j,key]
                    if direct:anchors[j]=y,key,np.array(row['high'])
                    require(max(row['high'])<=y.bound,'different bound')
                    continue
                t=wall()
                base=key
                if not direct:
                    x,base,anchor=anchors[j]
                    try:
                        r=checked_ratio(y,x,d.alpha,anchor)
                        if not np.all(r[:,1]<=y.bound):direct=True
                    except ArithmeticError:direct=True
                if direct:
                    oracle.check(d.alpha,C,y.u,y.v)
                    r=oracle.last_interval
                    oracle.clear_cache()
                lo,hi=r.T
                ok=bool(np.all(np.isfinite(r)) and np.all(lo>=0.) and np.all(lo<=hi) and np.all(hi<=y.bound))
                row=dict(s=s,j=j,sha=key,base=base,bits=bits,arm=arm,bound=y.bound,
                         direct=direct,ok=ok,low=lo.tolist(),high=hi.tolist(),wall=wall()-t)
                with dest.open('a') as f:print(json.dumps(row),file=f)
                print(s,j,arm,direct,ok,max(hi),row['wall']/1.e9,flush=True)
                require(ok,'unverified field')
                if j not in anchors:anchors[j]=y,key,hi.copy()
                known[j,key]=row
        finally:
            if hasattr(p,'close'):p.close()
            if pool:pool.shutdown()
            del p,pool
            gc.collect()
    require(len(anchors)==3,'incomplete anchor')
    with (HERE/'results'/f'replay{s}.json').open('x') as f:
        print(json.dumps(dict(s=s,keys=len(known),bits=bits,ok=True)),file=f)
if __name__=='__main__':
    start=wall()
    for s in range(len(SCENARIOS)):
        if (HERE/'results'/f'replay{s}.json').exists():continue
        try:audit(s,192)
        except ArithmeticError:
            traceback.print_exc()
            audit(s,320)
    print('postcheck seconds',(wall()-start)*1.e-9,flush=True)
