"""Per-prefix validation against an independent verified time-domain oracle."""
from bench84 import *
import dense84
from math import inf
import gc

def differential(u,v,x,y,alpha,scale,anchor):
    # Physical fields w.r.t. the directly verified anchor x,y.
    require(all(np.all(np.isfinite(z)) and np.max(np.abs(z))<2.**220 for z in (u,v,x,y)),'range')
    with precision(160):
        order=arb(int(alpha.numerator))/int(alpha.denominator)
        L=float(arb(scale*512)**order)*(1.-1.e-10)
        H=float(arb(scale*2048)**order)*(1.+1.e-10)
        require(arb(L)<arb(scale*512)**order and arb(H)>arb(scale*2048)**order,'powers')
    def norm2(z):
        return np.cumsum((z.real*z.real+z.imag*z.imag).sum(axis=0))
    e,f=norm2(u-x),norm2(v-y)
    c,d=norm2(x),norm2(y)
    nominal=np.sqrt(L*c+d)
    upper=np.sqrt(H*c+d)
    lo=np.sqrt(L*e+f)
    hi=np.sqrt(H*e+f)
    zero=np.maximum.reduce([np.maximum.accumulate(np.any(z!=0.,axis=0)) for z in (x,y)])==0
    require(np.all(u[:,zero]==0.) and np.all(v[:,zero]==0.) and np.all(anchor[zero]==0.),'zero-prefix')
    require(np.all(nominal[~zero]>=2.**-210),'resolve prefix')
    low,high=np.zeros_like(e),np.zeros_like(e)
    a=anchor[~zero]
    require(np.all((a>=0.)&(a<1.e-4)),'anchor')
    low[~zero]=np.maximum(0.,lo[~zero]/upper[~zero]*(1-a)*.999999-a*1.000001-2.**-255)
    high[~zero]=(hi[~zero]/nominal[~zero]*(1+a)+a)*1.000001+2.**-255
    return np.column_stack((low,high))

def read(i):
    return {m:[json.loads(label(i,m,r).read_text()) for r in range(REPS)] for m in MODES}

def candidates(rr):
    targets={}
    for m in MODES:
        for r in rr[m]:
            for z in r['rows']:
                k=(z['j'],z['sha'])
                if k not in targets:targets[k]=dict(bound=r['bound'],methods=set(),count=0)
                a=targets[k]
                a['methods'].add(m)
                a['bound']=min(a['bound'],r['bound'])
                a['count']+=1
    return targets

def loadarray(sha):
    with np.load(RES/(sha+'.npz'),allow_pickle=False) as z:
        a,b=z['u'],z['v']
    require(digest(a,b)==sha,'output integrity')
    return a,b

def audit(i,bits):
    verify()
    d=data(i)
    mat=d.A*d.scale
    oracle=dense84.Oracle(mat,d.B,d.h,bits=bits)
    print('oracle',i,bits,oracle.setup_seconds,float(oracle.rho),float(oracle.delta),flush=True)
    req=candidates(read(i))
    path=RES.parent/f'audit{i}.jsonl'
    previous={}
    if path.exists():
        for line in path.read_text().splitlines():
            row=json.loads(line)
            previous[(row['j'],row['sha'])]=row
    for j,alpha in enumerate(ORDERS):
        batch=[k for k in req if k[0]==j]
        if not batch:continue
        anchor=min(batch,key=lambda k:MODES.index(next(m for m in MODES if m in req[k]['methods'])))
        x,y=loadarray(anchor[1])
        for k in [anchor]+[key for key in batch if key!=anchor]:
            a=req[k]
            if k in previous:
                if k==anchor:upper=np.array(previous[k]['high'])
                continue
            start=wall()
            u,v=(x,y) if k==anchor else loadarray(k[1])
            direct=k==anchor
            if not direct:
                try:
                    interval=differential(u,v,x,y,alpha,d.scale,upper)
                    if not np.all(interval[:,1]<a['bound']):direct=True
                except ArithmeticError:direct=True
            if direct:
                oracle.check(alpha,d.c[j],u,v)
                interval=oracle.last_interval
            if k==anchor:upper=interval[:,1].copy()
            low,high=interval.T
            passed=bool(np.all(np.isfinite(interval)) and np.all(low>=0.)
                        and np.all(low<=high) and np.all(high<=a['bound']))
            out=dict(j=j,sha=k[1],bits=bits,direct=direct,anchor=anchor[1],
                     arm=sorted(a['methods']),count=a['count'],bound=a['bound'],
                     low=low.tolist(),high=high.tolist(),passed=passed,wall_ns=wall()-start)
            with path.open('a') as stream:print(json.dumps(out),file=stream)
            print('prefixes',i,j,out['arm'],direct,passed,len(low),float(max(low)),float(max(high)),
                  out['wall_ns']*1.e-9,flush=True)
            del u,v
        oracle.clear_cache()
        del x,y
        gc.collect()

if __name__=='__main__':
    for i in range(2):
        try:audit(i,192)
        except ArithmeticError:
            traceback.print_exc()
            audit(i,320)

