"""Use the positive frequencies of actual/replacement to decide integer multiplicity."""
from hankel80 import *
from select80 import gauss,dense
import json


def rule(x,d):
    h=base(x)
    if len(set(x))<=d:
        p,w=np.unique(x,return_counts=True)
        return h,p,w.astype(float)
    a,w=gauss(x/h,d)
    return h,h*a,w


def word(counts,M):
    # Proportional apportionment for a proposal. Independent checks cover each actual list.
    z=counts*(M/counts.sum())
    y=z.astype(int)
    excess=M-sum(y)
    y[np.argsort(y-z,kind='stable')[:excess]]+=1
    return y


def decision(x,d,goal=2.5e-7,limit=512):
    start=tic()
    validate(x)
    require(type(d) is int and 1<=d<=8 and 1.e-12<=goal<.5,'search')
    h,p,w=rule(x,d)
    n=len(x)
    memo={}
    def attempt(m):
        if m not in memo:
            y=word(w,m)
            seq=np.repeat(p,y)
            z=certify(x,seq,h)
            memo[m]=z
        return memo[m]
    def accepted(j):return attempt(j).upper<=goal
    lo,hi=n-1,min(limit,max(n,int(w.sum())))
    jump=4
    while not accepted(hi) and hi<limit:
        lo,hi=hi,min(limit,hi+jump)
        jump*=2
    if not accepted(hi):
        return NS(admitted=False,trial=memo,total_ns=tic()-start)
    while hi-lo>1:
        mid=(hi+lo)//2
        if accepted(mid):hi=mid
        else:lo=mid
    # Near an integer tie apportionment need not be monotone in M.
    # We only claim an upper bound at this inventory, plus tested lower bounds.
    y=word(w,hi)
    return NS(admitted=True,M=hi,h=h,poles=np.repeat(p,y),shifts=p,counts=y,leading=w.sum(),
              info=attempt(hi),trial=memo,total_ns=tic()-start)


def show():
    prepare()
    for name,x in [('triple',np.tile([.5,1.,2.],32)),('mild',np.linspace(1.,2.,96)),
                  ('wide',np.geomspace(1.,32.,96)),('ramp',np.geomspace(1.,64.,192))]:
        for d in range(1,5):
            t=decision(x,d)
            if not t.admitted:
                print(json.dumps(dict(name=name,d=d,miss=max(t.trial))))
                continue
            z=dense(x,t.poles,t.h)
            report=dict(name=name,n=len(x),d=d,M=t.M,counts=t.counts.tolist(),lead=t.leading,
                     cost=t.total_ns,trial={k:vars(v) for k,v in t.trial.items()},**vars(z),**vars(t.info))
            print(json.dumps(report),flush=True)
            require(t.info.lower<=z.physical+1.e-11 and z.physical<=t.info.upper+1.e-11 and
                    t.info.forced<=z.impulse+1.e-11,'certificate')


if __name__=='__main__':show()

