"""Independent per-prefix verification and crossover calculations."""
from bench82 import *
from statistics import median,mean
from math import inf,ceil,floor
import ref82
sys.path.insert(0,str(LAB/'dense'))
import dense82

def records(i):
    return {m:[json.loads((RES/f'{i}_{m}_{r}.json').read_text()) for r in range(REPS)]
            for m in modes(i)}


def reference(i,d,bits):
    if i==0:return ref82.Oracle(d.w0,d.w1,d.B,d.h,bits=bits)
    return dense82.Oracle(d.A,d.B,d.h,bits=bits)


def audit(i,rr,d):
    path=RES.parent/f'audit{i}.jsonl'
    known={}
    if path.exists():
        for line in path.read_text().splitlines():
            a=json.loads(line)
            known[(a['j'],a['sha'])]=a
    verified=[]
    valid=[]
    audit=None
    requests={}
    for arm,launches in rr.items():
        for r in launches:
            for z in r.get('rows',[]):
                if not z['ok']:continue
                key=z['j'],z['sha']
                requests[key]=min(requests.get(key,inf),z['bound'])
    for j,sha in sorted(requests):
        if (j,sha) in known:continue
        with np.load(RES/(sha+'.npz'),allow_pickle=False) as z:u,v=z['u'],z['v']
        require(signature(u,v)==sha,'field digest')
        t=clock()
        last=''
        for bits in (192,320):
            try:
                if bits==192:
                    if audit is None:audit=reference(i,d,bits)
                    checker=audit
                else:checker=reference(i,d,bits)
                a=checker.check(ORDERS[j],d.queries[j],u,v)
                ends=checker.last_interval.copy()
                if np.max(a)<=requests[j,sha]:break
            except ArithmeticError as error:
                last=str(error)
                ends=np.column_stack((np.zeros(len(d.h)),np.full(len(d.h),inf)))
        line=dict(j=j,sha=sha,bits=bits,lo=ends[:,0].tolist(),hi=ends[:,1].tolist(),
                  ns=clock()-t,warning=last)
        with path.open('a') as f:f.write(json.dumps(line)+'\n')
        known[j,sha]=line
        print('field',i,j,bits,max(line['hi']),requests[j,sha],line['ns']*1.e-6,flush=True)
    for arm,launches in rr.items():
        checks=[]
        good=all(r['status']=='ok' for r in launches)
        for r in launches:
            for z in r.get('rows',[]):
                j,sha=z['j'],z['sha']
                if not z['ok']:
                    good=False
                    continue
                a=known[(j,sha)]
                b=z['bound']
                high=max(a['hi'])
                ok=sum(y<=b for y in a['hi'])
                if ok!=len(d.h) or b>1.e-6:good=False
                checks.append(dict(i=i,j=j,mode=arm,rep=r['rep'],sha=sha,bound=b,
                     passed=ok,count=len(d.h),worst=high,ratio=high/b if b else 0.))
        if good and len(checks)==(len(ORDERS) if arm in GENERAL else 1)*REPS:valid.append(arm)
        verified+=checks
        print('audit',i,arm,arm in valid,sum(a['passed'] for a in checks),
              sum(a['count'] for a in checks),max([a['worst'] for a in checks] or [None]),
              max([a['ratio'] for a in checks] or [None]),'unique',len(known),flush=True)
    write(RES.parent/f'audited{i}.json',verified)
    return valid


def costs(r):
    s=r['stats']
    o=s.get('orbit',s.get('spatial',s))
    q=r['rows']
    def avg(k):return mean(z['stats'].get(k,0.) for z in q)
    return dict(setup=(r['setup']+r['release'])*1.e-6,
           mix=mean([mean(z['ns']) for z in q])*1.e-6 if r['mode'] in GENERAL else 0.,
           one=mean([mean(z['ns']) for z in q if z['j']==2])*1.e-6,
           peak=r['peak'],stored=s['retained_bytes']/2.**20,
           bound=max((z['bound'] or 0.) for z in q),sf=o.get('nfactor',0),ss=o.get('nsolve',0),
           corrections=o.get('ncorrect',0),qf=avg('nfactor'),qs=avg('nsolve'),
           qc=avg('ncorrect'),retries=avg('nretry'),remarch=avg('nremarch'),
           checks=avg('cert_ns')*1.e-6,product=avg('assembly_ns')*1.e-6,
           frequency=avg('frequency_ns')*1.e-6,modal=avg('temporal_ns')*1.e-6,
           sites=s.get('sites_ns',0)*1.e-6,contour=s.get('contour_ns',0)*1.e-6,
           spatial=s.get('spatial_ns',0)*1.e-6,cert=o.get('cert_ns',0)*1.e-6,
           compile_wall=r['compile_wall'])


def interval(a,rivals,work):
    if not rivals:return 'n/a'
    lo,hi=1,inf
    for b in rivals:
        g=b[work]-a[work]
        gap=a['setup']-b['setup']
        if g>0:lo=max(lo,floor(gap/g)+1)
        elif g<0:hi=min(hi,ceil(gap/g)-1)
        elif gap>=0:return 'never'
    return (lo,'inf' if hi==inf else hi) if lo<=hi else 'never'


def summarize(i,rr,valid):
    tables={}
    for arm,launches in rr.items():
        print('status',i,arm,[r['status'] for r in launches])
        if arm not in valid:
            print('invalid',i,arm,[(q.get('setup'),q.get('full'),q.get('reason')) for q in launches])
            continue
        rows=[costs(r) for r in launches]
        med={k:median(x[k] for x in rows) for k in rows[0]}
        tables[arm]=[med]+rows
        print('time',i,arm,' '.join('%s=%.7g'%(k,v) for k,v in med.items()))
    win={}
    for arm in ['fraction','uniform','tensor','dense']:
        if arm not in valid:continue
        win[arm]={}
        for work,family in [('mix',GENERAL),('mix',('dense',)),('one',FIXED),('one',FIXED+GENERAL)]:
            if arm in FIXED and work=='mix':continue
            rivals=[b for b in family if b in valid and b!=arm]
            if not rivals:continue
            limits=[interval(q,[tables[b][j] for b in rivals],work) for j,q in enumerate(tables[arm])]
            win[arm][work+'-'+('/'.join(rivals))]=limits
            print('win',i,arm,work,rivals,limits)
    write(RES.parent/f'cost{i}.json',dict(times=tables,wins=win))


if __name__=='__main__':
    verify()
    for i in range(2):
        rr=records(i)
        valid=audit(i,rr,data(i))
        summarize(i,rr,valid)

