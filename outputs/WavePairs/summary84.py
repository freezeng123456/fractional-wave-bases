"""Costs after launch. All times in ms. Strict inequalities for crossover."""
from audit84 import *
from statistics import median,mean

def line(z,which,extra):
    a=z['setup_'+which]*1.e-6
    if extra=='compile':a+=z['compile_wall']*1.e-6
    if extra=='design':a+=z['proposal_s']*1.e3
    return np.array([a,mean(x[which] for x in z['rows'])*1.e-6])

def cross(a,b):
    # range of positive integers for which a is strictly cheaper
    d=a[0]-b[0]
    f=b[1]-a[1]
    if f==0:return [1,None] if d<0 else None
    if f>0:return [max(1,int(np.floor(d/f))+1),None]
    last=int(np.ceil(d/f))-1
    return [1,last] if last>=1 else None

def summarize(i):
    runs=read(i)
    features={}
    for m,rr in runs.items():
        valid=[v for v in rr if v['status']=='ok' and len(v['rows'])==4*CYCLES]
        if len(valid)!=REPS:
            print(i,'fail',m,len(rr)-len(valid))
            continue
        v=valid[0]
        info=dict(K=v['K'],bound=max(x['bound'] for x in valid),
            peak=median(x['peak_rss'] for x in valid)/2**20,
            retained=v['stats']['retained_bytes']/2**20,
            fast=[w['fast'] for w in valid],width=v['width'],
            factor=v['stats']['orbit'].get('factor_bytes',0)/2**20,
            nfactor=v['stats']['orbit']['nfactor'],nsolve=v['stats']['orbit']['nsolve'],
            ncorrect=v['stats']['orbit']['ncorrect'],proposal=v['proposal_s']*1000,
            compile=median(x['compile_wall'] for x in valid)*1.e-6,
            setup={k:median(z['stats'][k] for z in valid)*1.e-6
                   for k in v['stats'] if k.endswith('_ns')},
            query={k:median(mean(w['stats'][k] for w in z['rows']) for z in valid)*1.e-6
                   for k in v['rows'][0]['stats'] if k.endswith('_ns')})
        features[m]=info
        print('arm',i,m,'n',v['n'],'k',info['K'],'setup CPU %.1f mean query %.1f incl assembly %.1f'%(
            info['setup']['total_ns'],info['query']['total_ns'],info['query']['assembly_ns']),
            'bound %.3g MB %.2f %.2f'% (info['bound'],info['retained'],info['peak']))
    out=dict(info=features)
    for mode,extra in [('cpu','warm'),('wall','warm'),('wall','compile'),('cpu','design')]:
        name=mode+'_'+extra
        lines={m:np.array([line(z,mode,extra) for z in runs[m]]) for m in features}
        rates={m:np.median(L,axis=0) for m,L in lines.items()}
        wins={}
        for m in features:
            for n in features:
                if m==n:continue
                x= cross(rates[m],rates[n])
                y=[cross(a,b) for a,b in zip(lines[m],lines[n])]
                wins[m+'_'+n]=[x,y]
                if m=='pair':print(i,name,m,n,x,y)
        out[name]=dict(lines={m:l.tolist() for m,l in lines.items()},
                       rates={m:l.tolist() for m,l in rates.items()},wins=wins)
    path=RES.parent/f'audit{i}.jsonl'
    if path.exists():
        r=[json.loads(line) for line in path.read_text().splitlines()]
        total=candidates(runs)
        passed=all(x['passed'] for x in r) and set((x['j'],x['sha']) for x in r)==set(total)
        if r:
            out['verified']=dict(passed=passed,n=len(r),unique=sum(len(x['low']) for x in r),
                             comparisons=sum(len(x['low'])*x['count'] for x in r),
                             direct=sum(x['direct'] for x in r),
                             maxfrac=max(max(x['high'])/x['bound'] for x in r),
                             upper={m:max((max(x['high']) for x in r if m in x['arm']),default=None) for m in features})
            print('verified',i,out['verified'])
    (RES.parent/f'cost{i}.json').write_text(json.dumps(out,default=serialize,indent=2))

if __name__=='__main__':
    verify()
    for i in range(2):summarize(i)

