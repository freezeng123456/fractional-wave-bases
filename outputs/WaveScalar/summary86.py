from audit86 import *
from statistics import mean,median
from summary84 import cross

def select(z,i=None,j=None):
    return [w for w in z['rows'] if (i is None or w['i']==i) and (j is None or w['j']==j)]

def info(r):
    z=r[0]
    calls=[]
    for i in range(2):
        for j in range(4):
            row=select(z,i,j)[0]
            stats=row['stats']
            def value(k):
                return median(mean(a[k] for a in select(v,i,j)) for v in r)*1.e-6
            calls.append(dict(i=i,j=j,cpu=value('cpu'),wall=value('wall'),bound=row['bound'],
                          fallback=stats.get('fallback',False),calls=stats.get('calls',0),
                          real=stats.get('real_calls',0),stops=stats.get('steps'),
                          work=stats.get('work',189*1024),modal=stats.get('modal_work',189*1024),
                          extra=stats.get('extra'),blocks=stats.get('blocks')))
    return dict(n=z['n'],bounds=max(v['bound'] for w in r for v in w['rows']),
             bytes=z['stats']['bytes'],peak=median(w['peak_rss'] for w in r),
             preparation_ms=median(w['compile_wall'] for w in r)*1.e-6,
             bases_ms=median(w['stats']['base_ns'] for w in r)*1.e-6,
             banks_ms=median(w['stats']['bank_ns'] for w in r)*1.e-6,
             per_bank_ms=[median(w['stats']['bank'][a]['total_ns'] for w in r)*1.e-6
                       for a in range(len(z['stats']['bank']))],calls=calls)

def cost(runs):
    stats={}
    for m,r in runs.items():
        if not all(z['status']=='ok' and len(z['rows'])==8*CYCLES for z in r):
            print('failure',m);continue
        a=stats[m]=info(r)
        print('arm',m,'n',a['n'],'peak/retain',round(a['peak']/2**20,1),round(a['bytes']/2**20,1),
              'base/banks',round(a['bases_ms'],1),list(map(round,a['per_bank_ms'])),
              'bound',a['bounds'])
        for i in range(2):
            c=a['calls'][4*i:4*(i+1)]
            print('mix',m,i, 'steps',c[0]['stops'], 'cpu',[round(x['cpu'],1) for x in c],
                  'calls',[('FB' if x['fallback'] else x['calls']) for x in c])
    result=dict(stats=stats)
    for key,extra in [('cpu',False),('wall',False),('wall',True)]:
        for i in [None,0,1]:
            name=key+('_compiled' if extra else '')+'_'+('all' if i is None else str(i))
            def line(z):
                return [(z['setup_'+key]+(z['compile_wall'] if extra else 0))*1.e-6,
                        mean(v[key] for v in select(z,i))*1.e-6]
            lines={m:np.array([line(z) for z in runs[m]]) for m in stats}
            rates={m:np.median(v,axis=0) for m,v in lines.items()}
            wins={}
            for a,b in [('scalar','slab'),('one','cache'),('one','scalar'),('scan','one'),('scan','cache'),('cache','scalar')]:
                if a in stats and b in stats:
                    wins[a+'_'+b]=[cross(rates[a],rates[b]),[cross(x,y) for x,y in zip(lines[a],lines[b])]]
            result[name]=dict(lines={m:v.tolist() for m,v in lines.items()},
                            medians={m:v.tolist() for m,v in rates.items()},wins=wins)
            if i is None or key=='cpu':
                print(name,[(m,*map(lambda x:round(x,1),v)) for m,v in rates.items()],wins)
    return result

def verified(out,runs):
    path=HERE/'results'/'audit.jsonl'
    if not path.exists():return
    a=[json.loads(x) for x in path.read_text().splitlines()]
    expected={(s['i'],s['j'],s['sha']) for r in runs.values() for z in r for s in z['rows']}
    found={(s['i'],s['j'],s['sha']) for s in a}
    passed=found==expected and len(a)==len(found) and all(s['passed'] for s in a)
    if not a:return
    val=dict(passed=passed,direct=sum(s['direct'] for s in a),distinct=len(found)*N,
          comparisons=sum(s['count'] for s in a)*N,maxfrac=max(max(s['high'])/s['bound'] for s in a),
          upper={m:max((max(s['high']) for s in a if m in s['arms']),default=None) for m in MODES})
    print('verification',val)
    out['audit']=val

if __name__=='__main__':
    verify()
    runs=read()
    out=cost(runs)
    verified(out,runs)
    (HERE/'results'/'cost.json').write_text(json.dumps(out,default=serialize,indent=2))

