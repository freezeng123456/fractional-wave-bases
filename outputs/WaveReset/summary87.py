from audit87 import *
from statistics import mean,median
from summary84 import cross

def summarize():
    rr=read()
    text={}
    for mode,runs in rr.items():
        print(mode,runs[0]['n'],'peak',round(median(r['peak'] for r in runs)*2**-20,1),'compile',round(median(r['compile_wall'] for r in runs)*1.e-6,2))
    for s in range(3):
        validm=[m for m,r in rr.items() if valid(r,s)]
        for mode in MODES:
            if mode not in validm:print('FAILED',s,mode);continue
            r=grid(rr[mode][0],s)
            info=[]
            for v in r['stats']['order']:
                k=v['attempts'][-1] if v['attempts'] else None
                info.append((v['mode'],v['fast'],v['width'],round(v['bound']*1.e6,4),
                             round(k['G'],3) if k else 0,k['codec']['nr'] if k else None))
            parts=['chart_freq_ns','temporal_ns','encode_ns','assembly_ns','decode_ns']
            cpu0=[median(mean(x['stats'].get(key,0) for x in grid(t,s)['rows']) for t in rr[mode])*1.e-6 for key in parts]
            print('grid',s,mode,'K',r['stats']['base']['K'],'MB',r['stats']['bytes']*2**-20,'plan',info,'cpu',[round(f,2) for f in cpu0])
        table={}
        for metric in ('cpu','wall','cold'):
            def line(t):
                h=grid(t,s);k='cpu' if metric=='cpu' else 'wall'
                return np.array([h['setup_'+k]+(t['compile_wall'] if metric=='cold' else 0),mean(x[k] for x in h['rows'])])*1.e-6
            raw={m:np.array([line(z) for z in rr[m]]) for m in validm}
            lines={m:np.median(v,axis=0) for m,v in raw.items()}
            pair={m+'_'+k:[cross(lines[m],lines[k]),[cross(x,y) for x,y in zip(raw[m],raw[k])]] for m,k in [('six','plain'),('auto','plain'),('auto','six')] if m in lines and k in lines}
            table[metric]=dict(raw={k:v.tolist() for k,v in raw.items()},median={k:v.tolist() for k,v in lines.items()},cost=pair)
            print(s,metric,[(m,*np.round(x,3).tolist()) for m,x in lines.items()],pair)
        text[s]=table
    return text

def verification():
    rows={}
    for line in (HERE/'results'/'audit.jsonl').read_text().splitlines():
        x=json.loads(line)
        rows[x['s'],x['i'],x['j'],x['sha']]=x
    r=list(rows.values())
    expected=3*len(MODES)*len(ORDERS)*3*REPS*CYCLES
    require(len(r)>0 and all(x['passed'] for x in r) and sum(x['count'] for x in r)==expected,'coverage')
    return dict(direct=sum(x['direct'] for x in r),distinct=len(r)*N,checks=expected*N,
          maxratio=max(max(x['high'])/x['bound'] for x in r),
          upper={m:max(max(x['high']) for x in r if m in x['modes']) for m in MODES})
if __name__=='__main__':
    z=summarize()
    if (HERE/'results'/'audit.jsonl').exists() and '--cost' not in sys.argv:
        z['verification']=verification()
        print('audit',z['verification'])
    (HERE/'results'/('preliminary.json' if '--cost' in sys.argv else 'summary.json')).write_text(json.dumps(z)+'\n')
