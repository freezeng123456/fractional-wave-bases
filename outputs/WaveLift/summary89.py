"""Read-only observations and cost intervals, with all crossovers computed on raw ns."""
import sys,json,csv
from pathlib import Path
from statistics import mean,median
from fractions import Fraction as Q
from collections import Counter
R=Path(__file__).resolve().parent/'results'
def need(x,label):
    if not x:raise ArithmeticError(label)
def ms(v):return float(v)*1.e-6
def avg(values):
    a=list(values)
    return Q(sum(a),len(a))
def series(v):
    sortedv=sorted(v)
    return [min(v),median(v),max(v)]
def win(a,b):
    # integer q≥1 with a0+q a1 < b0+q b1
    d=Q(a[0])-Q(b[0])
    g=Q(b[1])-Q(a[1])
    if g==0:return [1,None] if d<0 else []
    if g>0:return [max(1,int(d//g)+1),None]
    end=-((-d)//g)-1
    return [1,end] if end>=1 else []
def payload():
    runs={}
    for f in sorted((R/'held').glob('*.json')):
        r=json.loads(f.read_text())
        need(r.get('blas')==dict(numpy=1,scipy=1) and all(v=='1' for v in r['env'].values()),'threads')
        runs[r['arm'],r['rep']]=r
    return runs
def verify(runs):
    keys={};verified={};stats=[]
    for s in range(4):
        rows={}
        for line in (R/f'audit{s}.jsonl').read_text().splitlines():
            x=json.loads(line)
            if x['ok']:rows[x['j'],x['sha']]=x
        manifest=json.loads((R/f'replay{s}.json').read_text())
        need(manifest['ok'] and manifest['keys']==len(rows),'replay')
        calls=0
        hits=set()
        for (arm,i),r in runs.items():
            for c in r['cases']:
                if c['s']!=s:continue
                for row in c['rows']:
                    if not row['ok']:continue
                    k=row['j'],row['sha']
                    x=rows[k]
                    need(len(x['high'])==256 and max(x['high'])<=row['bound']<=1.e-6,'bounds')
                    calls+=1;hits.add(k)
                    z=verified.setdefault((arm,s),[0.,0.,0])
                    z[0]=max(z[0],max(x['high']));z[1]=max(z[1],row['bound']);z[2]+=1
        need(hits==set(rows),'unexpected comparison')
        stats.append(dict(s=s,calls=calls,distinct=len(rows)*256,checked=calls*256,
             direct=sum(x['direct'] for x in rows.values()),
             audit_wall_s=sum(x['wall'] for x in rows.values())*1.e-9,
             maximum=max(max(x['high']) for x in rows.values())))
    return stats,verified
def numbers(r,c):
    times=c['rows']
    first=times[0]
    base=c['setup']+c['release']
    cold=base+r['compile']
    rows=dict(setup=c['setup'],release=c['release'],base=base,cold=cold,
              compile=r['compile'],load=r['import_wall'],first=base+first['wall'],
              query1=first['wall'],firstcold=cold+first['wall'],
              withimport=cold+first['wall']+r['import_wall'],
              cpu1=c['setup_cpu']+first['cpu'],
              q=avg(x['wall'] for x in times),qcpu=avg(x['cpu'] for x in times),
              medq=median(x['wall'] for x in times))
    for k in ('source','design','sites','orbit','maps','cert','store','design_wall_ns',
              'chart_wall_ns','symbolic_wall_ns','modes_wall_ns','transfer_wall_ns'):
        if k in c['stats']:rows['s_'+k]=c['stats'][k]
    for key in ('chart','modal_encode','pack','assembly','recovery','check',
            'chart_wall_ns','assembly_wall_ns','cert_wall_ns','scale_wall_ns'):
        if key in first['stats']:
            rows['q_'+key]=avg(x['stats'][key] for x in times)
            rows['f_'+key]=first['stats'][key]
    for key in ('setup_wall_ns','terminal_wall_ns','fold_wall_ns','output_wall_ns'):
        if key in first['stats'].get('scan',{}):rows['scan_'+key]=avg(x['stats']['scan'][key] for x in times)
    return rows
def savecsv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        w.writerows(rows)
def summarize(pre=False):
    runs=payload()
    need(len(runs)==36,'launch count')
    audit,metrics=([],{}) if pre else verify(runs)
    failures=[];tables=[];pairs=[];raw=[]
    for key,r in runs.items():
        if r['status']!='ok':failures.append(key)
    print('launched',len(runs),'failures',failures)
    for s in range(4):
        observations={}
        for arm in sorted({a for a,i in runs}):
            rr=[runs[arm,r] for r in range(3)]
            cases=[next((c for c in r['cases'] if c['s']==s),{}) for r in rr]
            if any(c.get('status')!='ok' for c in cases):continue
            need(all(len(c['rows'])==9 and Counter(x['j'] for x in c['rows'])=={0:3,1:3,2:3}
                     for c in cases),'batch')
            v=[numbers(r,c) for r,c in zip(rr,cases)]
            mid={k:median(z[k] for z in v) for k in v[0]}
            observations[arm]=(v,mid)
            for i,z in enumerate(v):
                raw.append(dict(s=s,arm=arm,r=i,load1=cases[i]['load'][0],firstj=cases[i]['rows'][0]['j'],
                                **{k:ms(t) for k,t in z.items()}))
            inst=cases[0]['stats']
            rec=dict(s=s,arm=arm,n=cases[0]['n'],K=inst.get('menu',{}).get('K'),
                 retained_MiB=inst.get('retained_bytes',0)/2**20,
                 peak_MiB=median(r['peak'] for r in rr)/2**20,
                 compiler_peak_MiB=median(r['compiler_rss'] for r in rr)/2**20,
                 peak_max_MiB=max(r['peak'] for r in rr)/2**20,
                 low_first=ms(min(r['first'] for r in v)),high_first=ms(max(r['first'] for r in v)),
                 **{k:ms(t) for k,t in mid.items()})
            if (arm,s) in metrics:
                rec.update(zip(('audited_max','submitted_max','calls'),metrics[arm,s]))
            tables.append(rec)
            print(s,arm,*[round(rec[k],3) for k in ('first','firstcold','base','q','qcpu','peak_MiB')])
        for a,(A,x) in observations.items():
            for b,(B,y) in observations.items():
                if a==b:continue
                d=dict(s=s,a=a,b=b)
                for k in ('first','firstcold','q'):
                    d[k+'_speedup']=float(y[k]/x[k])
                    d[k+'_wins']=sum(i[k]<j[k] for i,j in zip(A,B))
                for k in ('base','cold'):
                    def cmp(i,j):return win((i[k],i['q']),(j[k],j['q']))
                    d[k+'_range']=cmp(x,y)
                    d[k+'_runs']=[cmp(i,j) for i,j in zip(A,B)]
                pairs.append(d)
        if 'scan4' in observations:
            control=min((a for a in observations if a.endswith('1')),key=lambda a:observations[a][1]['first'])
            print('best serial',s,control,'warm win',observations['scan4'][1]['first']<
                  min(observations[a][1]['first'] for a in (control,'two4')))
    if audit:print('audit',audit)
    pref='pre_' if pre else ''
    for name,data in [('launchcost',raw),('cost',tables),('pairs',pairs)]:savecsv(R/f'{pref}{name}.csv',data)
    (R/f'{pref}summary.json').write_text(json.dumps(dict(failures=failures,cost=tables,comparisons=pairs,
                 audit=audit),indent=1)+'\n')
if __name__=='__main__':summarize('--pre' in sys.argv)
