"""Exact decomposition for paired measurements, with per-phase sums on each run.
No grouping of different launch components to fabricate a first-call time."""
from summary89 import *
def parts(x,name):
    m=x['stats']
    ret=dict(setup=x['setup'],release=x['release'])
    for k in ('source','design','sites','orbit','maps','cert','store'):
        ret[k]=m[k]
    rows=x['rows']
    if name=='first':rows=rows[:1]
    for k in ('chart','modal_encode','pack','assembly','recovery','check'):
        ret[k]=avg(z['stats'][k] for z in rows)
    ret['query']=avg(z['wall'] for z in rows)
    ret['other']=ret['query']-sum(ret[k] for k in ('chart','modal_encode','pack','assembly','recovery','check'))
    ret['full']=ret['setup']+ret['query']+ret['release']
    return ret
def report():
    runs=payload()
    rows=[]
    for s in range(4):
        for b in ['two4','serial1','two1','scan1']:
            for i in range(3):
                def select(a):
                    return next((x for x in runs[a,i]['cases'] if x['s']==s and x['status']=='ok'),None)
                a,x=select('scan4'),select(b)
                if not a or not x:continue
                for name in ('first','mix'):
                    p,q=parts(a,name),parts(x,name)
                    d={k:ms(v-q[k]) for k,v in p.items()}
                    d.update(s=s,against=b,i=i,mixture=name,K=a['stats']['menu']['K'])
                    need(a['stats']['menu']==x['stats']['menu'],'order')
                    need(a['rows'][0]['j']==x['rows'][0]['j'],'first key')
                    rows.append(d)
                    if s==0 and name=='first' and b in ('two4','serial1','two1'):
                        print(b,i,*(round(d[k],2) for k in ('full','setup','release','query','assembly','recovery','modal_encode','pack')))
    savecsv(R/'phase_difference.csv',rows)
if __name__=='__main__':report()
