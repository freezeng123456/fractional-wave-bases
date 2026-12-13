"""Charge setup, all order checks, all output and fallback costs. See PROTOCOL.md."""
from wave87 import *
from bench84 import serialize,sha,digest,csr_matrix,subprocess,time,resource,traceback,json
import gc
HOLD=LAB/'held'
RES=HERE/'results'/'held'
DIGEST='2903d7d9d0b4452319c96f87c34872c3f492e0547889720e47b797c0166985f3'
MODES=('plain','six','auto')
ORDERS=(Fraction(1),Fraction(7,13))
SCALE=65536
N=384
REPS=3
CYCLES=4
wall=time.perf_counter_ns
def verify():
    for parent,name in ((HERE,'FREEZE.sha256'),(HERE.parent/'WaveScalar','FREEZE.sha256'),
                (HERE.parent/'WaveCausal','FREEZE.sha256'),(HERE.parent/'WavePairs','FREEZE.sha256'),
                (HOLD,'SHA256SUMS')):
        payload=(parent/name).read_bytes()
        if parent==HOLD:require(sha(payload)==DIGEST,'data manifest')
        for line in payload.decode().splitlines():
            d,file=line.split(None,1)
            require(sha((parent/file.strip()).read_bytes())==d,file)

def data():
    with np.load(HOLD/'problem.npz',allow_pickle=False) as a:
        n=len(a['B'])
        require(a['C'].shape==(3,N,2) and a['h'].shape==(3,N),'expected input')
        return NS(A=csr_matrix((a['data'],a['indices'],a['indptr']),shape=(n,n)),
          B=a['B'],h=a['h'],c=[x.copy() if np.any(x.imag) else x.real.copy() for x in a['C']])

def construct(d,s,mode):
    p=fit(d.A,d.B,d.h[s],scale=SCALE,mode=mode)
    q=[p.at(alpha) for alpha in ORDERS]
    return NS(q=q,stats=dict(base=p.stats,order=[x.stats for x in q],
         bytes=p.stats['retained_bytes']+sum(x.stats['bytes'] for x in q)))

def path(mode,r):return RES/f'{mode}_{r}.json'

def run(mode,r):
    verify()
    rec=dict(mode=mode,launch=r,grids=[],status='failed')
    out=path(mode,r)
    require(not out.exists(),'preserve launch')
    try:
        d=data()
        rec.update(n=len(d.B))
        a,b=tic(),wall()
        prepare(mode)
        rec.update(compile_wall=wall()-b,compile_cpu=tic()-a)
        for s0 in range(3):
            s=(s0+r)%3
            g=dict(grid=s,status='failed',rows=[])
            rec['grids'].append(g)
            try:
                gc.collect()
                a,b=tic(),wall()
                z=construct(d,s,mode)
                g.update(setup_wall=wall()-b,setup_cpu=tic()-a,stats=z.stats)
                for cycle in range(CYCLES):
                    for j in range(6):
                        i=(j+r+cycle)%2
                        case=(j//2+cycle+r)%3
                        a,b=tic(),wall()
                        y=z.q[i].evaluate(d.c[case])
                        dt,dc=wall()-b,tic()-a
                        g['rows'].append(dict(i=i,case=case,cycle=cycle,cpu=dc,wall=dt,
                                   bound=y.bound,stats=y.stats,sha=digest(y.u,y.v)))
                        del y
                g['status']='ok'
                del z
            except Exception:
                g['failure']=traceback.format_exc()
            g['peak']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if all(g['status']=='ok' for g in rec['grids']):rec['status']='ok'
    except Exception:
        rec['failure']=traceback.format_exc()
    rec['peak']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out.write_text(json.dumps(rec,default=serialize)+'\n')
    print(mode,r,rec['status'],[len(g['rows']) for g in rec['grids']],flush=True)

def main():
    RES.mkdir(exist_ok=True)
    verify()
    for r in range(REPS):
        for j in range(len(MODES)):
            m=MODES[(r+j)%len(MODES)]
            if path(m,r).exists():continue
            subprocess.run([sys.executable,'-Bu',str(Path(__file__).resolve()),m,str(r)],check=True)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:run(sys.argv[1],int(sys.argv[2]))

