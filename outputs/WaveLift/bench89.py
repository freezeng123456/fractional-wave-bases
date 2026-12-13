"""Single-history wall comparison. Launches run consecutively in clean processes."""
import time
start_import=time.perf_counter_ns()
from solve89 import *
from concurrent.futures import ThreadPoolExecutor
from scipy.sparse import csr_matrix
from bench84 import serialize,digest,sha
import os,resource,json,subprocess,traceback,gc
imports=wall()-start_import
HOLD=LAB/'held'
HASH='19de335b99baf98e0ac12fb2ec59364c05c6c2e36ac5b4079212bfe6d306ead8'
OUT=HERE/'results'/'held'
REPS=3
CYCLES=3
N=256
# Each scenario is a stand-alone workload. Charge all kernels, even when
# compiled once at the start of a process which handles several scenarios.
SCENARIOS=((1,Fraction(1)),(2,Fraction(1)),(0,Fraction(1)),(2,Fraction(7,13)))
ARMS=('serial1','scan1','two1','march1','pd1','c871','two2','scan2','pd2','scan4','two4','pd4')
def apply(arm,s):
    if arm.startswith('pd'):return s in (0,2)
    if arm.startswith('march'):return s!=3
    return True

def verify():
    for parent in [HERE]+[HERE.parent/x for x in ('WaveReset','WaveScalar','WaveCausal','WavePairs')]+[HOLD]:
        file='SHA256SUMS' if parent==HOLD else 'FREEZE.sha256'
        payload=(parent/file).read_bytes()
        if parent==HOLD:require(sha(payload)==HASH,'data manifest')
        for line in payload.decode().splitlines():
            h,name=line.split(None,1)
            require(sha((parent/name.strip()).read_bytes())==h,name)
def data(s):
    case,a=SCENARIOS[s]
    with np.load(HOLD/f'case{case}.npz',allow_pickle=False) as v:
        n=len(v['B'])
        require(v['C'].shape==(3,N,2) and v['C'].dtype==np.float64 and v['h'].shape==(N,),'challenge')
        return NS(A=csr_matrix((v['data'],v['indices'],v['indptr']),shape=(n,n)),
                  h=v['h'],B=v['B'],C=v['C'],case=case,alpha=a)

def evaluate(p,C):
    t,b=wall(),cpu()
    r=p.evaluate(C)
    require(0<=r.bound<=GOAL and r.u.shape==r.v.shape and r.v.shape[1]==N,'refused')
    return r,wall()-t,cpu()-b

def new_pool(m):
    return ThreadPoolExecutor(max_workers=m) if m>1 else None

def run_one(d,arm,round_,s):
    method,m=arm[:-1],int(arm[-1])
    gc.collect()
    x=dict(s=s,case=d.case,n=len(d.B),a=str(d.alpha),status='failed',rows=[],
           h_min=float(min(d.h)),h_max=float(max(d.h)),h_count=len(set(d.h)),load=os.getloadavg())
    pool=p=None
    try:
        t,b=wall(),cpu()
        pool=new_pool(m)
        p=fit(d.A,d.B,d.h,d.alpha,method,pool,m)
        x.update(setup=wall()-t,setup_cpu=cpu()-b,stats=p.stats)
        for cycle in range(CYCLES):
            for i in range(3):
                j=(i+round_+cycle)%3
                t0=wall()
                try:
                    y,wt,ct=evaluate(p,d.C[j])
                    r=dict(j=j,cycle=cycle,ok=True,wall=wt,cpu=ct,bound=y.bound,
                          stats=y.stats,sha=digest(y.u,y.v))
                    del y
                except Exception:
                    r=dict(j=j,cycle=cycle,ok=False,wall=wall()-t0,failure=traceback.format_exc())
                x['rows'].append(r)
        if all(v['ok'] for v in x['rows']):x['status']='ok'
    except Exception:x['failure']=traceback.format_exc()
    finally:
        x.setdefault('setup',wall()-t)
        a=wall()
        if p is not None and hasattr(p,'close'):p.close()
        if pool is not None:pool.shutdown()
        del p,pool
        x.update(release=wall()-a,peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return x

def file(arm,r):return OUT/f'{arm}_{r}.json'
def launch(arm,r):
    require(arm in ARMS and not file(arm,r).exists(),'new launch')
    verify()
    info=dict(arm=arm,rep=r,status='failed',import_wall=imports,cases=[],
              env={k:os.getenv(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS')},load=os.getloadavg())
    try:
        info['blas']=blas()
        t,b=wall(),cpu()
        prepare(arm[:-1])
        info.update(compile=wall()-t,compile_cpu=cpu()-b,
                compiler_rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        choices=[s for s in range(len(SCENARIOS)) if apply(arm,s)]
        for s in choices[r%len(choices):]+choices[:r%len(choices)]:
            x=run_one(data(s),arm,r,s)
            info['cases'].append(x)
        info.update(peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if all(x['status']=='ok' for x in info['cases']):info['status']='ok'
    except Exception:info['failure']=traceback.format_exc()
    file(arm,r).write_text(json.dumps(info,default=serialize)+'\n')
    print(arm,r,info['status'],[x['status'] for x in info['cases']],flush=True)

def main():
    verify();OUT.mkdir(exist_ok=True)
    log=HERE/'results'/'launches.jsonl'
    for r in range(REPS):
        seq=ARMS if r==0 else ARMS[::-1] if r==1 else ARMS[6:]+ARMS[:6]
        for arm in seq:
            if file(arm,r).exists():continue
            t=wall()
            result=subprocess.run([sys.executable,'-Bu',str(Path(__file__).resolve()),arm,str(r)])
            with log.open('a') as f:
                print(json.dumps(dict(arm=arm,r=r,returncode=result.returncode,elapsed=wall()-t)),file=f)
            if result.returncode!=0:
                file(arm,r).write_text(json.dumps(dict(arm=arm,rep=r,status='crash',cases=[])))
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:launch(sys.argv[1],int(sys.argv[2]))
