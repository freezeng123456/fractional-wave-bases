"""Full-history, matched-accuracy comparison. See PROTOCOL.md."""
from scalar86 import *
HERE=ROOT

import time,hashlib,json,traceback,resource,subprocess
from scipy.sparse import csr_matrix
from bench84 import serialize,digest,sha
HOLD=LAB/'held'
RES=HERE/'results'/'held'
DIGEST='6742bd66bb3ca41ba1777c75e8a077e44a325790b5fb95b2a331078ae9f9409d'
MODES=('slab','scalar','cache','one','scan')
SCALE=65536
N=1024
ORDERS=(Fraction(1),Fraction(7,13))
CAP=2
REPS=3
CYCLES=2
wall=time.perf_counter_ns

def verify():
    for parent,f in ((HERE,'FREEZE.sha256'),(HERE.parent/'WaveCausal','FREEZE.sha256'),(HERE.parent/'WavePairs','FREEZE.sha256'),(HOLD,'SHA256SUMS')):
        payload=(parent/f).read_bytes()
        if parent==HOLD:require(sha(payload)==DIGEST,'challenge digest')
        for line in payload.decode().splitlines():
            h,name=line.split(None,1)
            require(sha((parent/name.strip()).read_bytes())==h,name)

def data():
    with np.load(HOLD/'problem.npz',allow_pickle=False) as a:
        n=len(a['B'])
        A=csr_matrix((a['data'],a['indices'],a['indptr']),shape=(n,n))
        require(a['C'].shape==(4,N,2) and n==A.shape[0],'expected problem')
        return NS(A=A,B=a['B'],scale=SCALE,h=np.full(N,1./64),
           c=[x.copy() if np.any(x.imag) else x.real.copy() for x in a['C']])

def construct(d,method):
    start=tic()
    p=(base.fit(d.A,d.B,N=N,scale=SCALE) if method in ('slab','cache')
       else fit(d.A,d.B,N=N,scale=SCALE,scan=method=='scan'))
    mid=tic()
    bank=[p.cache(alpha) for alpha in ORDERS] if method in ('cache','one','scan') else []
    info=dict(base=p.stats,base_ns=mid-start,bank_ns=tic()-mid,base_bound=p.bound,
              bank=[b.stats for b in bank],bytes=p.stats['retained_bytes']+
              sum(b.stats['bank']['retained_bytes'] for b in bank))
    return NS(p=p,bank=bank,stats=info)

def evaluate(z,i,c):
    return z.bank[i].evaluate(c,cap=CAP) if z.bank else z.p.evaluate(ORDERS[i],c)

def filename(m,r):return RES/f'{m}_{r}.json'

def run(method,launch):
    verify()
    rec=dict(arm=method,launch=launch,rows=[],status='failed')
    path=filename(method,launch)
    require(not path.exists(),'preserve launch')
    try:
        d=data()
        rec.update(n=len(d.B),scale=SCALE)
        t0,t=tic(),wall()
        if method in ('slab','cache'):base.prepare(method=='cache')
        else:prepare(method in ('one','scan'),scan=method=='scan')
        rec.update(compile_wall=wall()-t,compile_cpu=tic()-t0)
        t0,t=tic(),wall()
        z=construct(d,method)
        rec.update(setup_wall=wall()-t,setup_cpu=tic()-t0,stats=z.stats)
        for repeat in range(CYCLES):
            for j in range(8):
                order=(j+repeat+launch)%2
                case=(j//2+launch+2*repeat)%4
                t0,t=tic(),wall()
                y=evaluate(z,order,d.c[case])
                dt=wall()-t
                cpu=tic()-t0
                h=digest(y.u,y.v)
                rec['rows'].append(dict(i=order,j=case,cycle=repeat,wall=dt,cpu=cpu,
                                  sha=h,bound=y.bound,stats=y.stats))
                del y
        rec['status']='ok'
    except Exception:
        rec['failure']=traceback.format_exc()
    rec['peak_rss']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    path.write_text(json.dumps(rec,default=serialize)+'\n')
    print(method,launch,rec['status'],len(rec['rows']),flush=True)

def main():
    RES.mkdir(exist_ok=True)
    verify()
    for r in range(REPS):
        for j in range(len(MODES)):
            m=MODES[(j+2*r)%len(MODES)]
            if filename(m,r).exists():continue
            subprocess.run([sys.executable,'-Bu',str(Path(__file__).resolve()),m,str(r)],check=True)

if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:run(sys.argv[1],int(sys.argv[2]))

