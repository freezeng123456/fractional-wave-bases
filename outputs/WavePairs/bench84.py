"""Protocol runner. Compare whole fields. Single-thread, new process per arm."""
from wave84 import *
import time,hashlib,traceback,os,resource,subprocess
from scipy.sparse import csr_matrix

HOLD=LAB/'held'
RES=ROOT/'results'/'held'
MODES=('pair','poly','real','multi')
SCALES=(1,65536)
ORDERS=(1,Fraction(1,2),Fraction(7,13),Fraction(11,12))
DIGEST='55fd33df2a299c9ae8e169c9bd518971f0e239b1db792a92e0c32ba349d9d97d'
REPS=3
CYCLES=3
wall=time.perf_counter_ns

def sha(x):return hashlib.sha256(x).hexdigest()
def verify():
    for parent,f in ((ROOT,'FREEZE.sha256'),(HOLD,'SHA256SUMS')):
        payload=(parent/f).read_bytes()
        if parent==HOLD:require(sha(payload)==DIGEST,'challenge digest')
        for line in payload.decode().splitlines():
            digest,name=line.split(None,1)
            require(sha((parent/name.strip()).read_bytes())==digest,name)

def data(i):
    with np.load(HOLD/('ab'[i]+'.npz'),allow_pickle=False) as a:
        n=len(a['B'])
        A=csr_matrix((a['data'],a['indices'],a['indptr']),shape=(n,n))
        return NS(A=A,B=a['B'],scale=SCALES[i],h=np.full(1024,1./64),
           c=[x.copy() if np.any(x.imag) else x.real.copy() for x in a['C']])

def digest(u,v):
    hasher=hashlib.sha256()
    for x in (u,v):
        hasher.update(str((x.shape,x.dtype.str)).encode())
        hasher.update(np.ascontiguousarray(x).data)
    return hasher.hexdigest()

def serialize(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))

def label(i,m,r):return RES/f'{i}_{m}_{r}.json'

def run(i,method,launch):
    verify()
    rec=dict(i=i,arm=method,launch=launch,rows=[],status='failed')
    path=label(i,method,launch)
    require(not path.exists(),'preserve record')
    try:
        d=data(i)
        rec.update(n=len(d.B),scale=d.scale)
        t0,t=tic(),wall()
        prepare(method)
        rec.update(compile_wall=wall()-t,compile_cpu=tic()-t0)
        t0,t=tic(),wall()
        p=fit(d.A,d.B,d.h,method=method,scale=d.scale)
        rec.update(setup_wall=wall()-t,setup_cpu=tic()-t0,K=len(p.nodes),width=p.width,
                   bound=p.bound,fast=p.fast,stats=p.stats,
                   proposal_s=select(len(d.h),method,d.scale)['cpu_s'])
        for repeat in range(CYCLES):
            for j in range(len(d.c)):
                j=(repeat+launch+j)%len(d.c)
                t0,t=tic(),wall()
                y=p.evaluate(ORDERS[j],d.c[j])
                dt=wall()-t
                cpu=tic()-t0
                h=digest(y.u,y.v)
                record=dict(j=j,cycle=repeat,wall=dt,cpu=cpu,sha=h,stats=y.stats)
                dest=RES/(h+'.npz')
                if not dest.exists():
                    np.savez(dest,u=y.u,v=y.v)
                rec['rows'].append(record)
                del y
        rec['status']='ok'
    except Exception:
        rec['failure']=traceback.format_exc()
    rec['peak_rss']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    path.write_text(json.dumps(rec,default=serialize)+'\n')
    print(i,method,launch,rec['status'],len(rec['rows']),flush=True)

def main():
    RES.mkdir(exist_ok=True)
    verify()
    for r in range(REPS):
        for i in [(r&1),1-(r&1)]:
            for j in range(4):
                m=MODES[(j+r+2*i)%4]
                if label(i,m,r).exists():continue
                subprocess.run([sys.executable,'-Bu',str(Path(__file__).resolve()),str(i),m,str(r)],
                               check=True)

if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:run(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))

