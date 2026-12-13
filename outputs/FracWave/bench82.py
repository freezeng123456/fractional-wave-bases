"""Compare reusable all-order plans, plus faster order-one algorithms on that slice."""
from wave82 import *
from full82 import Full
from spectral82 import Tensor,specmode
import controls81
from scipy.sparse import csr_matrix
import hashlib, json, resource, os, time, traceback

HOLD=LAB/'held'
RES=ROOT/'results'/'held'
DIGEST='fafcce2ac82ee29786464ba50f4935b10c1a09a86dadd9d12d2e8f08f6141b24'
ORDERS=tuple(Fraction(x,y) for x,y in [(1,2),(3,4),(1,1),(31,32),(5,7),(1,4)])
GENERAL=('fraction','tensor','dense')
FIXED=('uniform','cached','pd3','stream')
REPS=3


def modes(i):
    return tuple(x for x in ('fraction','cached','tensor','uniform','dense','stream','pd3')
                 if not (i==1 and x=='tensor'))


def verify():
    for f in (ROOT/'FREEZE.sha256',HOLD/'SHA256SUMS'):
        if f.parent==HOLD:require(hashlib.sha256(f.read_bytes()).hexdigest()==DIGEST,'pack changed')
        for line in f.read_text().splitlines():
            sha,name=line.split(None,1)
            require(hashlib.sha256((f.parent/name.strip()).read_bytes()).hexdigest()==sha,name)


def data(i):
    with np.load(HOLD/('grid_a.npz' if i==0 else 'grid_b.npz'),allow_pickle=False) as z:
        n=len(z['B'])
        A=csr_matrix((z['data'],z['indices'],z['indptr']),shape=(n,n))
        H=int(max(abs(A)@np.ones(n)))
        c=[a.copy() if np.any(a.imag) else a.real.copy() for a in z['C']]
        require(len(c)==6 and sum(np.iscomplexobj(w) for w in c)==1,'queries')
        require(np.min(A.diagonal()-(abs(A)@np.ones(n)-A.diagonal()))>=17 and
                (A!=A.T).nnz==0 and A.has_canonical_format,'stiffness')
        return NS(A=A,B=z['B'],h=z['h'],queries=c,l=17,upper=H,w0=z['w0'],w1=z['w1'])


def plan(d,mode):
    if mode=='fraction':return fit(d.A,d.B,d.h,d.upper)
    if mode=='tensor':return Tensor(d.w0,d.w1,d.A,d.B,d.h,d.upper)
    if mode=='dense':return Full(d.A,d.B,d.h,d.upper)
    return controls81.build(d,mode)


def evaluate(p,mode,a,c):
    if mode in GENERAL:return p.evaluate(a,c)
    require(a==1,'order one only')
    return p.evaluate(c)


def warm(mode):
    from check82 import example
    d=example(5,6)
    d.l=17
    b=time.perf_counter()
    if mode=='fraction':prepare()
    elif mode in FIXED:controls81.init()
    else:specmode.prepare()
    compilewall=time.perf_counter()-b
    p=plan(d,mode)
    a,c=d.queries[2]
    evaluate(p,mode,a,c)
    if hasattr(p,'close'):p.close()
    return compilewall


def signature(u,v):
    k=hashlib.sha256()
    for a in (u,v):
        k.update(a.dtype.str.encode())
        k.update(a.ravel(order='F').view('u1'))
    return k.hexdigest()


def trial(d,mode,out,save=True):
    start=clock()
    try:p=plan(d,mode)
    finally:out.update(setup=clock()-start)
    out.update(stats=p.stats)
    out['rows']=rows=[]
    for j,(a,c) in enumerate(zip(ORDERS,d.queries)):
        if mode in FIXED and a!=1:continue
        times=[]
        for k in range(1 if mode=='stream' else 3):
            t=clock()
            try:r=evaluate(p,mode,a,c)
            finally:times.append(clock()-t)
            require(r.u.shape==r.v.shape==(len(d.B),len(d.h)) and
                    r.u.dtype==r.v.dtype==c.dtype,'field')
            ok=0.<=r.bound<=1.e-6 and np.isfinite(r.u).all() and np.isfinite(r.v).all()
            key=signature(r.u,r.v) if ok else None
            if k==0:
                row=dict(j=j,alpha=str(a),ok=bool(ok),ns=times,stats=r.stats,bound=r.bound if ok else None,
                         unaccepted=None if ok else str(r.bound),sha=key,output_bytes=r.u.nbytes+r.v.nbytes)
                rows.append(row)
                if ok and save and not (RES/(key+'.npz')).exists():
                    np.savez(RES/(key+'.npz'),u=r.u,v=r.v)
            else:require(key==row['sha'] and (not ok or r.bound==row['bound']),'repeat mismatch')
            del r
    out['release']=p.close() if hasattr(p,'close') else 0
    out['status']='ok' if all(q['ok'] for q in rows) else 'refused'


def write(dest,out):
    dest.write_text(json.dumps(out,default=lambda z:z.item()))


def measure(dest,i,mode,rep):
    verify()
    compile_wall=warm(mode)
    d=data(i)
    out=dict(i=i,mode=mode,rep=rep,N=len(d.h),n=len(d.B),H=d.upper,
          cfl=2.*max(d.h)*np.sqrt(d.upper),step_ratio=max(d.h)/min(d.h),compile_wall=compile_wall)
    t=clock()
    w=time.perf_counter()
    try:trial(d,mode,out)
    except Exception as err:
        traceback.print_exc()
        out.update(status='failed',reason=repr(err))
    out.update(full=clock()-t,wall=time.perf_counter()-w,
               peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2.**20)
    write(dest,out)
    print(i,mode,rep,out['status'],out['full']*1.e-6,flush=True)


def run():
    verify()
    RES.mkdir(exist_ok=True)
    env=dict(os.environ,VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for rep in range(REPS):
        for i in [rep%2,1-rep%2]:
            m=modes(i)
            order=m[2*rep:]+m[:2*rep]
            for mode in order if i==0 else order[::-1]:
                dest=RES/f'{i}_{mode}_{rep}.json'
                if dest.exists():continue
                try:subprocess.run([sys.executable,'-Bu',__file__,str(dest),str(i),mode,str(rep)],
                                   env=env,timeout=480,check=True)
                except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as err:
                    if not dest.exists():write(dest,dict(i=i,rep=rep,mode=mode,status='failed',reason=str(err)))


if __name__=='__main__':
    if len(sys.argv)==1:run()
    elif sys.argv[1]=='dev':
        from check82 import example
        d=example(8,10)
        d.l=17
        d.queries=[c for a,c in d.queries]
        for mode in modes(0):
            warm(mode)
            q={}
            trial(d,mode,q,False)
            print(mode,q['status'],q['setup'],q['release'],len(q['rows']),
                  len(json.dumps(q,default=lambda v:v.item())))
    else:measure(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))

