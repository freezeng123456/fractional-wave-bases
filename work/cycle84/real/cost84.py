"""One public setup probe. Excludes downstream wave certificate and queries."""
import json
from time import perf_counter_ns as wall, process_time_ns as cpu
import numpy as np
from scipy.sparse import diags,kron,eye
import real84 as r


def grid(n):
    rng=np.random.default_rng(217)
    b=np.array([rng.integers(1,193,n-1) for _ in range(2)],float)
    paths=[diags([-a,np.r_[a,0]+np.r_[0,a],-a],[-1,0,1]) for a in b]
    A=512*eye(n*n)+kron(paths[0],eye(n))+kron(eye(n),paths[1])
    A=A.tocsr()
    A.sort_indices()
    v=rng.uniform(-1.,1.,n*n)
    return A,np.column_stack([v,np.nextafter(v,0.)])


def run(A,V,p):
    t=cpu()
    s=r.prepare_sites(p)
    q,c=r.pair(A,V,p)
    b=cpu()
    fields=[r.make_table(x,s) for x in q]
    u=cpu()
    print(json.dumps(dict(n=len(V),m=len(p),p=p[0],site_ns=s.stats['total_ns'],
        orbit=c,transform_ns=u-b,total_ns=u-t,
        largest_table_error_sum=max(sum(f.err) for f in fields))),flush=True)


if __name__=='__main__':
    t=wall()
    r.prepare()
    print('preparation wall ns',wall()-t)
    for n,m,passes in [(12,8,1),(64,80,3)]:
        A,V=grid(n)
        for i in range(passes):
            for p in ((1.,4/3) if i%2==0 else (4/3,1.)):
                run(A,V,np.full(m,p))
