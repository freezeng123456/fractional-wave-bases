"""Development-only timing for one synthetic size. No PDE or held cases."""
import json
import resource
from time import process_time_ns as cpu,perf_counter_ns as wall
import numpy as np
import fft86 as fft

def main():
    rng=np.random.default_rng(3141592)
    print(json.dumps(dict(compiler_wall_ns=fft.prepare().compile_wall_ns)),flush=True)
    for n,N in ((837,1024),):
        y=rng.standard_normal((n,2,N))
        c=rng.standard_normal((2,N))
        t=wall()
        p=fft.fit(y)
        w=wall()-t
        del y
        elapsed=[]
        for k in range(12):
            a,b=cpu(),wall()
            out=p.apply(c)
            elapsed.append((cpu()-a,wall()-b))
            del out
        print(json.dumps(dict(**p.stats, setup_wall_ns=w,cpu_and_wall_ns=elapsed,
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
        del p
if __name__=='__main__':
    main()
