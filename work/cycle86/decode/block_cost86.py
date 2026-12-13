"""Synthetic query costs, wall time including allocations, checks and caller overhead."""
from time import perf_counter_ns, process_time_ns
import json
import numpy as np
import blocks86 as d

wall,cpu = perf_counter_ns(),process_time_ns()
d.prepare()
print(json.dumps(dict(compile_load_ns=perf_counter_ns()-wall,
                      compile_load_cpu_ns=process_time_ns()-cpu)))
rng = np.random.default_rng(860032)
for n,N,sigma in ((800,1024,2048),(801,1535,16384)):
    P = rng.uniform(-1.,1.,size=(n,N))
    costs=[]
    for rep in range(41):
        wall,cpu = perf_counter_ns(),process_time_ns()
        out = d.solve(P,sigma)
        w,t = perf_counter_ns()-wall,process_time_ns()-cpu
        record = dict(rep=rep,n=n,N=N,sigma=sigma,wall_ns=w,cpu_ns=t,
                      kernel_cpu_ns=out.stats['kernel_ns'],
                      retained_bytes=out.stats['retained_bytes'],
                      peak_bytes=out.stats['peak_bytes'])
        print(json.dumps(record))
        costs.append([w,t,record['kernel_cpu_ns']])
        del out
    print(json.dumps(dict(n=n,N=N,sigma=sigma,first_ms=np.multiply(costs[0],1e-6).tolist(),
                          p10_p50_p90_ms=(np.quantile(costs,[.1,.5,.9],axis=0)*1e-6).tolist())))
