from control89 import *
from concurrent.futures import ThreadPoolExecutor
sys.path.append(str(ROOT/'work'/'cycle87'/'held'))
import gen
import json

def run():
    t=wall()
    prepare()
    print('compile',wall()-t,flush=True)
    B=gen.loads()
    A=gen.graph()*65536.
    for N in [64,256]:
        for h in (np.full(N,1./64),np.geomspace(1./64,1./256,N)):
            with ThreadPoolExecutor(max_workers=2) as pool:
                p=fit(A,B,h,pool,2)
                print(json.dumps(p.stats),flush=True)
                for hist in gen.histories(gen.halfsteps()).real:
                    C=hist[:N].copy()
                    if not np.any(C[0]):
                        C[:]=0.
                        C[4:N//2]=np.ldexp([1.,-1.],-95)
                        C[N//2:]=np.ldexp([1.,-1.],95)
                    y=p.evaluate(C)
                    print(json.dumps({'bound':y.bound,**y.stats}),flush=True)
if __name__=='__main__':run()
