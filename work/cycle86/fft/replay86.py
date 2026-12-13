"""Bitwise projection of C85 kernels and coefficients. Synthetic inputs only."""
from pathlib import Path
import sys, json
from hashlib import sha256
import numpy as np
import fft86 as one
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"cycle85"/"fft"))
import fft85 as two

def same(a,b):
    assert np.shape(a)==np.shape(b)
    assert np.asarray(a).tobytes()==np.asarray(b).tobytes()

def main():
    rng=np.random.default_rng(905533)
    for name in (two, one):
        for ext in ('.c','.py'):
            path=Path(name.__file__).with_suffix(ext)
            print(json.dumps(dict(file=path.name,sha256=sha256(path.read_bytes()).hexdigest())))
    for k in range(7,13):
        N=1<<k
        for n in (1,2,3,18,19):
            y=np.ldexp(rng.uniform(-1,1,(n,2,2,N)),rng.integers(-1074,201,(n,2,2,N)))
            y[:,1,1]=np.nextafter(y[:,1,0],0.)
            c=rng.uniform(-1,1,(2,N))*2.**200
            c[1]=-c[0]
            c[1,7]=np.nextafter(c[1,7],0.)
            c[:,-N//4:]=0.
            c=c[:,::-1]
            f=np.array([2.**206,2.**206])
            q=two.fit(y[:,:,::-1,::-1])
            z=q.apply(c)
            for i in range(2):
                p=one.fit(y[:,i,::-1,::-1])
                assert p._bank.nbytes*2==q._bank.nbytes
                assert p.stats["output_bytes"]*2==q.stats["output_bytes"]
                assert p.stats["retained_bytes"]*2-q.stats["retained_bytes"]==p._w.nbytes
                same(p._bank,q._bank[:,i])
                same(p.coeff,q.coeff[i])
                same(p.ynorm,q.ynorm[i])
                same(p.spectral_err,q.spectral_err[i])
                same(p.err(f),q.err(f)[i])
                same(p.apply(c),z[:,i])
        print(json.dumps(dict(N=N,matching_projections=10)))
    refusals=0
    for fun,arg in ((one.fit,y),(one.fit,y[:,0].astype(complex)),(one.fit,np.ma.array(y[:,0])),
                    (p.apply,c.T),(p.apply,c.astype(complex)),(p.apply,np.ma.array(c)),
                    (p.err,[1,-1]),(p.err,[1,np.nan]),(p.err,[2.**241,1]),
                    (p.err,np.ma.array(f)),(p.err,f.astype(complex)),(p.err,[f,f])):
        try: fun(arg)
        except ValueError: refusals+=1
        else: raise AssertionError("invalid inputs accepted")
    print(json.dumps(dict(refusals=refusals)))
if __name__=="__main__": main()
