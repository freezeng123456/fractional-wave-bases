"""Independent, non-held controls for WaveRank. Run from workspace root with work/venv/bin/python -B."""
import math,sys,tempfile,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
src=here.parents[2]/'outputs'/'WaveRank'
sys.path.insert(0,str(src))
import numpy as np
from scipy.sparse import diags
from scipy.linalg import eigvalsh_tridiagonal
import wave79 as w
from flint import arb,acb,ctx

# Store scratch files only in this review directory.
tmp=tempfile.TemporaryDirectory
def compile_temp(*args, **kwargs):
    kwargs['dir']=str(here)
    return tmp(*args,**kwargs)
tempfile.TemporaryDirectory=compile_temp
ctx.prec=448

def histories(steps,eig):
    N=len(steps)
    yield 'zero',np.zeros(N)
    yield 'switch',np.resize([2.**-100,2.**100,-2.**100,2.**-99,-2.**-98,0.],N)
    yield 'prefix',np.r_[np.zeros(N-1),-2.**-100]
    yield 'alt',np.resize([1.,-1.],N)
    if N<3:return
    # A three-tap real history cancelling the single oscillator by time 3.
    s=steps[:3]
    d=s*math.sqrt(eig)
    g=(1+1j*d)/(1-1j*d)
    v=2*s/(1-1j*d)*[g[1]*g[2],g[2],1.]
    mat=np.vstack([v.real,v.imag])
    tail=np.linalg.solve(mat[:,1:],-mat[:,0])
    yield 'cancel',np.r_[1.,tail,np.zeros(N-3)]

def check(steps,d,b,c,p):
    # Work in physical energy coordinate v+iωu, independently of h and U.
    a=p.evaluate(c)
    wave=[acb(0,arb(int(aj)).sqrt()) for aj in d]
    x=[acb(0) for _ in d]
    sq_target=sq_err=arb(0)
    worst=0.
    tpeak=-1
    for j,hj in enumerate(steps):
        h=arb(float(hj))
        for i,om in enumerate(wave):
            x[i]=((1+h*om)*x[i]+2*h*arb(float(c[j]))*arb(float(b[i])))/(1-h*om)
            approx=arb(float(a.v[i,j]))+om*arb(float(a.u[i,j]))
            sq_target+=h*abs(x[i])**2
            sq_err+=h*abs(approx-x[i])**2
        if sq_target==0:
            assert sq_err==0
            continue
        assert sq_target>0 and sq_err<=arb(float(p.bound))**2*sq_target
        val=math.nextafter(float((sq_err/sq_target).sqrt().upper()),math.inf)
        if val>worst:worst,tpeak=val,j+1
    return worst,tpeak

def main():
    print(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
          [src/fi for fi in ['wave79.py','rank79.py','taylor79.py','taylor79.c']]}))
    w.prepare()
    cases={'single':np.array([2.**-12]),
           'uniform':np.full(31,2.**-5),
           'low':np.resize([1.,4.,1.,1.],33)*2.**-12,
           'high':np.resize([1.,4.,1.,1.],48)*2.**-7,
           'jump':np.repeat([1.,4.],32)*2.**-7,
           'next':np.resize([1.,np.nextafter(1.,2.)],25)*2.**-8,
           'long':np.resize([1.,4.,4.,1.],256)*2.**-7}
    for name,steps in cases.items():
        for d in ([1],[2**28],[1,2**16,2**28]):
            B=np.array([1.]*len(d))/math.sqrt(len(d))
            A=diags(np.array(d,dtype=float),format='csr')
            for taylor in [False,True]:
                out=dict(case=name,n=len(steps),eig=d,taylor=taylor)
                try:
                    p=w.fit(A,B,steps,min(d),max(d),taylor=taylor)
                except (ValueError,ArithmeticError) as exc:
                    print(json.dumps(dict(**out,refused=str(exc))),flush=True)
                    continue
                out.update(M=p.u.shape[1],bound=p.bound,width=p.width)
                errors={}
                for ident,c in histories(steps,d[0]):
                    errors[ident]=check(steps,d,B,c,p)
                out.update(worst_ratio=max(a[0] for a in errors.values())/p.bound,errs=errors)
                print(json.dumps(out),flush=True)
if __name__=='__main__':main()
