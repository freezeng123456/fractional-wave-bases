"""Capture production contour grids from a temporary instrumented build.
The original files remain untouched. Arb recomputes exact angle/mesh values.
"""
from pathlib import Path
import tempfile, subprocess, ctypes as ct, sys
from collections import Counter
from hashlib import sha256
import numpy as np
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]/'cycle63'/'deps'),str(here.parent/'fraction')]
import contour82 as impl
from flint import ctx,arb,acb
ctx.prec=160
def capture():
    source=(here.parent/'fraction'/'contour82.c').read_text()
    print('source',sha256(source.encode()).hexdigest())
    mark='if(g>local)'
    assert source.count(mark)==1
    code='double obs[641][257];\ndouble gg[641];\n'+source.replace(mark,'obs[i][j]=g; gg[i]=G; '+mark)
    with tempfile.TemporaryDirectory() as tmp:
        c=Path(tmp)/'probe.c'; c.write_text(code)
        so=Path(tmp)/'probe.so'
        subprocess.run(['cc','-std=c11','-O3','-ffp-contract=off','-fno-fast-math','-fPIC','-shared',str(c),'-lm','-o',str(so)],check=True)
        lib=ct.CDLL(str(so))
    f=lib.contour82
    f.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_double,ct.c_double,ct.c_void_p]
    f.restype=ct.c_double
    def run(h,p,a,b):
        aux=np.zeros(8)
        val=f(h.ctypes.data,h.size,p.ctypes.data,p.size,a,b,aux.ctypes.data)
        assert aux[0]>0
        wave=np.ctypeslib.as_array(((ct.c_double*257)*641).in_dll(lib,'obs'))
        green=np.ctypeslib.as_array((ct.c_double*641).in_dll(lib,'gg'))
        return val,aux,wave,green
    return run

def compressed(v):
    return [(arb(float(t)),n) for t,n in Counter(v).items()]

def main():
    run=capture()
    h,p=impl.demo()
    b=2**29
    schedules=[
      ('demo',17,b,h,p),
      ('resonant',1,b,np.full(128,2.**-14),np.full(512,np.nextafter(1.,2.))),
      ('contrast',1,b,np.tile([.125,2.**-14],64),np.tile([np.nextafter(1.,2.),np.sqrt(b)*(1.-2.**-37)],256)),
      ('thin',b-1,b,np.array([.125]),np.array([np.nextafter(1.,2.)]))]
    roots=[(arb(2)**(arb(j)/8192)) for j in range(257)]
    phase=[(arb(3).atan()*j/256).sin() for j in range(257)]
    base=arb(2)**(arb(1)/16)
    for label,a,b,h,p in schedules:
        if len(sys.argv)>1 and label not in sys.argv[1:]: continue
        val,aux,wave,green=run(h,p,a,b)
        ph=compressed(p)
        hh=compressed(h)
        gmin=arb(2)**60000; wmin=arb(2)**60000
        floor=0
        xmax=arb(0)
        for i in range(641):
            rho=base**i
            z=acb(-4,3)*(rho/5)
            U=((a-z)/(b-z)).sqrt()
            g=arb(1)
            for pp,m in ph:
                g*=abs((1-pp*U)/(1+pp*U))**(2*m)
            obs=arb(float(green[i]))
            assert obs>g,(label,i,obs,g)
            if obs<arb(2)**-958: floor+=1
            gmin=gmin.min(obs/g-1)
            for j in range(257):
                d=roots[j]**i
                s=phase[j]
                w=arb(1)
                for t,n in hh:
                    q=t*d
                    A=1+q*q
                    B=q*s*2
                    w*=((A+B)/(A-B))**n
                obs=arb(float(wave[i,j]))
                assert obs>w,(label,i,j,obs,w)
                wmin=wmin.min(obs/w-1)
                xmax=xmax.max(g*w)
        assert arb(float(aux[1]))>xmax
        print(label,'certificate',val,'grid',wave.size,'floor rows',floor,
              'min relative slack wave',float(wmin),'green',float(gmin),
              'peak slack',float(arb(float(aux[1]))/xmax-1),flush=True)
if __name__=='__main__': main()
