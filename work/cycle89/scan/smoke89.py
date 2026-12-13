"""Small development controls, independent Decimal recursion and comparisons."""
from pathlib import Path
from decimal import Decimal as D, localcontext
from concurrent.futures import ThreadPoolExecutor
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'cycle87'/'codec'))
import codec87,scan89

def dec(x):
    return D.from_float(float(x))

def check(h,b,Y,P,Q):
    # Use the original displacement boundary state x. Solve y=sqrt(R)z+B x/sqrt(R).
    with localcontext() as ctx:
        ctx.prec=100
        hs=list(map(dec,h))+[D(0)]
        b=dec(b)
        p=D(0)
        coeff=[]
        for j in reversed(range(len(h))):
            t,k=hs[j:j+2]
            f=2*t/(t+k)**2
            A=f*(1+b*b*k*k)
            B=f*(b*b*t*k-1)
            R=f*(1+b*b*t*t)+p
            coeff.append((t,k,B,R,R.sqrt()))
            p=A-B*B/R
        worst=D(0)
        observed=D(0)
        for i,row in enumerate(Y):
            x=den=err=D(0)
            for j,(t,k,B,R,r) in enumerate(reversed(coeff)):
                y=dec(row[j])
                z=(y-B*x/r)/r
                v=(z-x)/(t+k)
                u=x+t*v
                x=z
                den+=y*y
                err+=2*t*((v-dec(Q.v[i,j]))**2+b*b*(u-dec(Q.u[i,j]))**2)
                assert err.sqrt()<=dec(Q.rel)*den.sqrt()+dec(Q.floor)
                if den:
                    worst=max(worst,err.sqrt()/(dec(Q.rel)*den.sqrt()+dec(Q.floor)))
                    if den.sqrt()>D('1e-260'):
                        observed=max(observed,err.sqrt()/den.sqrt())
                else:
                    assert Q.u[i,j]==0. and Q.v[i,j]==0.
    return dict(N=len(h),b=float(b),blocks=Q.stats['blocks'],histories=len(Y),
                max_relative=float(observed),max_charge_fraction=float(worst))

def main():
    rng=np.random.default_rng(1989)
    codec87.prepare()
    scan89.prepare()
    with ThreadPoolExecutor(4) as pool:
        for N,b,W in [(1,1.,1),(7,64.,7),(17,16384.,4),(256,1.,4),(383,128.,3),(512,16384.,4)]:
            h=rng.uniform(2**-14,1/64,N)
            if N==256:h[:]=2**-14
            elif N==383:h[:]=np.resize([1/128,np.nextafter(1/128,1.),np.nextafter(1/128,0.)],N)
            elif b==16384.:h[:]=np.resize([2**-14,2**-6],N)
            P=codec87.fit(h,b,np.zeros(N,dtype=bool))
            Y=rng.uniform(-1.,1.,(7,N))
            Y[1,:N//2]=0.
            Y[2,:]=np.ldexp(Y[2],200)
            Y[3,:]=np.ldexp(Y[3],-1070)
            Y[4,:]=0.
            Y[5,:]=np.resize([1.,-1.],N)
            Y[6,:]=0.
            Y[6,0]=1.
            Q=scan89.decode(P,Y,pool,W)
            R=scan89.decode(P,Y,pool,1)
            S=P.decode(Y)
            assert np.array_equal(R.u,S.u) and np.array_equal(R.v,S.v)
            print(json.dumps(check(h,b,Y,P,Q)),flush=True)
        rejected=0
        for j,val in [(0,np.nan),(127,2**201),(256,np.inf),(511,-np.inf)]:
            Z=Y.copy();Z[1,j]=val
            try:
                scan89.decode(P,Z,pool,4)
            except ValueError:
                rejected+=1
        assert rejected==4
        print(json.dumps(dict(rejected=rejected)))
if __name__=='__main__':
    main()
