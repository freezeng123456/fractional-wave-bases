"""Diagnostic of broad transfer, on the two previously public C82 grids."""
from pathlib import Path
import sys,math,json
BASE=Path(__file__).resolve().parents[3]
for p in (BASE/'outputs'/'FracWave',BASE/'work'/'cycle87'/'codec'):
    sys.path.insert(0,str(p))
import wave82 as w, bench82 as b, transfer82 as tr, codec87 as c
import numpy as np
from fractions import Fraction

def dense_gain(h,Q):
    M=np.tril(Q.copy())
    M[:,:-1]+=M[:,1:]
    S=M*np.sqrt(h[:,None]/h)
    return float(np.linalg.norm(S,ord=2))

def probe(h,upper,ab,nodes,fields,grid,analytic):
    N=len(h)
    F0=np.array([x.norm for x in fields])
    E0=np.array([x.err for x in fields])
    rho,waves=tr.envelope(h,nodes,ab,upper)
    def influence(vectors):return (rho*(waves@vectors.T).transpose(0,2,1)).sum(axis=1)
    E=tr.gain(h,influence(E0))
    F=tr.gain(h,influence(F0))
    d=2*len(nodes)+3
    for al in b.ORDERS+(Fraction(0),):
        nr=min(15,int(al*16))
        fr=float(al)
        # Diagnostics only. This script does not return certificates.
        low=17**(fr/2); top=upper**(fr/2)
        om=w.frequencies(nodes,al)[:,0]
        codec=c.fit(h,float(top),np.zeros(N,bool))
        Ga=codec.amp(float(low)); Gb=codec.amp(float(top))
        extra=codec.decode_rel*(Ga*(1+analytic+E[nr]))
        mu=ab[:,:,1]/ab[:,:,0]
        rho0=np.sqrt((ab[:,:,0,None]*(1+h**2*(mu**fr)[:,:,None])).min(axis=0))
        D=1/np.sqrt(1+(h[None,:]*om[:,None])**2)
        Z=(F0.T@rho0)*D
        am=np.sqrt((codec.enc[:,0]**2+codec.enc[:,2]**2)/(2*h))
        ap=np.sqrt((codec.enc[:,1]**2+codec.enc[:,3]**2)/(2*h))
        A=np.sqrt(am[:,None]**2+(ap[:,None]/om)**2)
        g=np.sqrt(am**2+(ap/top)**2)
        M=A@Z
        R=am[:,None]*Z.sum(axis=0)+ap[:,None]*((1/om)@Z)
        H=g[:,None]*(np.maximum(1.,top/om)@Z)
        term=3*N+8.3+d
        T=(3*(np.arange(N)[:,None]-np.arange(N))+12+d)
        C=w.U*term
        floor=analytic+E[nr]+extra+1.e-12
        B0=floor+C*F[nr]*Ga
        B1=floor+C*F[nr]*Gb
        B2=floor+C*dense_gain(h,g[:,None]*influence(F0)[nr])
        B3=floor+C*dense_gain(h,H)
        B4=floor+C*dense_gain(h,M)
        B5=floor+w.U*dense_gain(h,T*M)
        B6=floor+w.U*dense_gain(h,T*R)
        print(json.dumps(dict(grid=grid,al=str(al),N=N,K=len(nodes),low=low,b=top,Ga=Ga,Gb=Gb,E=E[nr],
                              F=F[nr],decoder=extra,floor=floor,orig=B0,band=B1,row=B2,direct=B3,site=B4,age=B5,split=B6)))
def main():
    w.prepare(); c.prepare()
    for i in [0,1]:
        data=b.data(i); h=data.h; U=data.upper
        src=w.lift(data.A,data.B)
        p=w.parameters(); sites=w.bank82.prepare_sites(p)
        orbits,_=w.pair(data.A,src[0],p)
        fields=[w.make_table(orb,sites) for orb in orbits]
        ab=tr.moments(data.A,h,src,sites.nodes,fields,True)
        analytic=w.contour82.verify(h,p,w.A0,w.B0)
        probe(h,U,ab,sites.nodes,fields,i,analytic)
if __name__=='__main__':main()
