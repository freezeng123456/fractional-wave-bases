"""Untrusted pole selection, all-orders h<=1/64. Use ellipse84 for acceptance."""
import numpy as np
from scipy.optimize import minimize, linprog
from types import SimpleNamespace as NS
from math import pi
from time import process_time as tic
import json
L,H=512.,2048.
c,d=(L+H)/2,(H-L)/2

def target(h,tau,y,scale=1):
    R=np.exp(tau)
    D=c-d*np.cosh(tau)
    z=c-d*np.cos(y-1j*tau)
    m=np.abs(z)
    w=np.sqrt(2)*np.abs(z.imag)/np.sqrt(m+z.real)
    h0,h1=min(h),max(h)
    g=np.zeros(len(y))
    for hj,count in zip(*np.unique(h,return_counts=True)):
        g+=count*np.arctanh(hj*w/(1+hj**2*m))
    if scale!=1:
        from scipy.optimize import brentq
        q=brentq(lambda x:x*np.tanh(x+np.log(h1))-1,1.,15.)
        speed=q/np.cosh(q+np.log(h1))
        g=len(h)*np.arctanh(speed*np.abs(np.angle(z))/np.log(scale*m))
    pref=2*d*np.sqrt(scale)*np.cosh(tau)*np.sqrt(2)*len(h)*h1*(1+np.sqrt(h1/h0))/np.sqrt(D)/(1.-R**-2)
    return g+np.log(pref)-tau

def gain(a,R,z):
    return .5*np.log1p((R**2-1.)*(1-np.abs(a)**2)/np.maximum(np.abs(1-np.conjugate(a)*R*z)**2,1.e-150))

def single(h,kind,eps=2.5e-7,m=512,scale=1):
    yz=np.linspace(0,pi,m+1)
    z=np.exp(1j*yz)
    def fun(x):
        tau=x[0]
        a=(x[1] if len(x)>1 else 0.)+(1j*x[2] if len(x)>2 else 0.)
        R=np.exp(tau)
        f=gain(a,R,z)
        if kind=='pair':f=(f+gain(np.conj(a),R,z))*.5
        return np.max((target(h,tau,yz,scale)-np.log(eps))/f)
    bounds=[(.08,1.06)]
    if kind!='poly':bounds+=[(0.,.331)]
    if kind=='pair':bounds+=[(.01,.85)]
    init=[[.55,.12,.45],[.9,.09,.28],[.55,.15,.61],[.25,.18,.74]]
    trial=[minimize(fun,a[:len(bounds)],method='Nelder-Mead',bounds=bounds,
                   options=dict(maxiter=450,xatol=.00001,fatol=.0001)) for a in init[:4 if kind=='pair' else 1]]
    res=min(trial,key=lambda r:r.fun)
    tau=res.x[0]
    a=(res.x[1] if kind!='poly' else 0.)+(1j*res.x[2] if kind=='pair' else 0.)
    p=(1+a)/(1-a)
    n=int(np.ceil(res.fun/(2 if kind=='pair' else 1)))
    return NS(tau=tau,k=n*(2 if kind=='pair' else 1),p=np.full(n,p),opt=res.fun)

def multi(h,eps=2.5e-7,m=240,scale=1):
    yz=np.linspace(0,pi,m+1)
    z=np.exp(1j*yz[:,None])
    variants=[]
    for tau in np.arange(.20,1.061,.06):
        R=np.exp(tau)
        aa=np.exp(-np.array([tau+.08,1.32*tau,1.9*tau,2.6*tau])[:,None]+
                 1j*np.linspace(.09,pi-.09,46)).ravel()
        pp=(1+aa)/(1-aa)
        aa=aa[(pp.imag>=.012)&(pp.imag<=14)&(pp.real>=.012)&(pp.real<=14)]
        ker=gain(aa,R,z)+gain(aa.conj(),R,z)
        rhs=target(h,tau,yz,scale)-np.log(eps)
        lp=linprog(np.ones(len(aa)),A_ub=-ker,b_ub=-rhs,bounds=(0,None),method='highs')
        if not lp.success:continue
        sel=np.flatnonzero(lp.x>1.e-7)
        # Circle the largest deficits, then remove individually superfluous pairs.
        w=np.floor(lp.x+1.e-8).astype(int)
        while max(rhs-ker@w)>0:
            loss=rhs-ker@w
            j=sel[np.argmin(np.max(loss[:,None]-ker[:,sel],axis=0))]
            w[j]+=1
        for j in sel[np.argsort(lp.x[sel])]:
            while w[j] and max(rhs-ker@w+ker[:,j])<=0:
                w[j]-=1
        p=(1+aa)/(1-aa)
        variants.append(NS(k=2*sum(w),p=np.repeat(p,w),tau=tau,opt=2*lp.fun))
    return min(variants,key=lambda a:(a.k+len(set(a.p))*1.5,a.opt))

def short(k,q):
    return dict(kind=k,tau=q.tau,R=np.exp(q.tau),k=int(q.k),opt=q.opt,
        params=[[p.real,p.imag,int(np.sum(q.p==p))] for p in dict.fromkeys(q.p.tolist())])

if __name__=='__main__':
    for scale in [1,65536]:
      for N in [128,512,1024,1536]:
        h=np.full(N,1/64.)
        for kind in ('poly','real','pair','multi'):
            now=tic()
            q=multi(h,scale=scale) if kind=='multi' else single(h,kind,scale=scale)
            r=dict(scale=scale,N=N,**short(kind,q),cpu_s=tic()-now)
            print(json.dumps(r),flush=True)

