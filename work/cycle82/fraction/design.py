"""Development proposal only, standard precision and grid maxima."""
import numpy as np
import scipy.optimize as so
a=17.
b=2.**28
hs=np.geomspace(.0006,.03,96)
def growth(x,theta,h=hs):
    p=-2*np.log(h)
    def objective(xx,al):
        d=xx*al
        return np.arctanh(np.sin(.5*theta*al)[...,None]/np.cosh(.5*(d[...,None]-p))).sum(-1)
    al=np.linspace(0,1,101)
    g=objective(x[:,None],al)
    ix=np.argmax(g,axis=1)
    left=al[np.maximum(ix-1,0)]
    right=al[np.minimum(ix+1,100)]
    for _ in range(18):
        r=(left+right*2)/3;l=(left*2+right)/3
        greater=objective(x,l)>objective(x,r)
        left,right=np.where(greater,left,l),np.where(greater,r,right)
    return np.maximum(g.max(1),objective(x,(left+right)/2))
def green(x,theta,s):
    z=-np.exp(x+1j*theta)
    u=np.sqrt((a+z)/(b+z))
    v=np.sqrt((a+s)/(b+s))
    return np.arctanh(2*u.real[:,None]*v/(np.abs(u[:,None])**2+v**2))
def design(theta,target=25.,spacing=.5,h=hs,milp=False):
    x=np.r_[np.linspace(-5,np.log(b)+12,1201),60.]
    g=growth(x,theta,h)
    p=np.arange(1.,21.,spacing)
    M=green(x,theta,np.exp(p))
    c=np.ones(len(p))
    res=so.linprog(c,A_ub=-M,b_ub=-g-target)
    # cumulative rounding to nearest
    m0=res.x
    m=np.diff(np.r_[0,np.rint(m0.cumsum())])
    while (M@m-g).min()<target-.2:
        gap=M@m-g
        score=np.exp(-np.minimum(200,gap*2))
        m[np.argmax(score@M)]+=1
    if milp:
        res=so.milp(c,integrality=1,constraints=so.LinearConstraint(M,g+target,np.inf),options=dict(time_limit=1))
        if res.x is not None: m=res.x
    print('theta %.3f gmax %.1f high %.1f left %.1f LP %.2f k %d ngrp %d margin %.2f'%(theta,g.max(),g[-1],g[0],m0.sum(),m.sum(),np.count_nonzero(m>.1),(M@m-g).min()))
    return p,m
if __name__=='__main__':
    for t in (1.57,2.,2.5,2.7,2.9,3.,3.07):
        p,m=design(t)
        if t in (2.7,2.9): print(list(zip(p[m>0],m[m>0])))
