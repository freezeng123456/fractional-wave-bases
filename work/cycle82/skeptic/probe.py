import numpy as np
def design(N,m,configs):
    x=np.linspace(np.log(17),28*np.log(2),32769)
    a=np.array([a for a,p in configs])[:,None]
    p=np.array([p for a,p in configs])[:,None]
    rate=a/(2*np.cosh(a*x[None,:]/2-p*np.log(2)))
    r=rate.max(0)
    s=np.r_[0,np.cumsum((r[1:]+r[:-1])/2)*(x[1]-x[0])]
    d=np.rint(np.exp(np.interp(np.linspace(.1,m-.1,m)/m*s[-1],s,x))).astype(int)
    d=np.maximum.accumulate(d-np.arange(m))+np.arange(m)
    return d
def candidate(N,d,configs):
    x=np.log(d)
    a=np.array([a for a,p in configs])[:,None]
    p=np.array([p for a,p in configs])[:,None]
    t=2*np.arctan(np.exp(a*x[None,:]/2-p*np.log(2)))
    c=np.cos(t/2)
    Y=np.hstack([np.cos(tt[:,None]*(np.arange(N)+.5))*cc[:,None] for tt,cc in zip(t,c)])
    u,s,v=np.linalg.svd(Y,full_matrices=False)
    R=(v.T/s)@u.T
    return s[-1],np.linalg.norm(R,'fro')*np.sqrt(N*np.sum(c*c)),R
A=[(a/8,6) for a in range(4,9)]
B=[(1,i) for i in range(3,15)]
C=[(a/16,6) for a in range(8,17)]
D=[(1,i) for i in range(3,10)]
if __name__=='__main__':
 for N in (32,64,128):
  for cfg,start in [(A,1.5),(B,2.5),(C,1.5),(D,2)]:
   for fac in (start,start+.125,start+.25,start+.5,start+.75):
    m=int(N*fac)
    d=design(N,m,cfg)
    s,g,_=candidate(N,d,cfg)
    print(N,len(cfg),m,round(fac,2),'%.2g %.2g'%(s,g*1e-6),d[0],d[-1])
