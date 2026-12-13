"""All controls use the same exact dyadic source map and actual-field acceptance test."""
from block81 import *
import direct81,pd80
from scipy.sparse.linalg import splu

def init():
    prepare()
    direct81.prepare()


def candidate(checker,p):
    """The unverified C80 spatial recurrence on two simultaneous RHS."""
    t=tick()
    B=checker.B
    n,M=len(B),len(p)
    H,d=checker._template()
    st=direct81._stats()
    U,V=(np.empty((n,M,2),order='F') for _ in range(2))
    last=None
    for j,h in enumerate(p):
        if h!=last:
            start=tick()
            if last is not None:del lu
            lu=checker._factor(H,d,h,st)
            st['factor_ns']+=tick()-start
        inv2=1./(h*h)
        if not j:
            v=lu.solve(inv2*B)
            u=h*v
        else:
            x=lu.solve(inv2*(u+h*v))
            r=last/h
            v=((1.+r)/h)*(x-u)-r*v
            u=(1.+r)*x-r*u
        U[:,j,:]=u
        V[:,j,:]=v
        last=h
    t1=tick()
    del lu
    st['factor_ns']+=tick()-t1
    st.update(nsolve=2*M,solve_ns=tick()-t-st['factor_ns'])
    return U.reshape(n,2*M,order='F'),V.reshape(n,2*M,order='F'),st


class Control:
    def __init__(self,A,raw,h,l,upper,arm):
        t=tick()
        A=march79._stiffness(A)
        V,self.chart,_,_=lift(A,raw)
        self.arm=arm
        self.N=len(h)
        self.plan=p=direct81.fit(A,V,h,l,upper,cache=(arm=='cached'))
        st=dict(lifted=len(self.chart)==5,retained_bytes=p.stats['retained_bytes'],
                nfactor=p.stats['nfactor'],nsolve=0,factor_ns=p.stats['factor_ns'])
        if arm=='post':
            y=fast80.design(h,3)
            self.poles=y.poles[::-1].copy()
            self.u,self.v,x=candidate(p,self.poles)
            st.update(design=y.stats,design_ns=y.stats['total_ns'],M=len(self.poles),
                      nfactor=x['nfactor'],nsolve=x['nsolve'],factor_ns=x['factor_ns'],
                      retained_bytes=st['retained_bytes']+self.u.nbytes+self.v.nbytes+self.poles.nbytes)
        elif arm in ('pd2','pd3'):
            k=int(arm[-1])
            self.fb=z=pd80.Causal(A,V,h,alpha=2.**(-18 if k==2 else -13),k=k)
            st.update(nfactor=z.nfactor,nsolve=2*z.nblock,factor_ns=None,
                      retained_bytes=st['retained_bytes']+
                      sum(x.nbytes for x in (z.g,z.q,z.table,z.h)))
        else:require(arm in ('cached','stream'),'control')
        st['setup_ns']=tick()-t
        self.stats=st

    def close(self):
        return self.plan.close()

    def evaluate(self,C):
        t=tick()
        c,scale=map_history(self.chart,C,self.N)
        st=direct81._stats()
        st['chart_ns']=tick()-t
        fields=[]
        bound=0.
        if self.arm=='post':
            m=len(self.poles)
            coef=np.empty((2*m,self.N))
        for pair in np.split(c,len(c)//2):
            if self.arm in ('cached','stream'):
                q=self.plan.evaluate(pair.T)
                u,v=q.u,q.v
                val=q.bound
                for k in ('nfactor','factor_ns','nsolve','solve_ns','ncorrect','ncheck',
                          'nretry','nremarch','cert_ns','correction_ns','fallback_ns'):
                    st[k]+=q.stats[k]
            else:
                if self.arm=='post':
                    for i in range(2):
                        require(apply80.prepare().coeff80(m,self.N,self.plan.h,self.poles,
                               pair[i],coef[i*m:(i+1)*m])==0,'cell arithmetic')
                    u,v=self.u@coef,self.v@coef
                else:
                    x,y=self.fb(pair.T)
                    u,v=x.T,y.T
                u,v=np.asfortranarray(u),np.asfortranarray(v)
                tt=tick()
                val=direct81._check(self.plan,pair.T,u,v,st)
                st['cert_ns']+=tick()-tt
            fields.append((u,v))
            bound=max(bound,val) if np.isfinite(val) else np.inf
        u,v=(combine(col,scale) for col in zip(*fields))
        st.update(accepted=0.<=bound<=TOL,output_bytes=u.nbytes+v.nbytes,total_ns=tick()-t)
        st['nfailed']=int(not st['accepted'])
        for key in ('factor_bytes','peak_bytes','other_ns','ncorrection','nnz_factor','primary_ns'):
            st.pop(key,None)
        return NS(u=u,v=v,bound=bound,stats=st)


def build(d,mode):
    args=(d.A,d.B,d.h,d.l,d.upper)
    if mode=='uniform':return fit(*args,d=3)
    if mode=='plain':return fit(*args,d=3,rotate=False)
    return Control(*args,arm=mode)

