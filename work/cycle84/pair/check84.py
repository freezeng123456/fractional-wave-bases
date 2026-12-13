"""Independent development checks. No held tests or parameter selection."""
from types import SimpleNamespace as NS
import numpy as np
from sites84 import A0,B0,arb,precision,prepare_sites,make_table
from flint import acb,arb_mat

def square(x):
    return x*x

def root_sign(x,P):
    # Use two separate complex Cayley factors. No angles or atan2.
    z=acb(0,((x-A0)/(B0-x)).sqrt())
    r=(1+z)/(1-z)
    for p in P:
        for a in (p,p.conjugate()):
            r*=(1+z*a)/(1-z*a)
    if r.real>0:
        return 1
    if r.real<0:
        return -1
    raise ArithmeticError('unresolved sign')

def refine(node,P):
    l,r=node.lower(),node.upper()
    sign=root_sign(l,P)
    assert sign!=root_sign(r,P)
    for _ in range(135):
        c=((l+r)/2).mid()
        if root_sign(c,P)==sign:
            l=c
        else:
            r=c
    return l.union(r)

def spatial(x,P):
    # Actual complex solve followed by two real updates, not used by sites84.
    n=(x-A0)/(B0-A0)
    w=1-n
    C,U=arb(1),arb(0)
    row=[C]
    scales=[arb(1)]
    den=arb(1)
    for p in P:
        u,v=p.real,p.imag
        K=2*u
        S=w+p*p*n
        z=(U+p*C)/S
        y=z.imag/v
        a=z.real+u*y
        Z=n*(a+y)
        row.extend((y-Z,Z))
        scales.extend(((2*K).sqrt(),(2*K*(u*u+v*v)).sqrt()))
        C-=2*K*n*a
        U+=2*K*w*y
        den*=square(S.real)+square(S.imag)
    return row,scales,den

def check(p):
    s=prepare_sites(p)
    sn=prepare_sites(p,normalized=True)
    m=len(s.nodes)
    P=[acb(z.real,z.imag) for z in p.tolist()]
    with precision(384):
        nodes=[refine(x,P) for x in s.nodes]
        assert all(sn.nodes[j].contains(x) for j,x in enumerate(nodes))
        rows,scale,Q=zip(*(spatial(x,P) for x in nodes))
        inv=arb_mat(rows).inv()
        maxdiff=0.
        orth=0.
        O=[]
        for i,row in enumerate(rows):
            z=[a*b for a,b in zip(row,scale[i])]
            nrm=sum(x*x for x in z).sqrt()
            O.append([x/nrm for x in z])
        for i in range(m):
            for j in range(m):
                for t,g in [(s,arb(1)),(sn,scale[j][i])]:
                    err=abs(inv[i,j]/g-arb(float(t.L[i,j]))-float(t.lo[i,j]))
                    assert err<arb(2)**-96
                    maxdiff=max(maxdiff,float(err.upper()))
                delta=abs(sum(a*b for a,b in zip(O[i],O[j]))-int(i==j))
                assert delta<arb(2)**-160
                orth=max(orth,float(delta.upper()))
        # Check C82's floating map against direct rational Lagrange products.
        grid=list(map(arb,[512,513,518,768,1024,1314,2047,2048]))
        mat,_,den=zip(*(spatial(x,P) for x in grid))
        C=np.array(mat,dtype=float)
        rad=[]
        for i,col in enumerate(zip(*mat)):
            norm=sum(square(a-float(b)) for a,b in zip(col,C[:,i])).upper().sqrt()
            rad.append(np.nextafter(float(norm.upper()),np.inf))
        plan=make_table(NS(C=C,radius=np.array(rad)),s)
        ratio=0.
        for j,x in enumerate(nodes):
            e2=arb(0)
            for k,t in enumerate(grid):
                val=Q[j]/den[k]
                for l,y in enumerate(nodes):
                    if l!=j:
                        val*=(t-y)/(x-y)
                e2+=square(val-float(plan.F[k,j]))
            assert e2<arb(float(plan.err[j]))**2
            ratio=max(ratio,float(e2.upper().sqrt().upper())/plan.err[j])
        print('pairs=%d split_error<=%.5g orth_defect<=%.5g cardinal_ratio=%.5g'%
              (len(P),maxdiff,orth,ratio))

if __name__=='__main__':
    for v in (np.array([1.+1j]),np.array([.01+16j,16.+.01j,.01+.01j,16.+16j]),
              np.repeat([1.25+1.2j,.875+.125j,.5+1.5j],3),
              np.repeat([.01+16j],8)):
        check(v)
