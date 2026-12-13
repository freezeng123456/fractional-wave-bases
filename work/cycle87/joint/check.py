"""Independent rational prefix Gram and one-slot LP checks. Python standard library only."""
from fractions import Fraction as Q

def mat(m,n,entry):
    return [[Q(entry(i,j)) for j in range(n)] for i in range(m)]

def diag(v):
    return mat(len(v),len(v),lambda i,j:v[i] if i==j else 0)

def tr(A): return list(map(list,zip(*A)))

def mul(A,B):
    assert len(A[0])==len(B)
    return [[sum(a*b for a,b in zip(row,col)) for col in tr(B)] for row in A]

def lin(A,B,t=1):
    assert len(A)==len(B) and len(A[0])==len(B[0])
    return [[a+t*b for a,b in zip(r,s)] for r,s in zip(A,B)]

def inv(A):
    n=len(A)
    U=[a+e for a,e in zip(A,diag([1]*n))]
    for i in range(n):
        v=U[i][i]
        assert v>0
        U[i]=[x/v for x in U[i]]
        for j in range(n):
            if i!=j: U[j]=[x-U[j][i]*y for x,y in zip(U[j],U[i])]
    return [row[n:] for row in U]

def psd_rank(A):
    assert A==tr(A)
    r=0
    while A:
        v=A[0][0]
        assert v>=0
        if v==0:
            assert not any(A[0])
            A=[row[1:] for row in A[1:]]
        else:
            r+=1
            A=[[x-row[0]*y/v for x,y in zip(row[1:],A[0][1:])] for row in A[1:]]
    return r

def form(X,A): return mul(tr(X),mul(A,X))

def lp(h,q,d):
    """Compute lambda and full no-slot ratio by scalar recurrences."""
    rows=[(2*t*(1+q*k*k)/(t+k)**2,2*t*(q*t*k-1)/(t+k)**2,
           2*t*(1+q*t*t)/(t+k)**2) for t,k in zip(h,h[1:]+[0])]
    f=[rows[0][2]]
    for a,b,c in rows[1:]: f.append(c-b*b/(a+f[-1]))
    a,b,c=rows[-1]
    M=a-b*b/c
    p,L,W,m=0,1,0,M
    lam=[]; ratios=[]
    for i in range(len(h)-2,-1,-1):
        S=d*f[i]-p
        assert S>0
        lam.append(M*(L**2/S-W)-1)
        ratios.append(m/f[i])
        assert (lam[-1]>0)==(ratios[-1]>d)
        a,b,c=rows[i]
        m=a-b*b/(c+m)
        p,L,W=a-b*b/(c+p),-b*L/(c+p),W+L*L/(c+p)
    return lam[::-1],ratios[::-1],M,[d*x for x in f[:-1]]

def check(h,q,D,u):
    h=list(map(Q,h)); q=list(map(Q,q))
    n=len(q); N=len(h); I=diag([1]*n)
    lam,ratios,M,F=zip(*(lp(h,a,D-1) for a in q))
    p=[Q(x*x,sum(y*y for y in u)) for x in u]
    print('steps',*map(str,h),'q',*map(str,q),'D',D,'p',*map(str,p))
    for l,r in zip(tr(lam),tr(ratios)):
        print('  lambda',*map(str,l),'  ratio',*(f'{float(x):.6f}' for x in r))
        assert sum(x>0 for x in l)==1 and all(l)
        assert sum(a/b for a,b in zip(p,l))>0
    assert all(max(x)>D-1 for x in ratios)
    # Congruence on every mode by M^{-1/2} keeps all Gram matrices rational.
    R=[None]*(N+1)
    R[N]=diag([0]*n)
    R[N-1]=lin(I,mat(n,n,lambda i,j:Q(u[i]*u[j],sum(a*a for a in u))),-1)
    for j in range(N-2,0,-1):
        t,k=h[j],h[j+1]
        s=[2*t/(t+k)**2/x for x in M]
        A=diag([z*(1+a*k*k) for z,a in zip(s,q)])
        B=diag([z*(a*t*k-1) for z,a in zip(s,q)])
        C=diag([z*(1+a*t*t) for z,a in zip(s,q)])
        R[j]=lin(A,form(B,inv(lin(C,R[j+1]))),-1)
    # Direct velocity-space Gram, with zero padding to full history.
    U=V=mat(n,n*N,lambda i,j:0)
    E=G=diag([0]*(n*N))
    ranks=[]
    for j,(t,k) in enumerate(zip(h,h[1:]+[0])):
        prev=V
        V=mat(n,n*N,lambda a,b:b==j*n+a)
        U=lin(U,lin(prev,V),t)
        Z=lin(U,V,k)
        E=lin(E,lin(form(V,diag([1/x for x in M])),
                    form(U,diag([a/x for a,x in zip(q,M)]))),2*t)
        old=G
        G=lin(E,form(Z,R[j+1]))
        ranks.append(psd_rank(lin(G,old,-1)))
        assert psd_rank(lin(G,E,-1))<=n
        assert psd_rank(lin(lin(E,E,D-1),G,-1))==n*(j+1)
    print('  incremental ranks',*ranks)
    assert ranks==[n]*(N-1)+[n+1]
    return M,F,lam,R

if __name__=='__main__':
    M,F,lam,R=check([Q(1,2),1,4],[Q(1,4),16],Q(7,2),[2,-1])
    assert M==(Q(2,5),Q(128,257))
    assert tr(F)==[[Q(85,72),Q(50,9)],[Q(1,4),Q(1570,2563)]]
    assert sum(M[i]*R[2][i][i]/F[i][1] for i in range(2))==Q(195784,201745)
    assert mul(diag(M),R[1])==diag([Q(2,5),Q(205600,45721)])
    assert lam[0][1]/(lam[0][1]-lam[1][1])==Q(40349,52920)
    assert lam[0][0]/(lam[0][0]-lam[1][0])==Q(72217,79380)
    check([1,3,6,24],[11,Q(1,13),Q(1,144)],Q(19,4),[1,1,1])
