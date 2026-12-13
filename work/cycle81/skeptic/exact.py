"""Exact, independent tests for the block wave certificate. No held inputs."""
from fractions import Fraction as Q
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'outputs'/'WaveBlock'))
from chart81 import lattice, map_history
from dual81 import columns, gain
from scipy.sparse import csr_matrix

def qarray(rows):
    return np.array([[Q(x) for x in r] for r in rows],dtype=object)

def zero(n,m):
    return np.full((n,m),Q(0))

def eye(n):
    return np.diag([Q(1)]*n)

def inv(A):
    n=len(A)
    U=np.hstack((A,eye(n)))
    for i in range(n):
        k=next(j for j in range(i,n) if U[j,i])
        U[[i,k]]=U[[k,i]]
        U[i] /= U[i,i]
        for j in range(n):
            if j!=i:
                U[j] -= U[j,i]*U[i]
    assert np.array_equal(U[:,:n],eye(n))
    return U[:,n:]

def check_psd(A):
    assert np.array_equal(A,A.T)
    while len(A):
        d=A[0,0]
        assert d>=0
        if d:
            A=A[1:,1:]-(A[1:,:1]@A[:1,1:])/d
        else:
            assert not any(A[0])
            A=A[1:,1:]

def diag(x):
    return np.diag(list(x))*Q(1)

def gain2(steps, A, z):
    N=len(steps)
    tau=[2*t for t in steps]
    w=[sum(tau[j:])/t for j,t in enumerate(steps)]
    p=(z.T@z)[0,0]
    b=(z.T@A@z)[0,0]
    d=[w[j]*(p+t*t*b) for j,t in enumerate(steps)]+[Q(0)]
    # Adjacency proof via a positive matrix and row sums.
    g=max(((1+(j>0))*d[j]+2*d[j+1])/tau[j] for j in range(N))
    # Second version is the exact tridiagonal row Gram, up to diagonal similarity.
    K=zero(N,N)
    for j,t in enumerate(steps):
        K[j,j]=(p+t*t*b)*(1/tau[j]+(1/tau[j-1] if j else 0))
        if j:
            K[j,j-1]=K[j-1,j]=(steps[j-1]*t*b-p)/tau[j-1]
    # Perron upper certificate via a positive vector under diagonal similarity.
    # Identity is added only if the leading eigenvalue has a second ± partner.
    H=abs(K)@diag(w)
    v=qarray([[1]]*N)
    for _ in range(8):
        v=H@v
    t=max((H@v/v).ravel())
    check_psd(diag(t/u for u in w)-K)
    return g,t

def dual_check(A,V,raw,exp,steps):
    B=qarray(V.tolist())
    C=csr_matrix(np.array(A,float))
    data=[]
    exact=[]
    for T in [V,np.array(inv(eye(len(A))+A/64)@B,float),np.array(B@qarray([[1,-1],[1,-1+2.**-20]]),float)]:
        D=columns(C,raw,exp,T)
        if D is None:
            continue
        W=qarray(np.rint((T/np.max(abs(T),axis=0))*2**22).astype(np.int64).tolist())
        Z=W@inv(B.T@W)
        d=[[p,q] for p,q in zip(np.diag(Z.T@Z),np.diag(Z.T@A@Z))]
        assert np.array_equal(D,np.array(d,float))
        exact.append(d)
        data.append(D)
    out=gain(np.array(steps,float),data)
    for k,G in enumerate(out):
        N=len(steps)
        tau=[2*t for t in steps]
        J=eye(N)
        for j in range(1,N):
            J[j,j-1]=Q(1)
        for a,g in enumerate(G.tolist()):
            candidates=exact if k==len(exact) else [exact[k]]
            w=[min(d[a][0]+t*t*d[a][1] for d in candidates)*sum(tau[j:])/t for j,t in enumerate(steps)]
            check_psd(Q(g)**2*diag(tau)-J.T@diag(w)@J)
    print('exact dual/Collatz PSD inequalities',2*len(out))

def check(A,raw,steps,poles,ref):
    n=len(A)
    N=len(steps)
    M=len(poles)
    # Map every original coefficient direction through the exact integer chart.
    V,D,reduced,exp=lattice(np.array(raw,dtype=np.int64))
    dual_check(qarray(A),V,reduced,exp,steps)
    V=qarray(V.tolist())
    D=qarray([D[:2],D[2:]])
    assert np.array_equal(V@D,qarray(raw))
    check_psd(V.T@V-eye(2)/8)
    A=qarray(A)
    check_psd(A-eye(n))
    Z=V@inv(V.T@V)
    assert np.array_equal(Z.T@V,eye(2))
    g=[gain2(steps,A,Z[:,a:a+1]) for a in range(2)]
    L=np.block([[zero(n,n),eye(n)],[-A,zero(n,n)]])
    H=np.block([[A,zero(n,n)],[zero(n,n),eye(n)]])
    B=np.vstack((zero(n,2),V))
    # Direct map from 2N real original source coordinates to any prefix field.
    J=eye(2*n)
    X=[zero(2*n,2*N)]
    Y=[]
    for j,h in enumerate(steps):
        y=2*h*D@eye(2*N)[2*j:2*j+2]
        Y.append(y)
        X.append(inv(J-h*L)@((J+h*L)@X[-1]+B@y))
    S=zero(N,N)
    for j in range(1,N):
        S[j,j-1]=Q(1)
    b=diag((h-ref)/(h+ref) for h in steps)
    R=inv(eye(N)+b@S)@(b+S)
    C=eye(N)
    U=(J+ref*L)@inv(J-ref*L)
    P=J
    approx=[zero(2*n,2*N) for _ in range(N)]
    mass=[[zero(2*N,2*N) for a in range(2)] for _ in range(N)]
    y0=Y
    for p in poles:
        s=(p-ref)/(p+ref)
        Qp=inv(J-p*L)
        assert np.array_equal(Qp,(1-s)*inv(J-s*U)@inv(J-ref*L))
        C=(R-s*eye(N))@inv(eye(N)-s*R)@C
        d=zero(2,2*N)
        yn=[]
        dlist=[]
        for j,h in enumerate(steps):
            q=(h-p)/(h+p)
            a=q*(y0[j]+d)
            d,a=y0[j]-a,d+a
            yn.append(a)
            dlist.append(d)
            approx[j]+=Qp@P@B@d
            for a in range(2):
                da=d[a:a+1]
                mass[j][a]+=da.T@da/p
        # Each channel's emitted scalar wave coincides with the normalized projection.
        for a in range(2):
            v=inv(eye(N)+b@S)@(eye(N)-b)@np.vstack([y[a] for y in y0])
            assert np.array_equal(np.vstack([d[a] for d in dlist]),(1+s)*inv(eye(N)-s*R)@v)
        y0=yn
        P=(2*Qp-J)@P
    assert np.array_equal(P.T@H@P,H)
    # Weighted Frobenius upper test for projection. Handles all histories at once.
    f2=sum(steps[j]/steps[k]*C[j,k]**2 for j in range(N) for k in range(N))
    full=zero(2*N,2*N)
    rem=zero(2*N,2*N)
    seen=[zero(2*N,2*N) for _ in range(2)]
    for j,h in enumerate(steps):
        step_error=X[j+1]-approx[j]
        assert np.array_equal(step_error, P@sum((C[j,k]*X[k+1] for k in range(N)),zero(2*n,2*N)))
        full+=2*h*X[j+1].T@H@X[j+1]
        rem+=2*h*step_error.T@H@step_error
        check_psd(f2*full-rem)
        for a in range(2):
            seen[a]+=2*h*mass[j][a]
            for scale in g[a]:
                check_psd(scale*full-seen[a])
    print("N M ref projection_F^2 g2old/g2new",N,M,ref,float(f2),*(float(o/t) for o,t in g))

def chart_check():
    # Full dynamic range, exact cancellation, ordinary and complex data.
    examples=[
        [[2**51, 2**51-1],[2**51+1,2**51],[0,0]],
        [[2**55,2**55+1],[2**55,2**55+1],[1,1]],
        [[2**48,2**48],[2**48,2**48+1],[2**48,2**48]],
        [[2**62,0],[0,2**62],[0,0]]]
    for raw in examples:
        V,D,_,_=lattice(np.array(raw,dtype=np.int64))
        V=qarray(V.tolist())
        check_psd(V.T@V-eye(2)/8)
        C=np.array([[2.**-100,-2.**-100],[2.**100,-2.**100],[1.,-np.nextafter(1.,2.)],[0.,0.]])
        H=np.ascontiguousarray(C+1j*C[::-1])
        for X in [C,H]:
            mat,scale=map_history(D,X,4)
            for k,part in enumerate([X.real,X.imag] if np.iscomplexobj(X) else [X]):
                exact=qarray([D[:2],D[2:]])@qarray(part.tolist()).T/Q(scale)
                assert np.array_equal(V@exact*Q(scale),qarray(raw)@qarray(part.tolist()).T)
                assert np.array_equal(mat[2*k:2*k+2],np.array(exact,float))
                assert all(not x or 2.**-334<=abs(x)<=1 for x in mat.ravel())
        print('exact chart passed',max(abs(t) for t in D).bit_length(),'bits')
    for invalid in [2.**-101,2.**101,np.nan,np.inf]:
        try: map_history(D,np.array([[invalid,1.]]),1)
        except ArithmeticError: pass
        else: raise AssertionError('invalid allowed')
    # Generic global dropping has no all-prefix guarantee. This does not belong
    # to the supported history contract.
    assert 0<Q(1,2**710)<Q(1,2**700)
    print("outside chart c=(2^-710,1): global floor 2^-700 loses first prefix exactly")

if __name__=='__main__':
    chart_check()
    a=2**26-1
    A=[[a+1,-a,0],[-a,a+2,-1],[0,-1,2]]
    b=2**48
    raw=[[b,b],[b,b+1],[b,b]]
    t=[Q(1,64),Q(1,32),Q(1,2048),Q(1,256)]
    check(A,raw,t,[t[2],t[0],t[3],t[1]],Q(1,128))
    check(A,raw,t,[Q(3,256),Q(3,256),Q(1,1024),Q(5,256),Q(5,256)],Q(1,1024))
    check([[64,0],[0,64]],[[1,0],[0,1]],[Q(1,8)]*5,[Q(1,8)]*3,Q(1,128))
