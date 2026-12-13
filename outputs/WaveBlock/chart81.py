"""Integer pair chart. All calls use exact dyadic lifting prior to a single rounding."""
from fractions import Fraction
import numpy as np


def require(ok, why):
    if not ok:
        raise ArithmeticError(why)


def lattice(B):
    require(type(B) is np.ndarray and B.ndim==2 and B.shape[1]==2 and
            2<=len(B)<=8192 and B.dtype==np.int64,'require a pair of int64 columns')
    a,b=B.T.tolist()
    x,y,z,w=1,0,0,1
    for _ in range(256):
        aa=sum(j*j for j in a)
        bb=sum(j*j for j in b)
        require(aa and bb,'dependent columns')
        if aa>bb:
            a,b=b,a
            x,y,z,w=y,x,w,z
            continue
        k=round(Fraction(sum(u*v for u,v in zip(a,b)), aa))
        if not k:break
        b=[v-k*u for u,v in zip(a,b)]
        y-=k*x
        w-=k*z
    else:
        raise ArithmeticError('lattice iteration cap')
    det=x*w-y*z
    require(abs(det)==1,'unimodular')
    d,e=[max(map(abs,col)).bit_length() for col in (a,b)]
    require(max(d,e)<=80 and all(int(float(v))==v for col in (a,b) for v in col),
            'reduced integer not represented exactly')
    D=((w*det)<<d,(-y*det)<<d,(-z*det)<<e,(x*det)<<e)
    require(max(map(abs,D))<=1<<80,'chart bound')
    require(all((w*u-z*v)*det==r and (x*v-y*u)*det==s
                for u,v,(r,s) in zip(a,b,B.tolist())), 'exact round trip')
    V=np.asfortranarray(np.array([a,b],float).T * np.array([2.**-d,2.**-e]))
    return V,D,(a,b),(d,e)


def binary(x):
    a,d=x.as_integer_ratio()
    return a<<(153-d.bit_length())


def map_history(D,C,N):
    require(type(C) is np.ndarray and C.dtype in (np.float64,np.complex128)
            and C.shape==(N,2),'history')
    a,b,d,e=D[:4]
    f=D[4] if len(D)==5 else 0
    columns=[]
    for component in ([C.real,C.imag] if C.dtype==np.complex128 else [C]):
        u=abs(component)
        require(((u==0.)|((u>=2.**-100)&(u<=2.**100))).all(),'history range')
        L,R=[],[]
        for s,t in component.tolist():
            i,j=binary(s),binary(t)
            L.append(a*i+b*j)
            R.append(d*i+e*j)
        columns.extend([L,R])
    shift=max(max(map(abs,col)) for col in columns).bit_length()
    require(shift<=392,'chart scale')
    m=1<<shift
    mat=np.array([[x/m for x in col] for col in columns])
    return mat,2.**(shift-152-f) if shift else 1.


def lift(A,B):
    """Two dyadic shears suggest stiffness-aligned axes. Check every stored entry."""
    original=lattice(B)
    V,D,W,d=original
    from scipy.linalg import eigh
    gram=V.T@V
    stiffness=V.T@(A@V)
    # No reliance on the accuracy of this proposal.
    try:
        x=eigh(stiffness,gram)[1][:,0]
    except (np.linalg.LinAlgError,ValueError):
        return original
    i=int(abs(x[1])>abs(x[0]))
    j=1-i
    alpha=x[j]/x[i]
    if not abs(alpha)<=1.:return original
    k=max(d)
    P=[u<<(k-d[i]) for u in W[i]]
    Q=[v<<(k-d[j]) for v in W[j]]
    g,h=D[2*i:2*i+2]
    r,t=D[2*j:2*j+2]
    for s in (18,12,8):
        a=round(float(alpha)*(1<<s))
        f=V[:,i]+(a*2.**-s)*V[:,j]
        beta=-(f@V[:,j])/(f@f)
        if not abs(beta)<=256.:continue
        b=round(float(beta)*(1<<s))
        X=[(u<<s)+a*v for u,v in zip(P,Q)]
        Z=[(v<<(2*s))+b*w for v,w in zip(Q,X)]
        dx=max(map(abs,X)).bit_length()
        dz=max(map(abs,Z)).bit_length()
        if min(dx,dz)<1 or max(dx,dz)>140:continue
        if not all(int(float(u))==u for col in (X,Z) for u in col):continue
        xz=sum(u*v for u,v in zip(X,Z))
        if 4*xz*xz>sum(u*u for u in X)*sum(v*v for v in Z):continue
        # Coordinates relative to (X/2^dx, Z/2^dz).
        y=[(g<<(2*s))+a*b*g-(b*r<<s),(h<<(2*s))+a*b*h-(b*t<<s),
           (r<<s)-a*g,(t<<s)-a*h]
        e=dx-k-3*s
        m=dz-k-3*s
        den=max(-e,-m,0)
        if den>50:continue
        L=tuple(v<<(z+den) for v,z in zip(y,(e,e,m,m)))
        if max(map(abs,L))>1<<138:continue
        p,q,u,v=L
        l=max(dx,dz)
        require(all(((a0*p<<(l-dx))+(b0*u<<(l-dz))==s0<<(den+l)) and
                    ((a0*q<<(l-dx))+(b0*v<<(l-dz))==t0<<(den+l))
                    for a0,b0,(s0,t0) in zip(X,Z,B.tolist())), 'lifted round trip')
        V=np.asfortranarray(np.array([X,Z],float).T*np.array([2.**-dx,2.**-dz]))
        return V,L+(den,),(X,Z),(dx,dz)
    return original
