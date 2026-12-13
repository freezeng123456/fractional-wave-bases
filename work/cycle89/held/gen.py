"""Independent C89 data construction and input checks."""
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

ROOT = Path(__file__).resolve().parent
SHAPE = ((35,25), (37,27), (39,27))
M = 256
START = (37, 51, 43)
JUMP = (189, 207, 173)


def edge(case, x, y, axis, r):
    if case == 0:
        # A forked branch and a resistive neighboring strip.
        distance = min(abs(3*y-x-8), abs(y+x-10) if x>2 else 500)
        if distance <= 5:
            return 190
        if distance <= 10:
            return 1
        hot = ((x+2*y+7)//11 + (3*x-y)//16 + axis)%5 == 0
    elif case == 1:
        # Conductive inclusions with thin insulating rims.
        distance = min((x+15)**2+2*(y-7)**2, 2*(x-8)**2+(y+10)**2,
                       (x-24)**2+(y-11)**2)
        if distance < 72:
            return 190
        if distance < 124:
            return 1
        hot = ((x-y+6)//10 + 3*((x+y+15)//11))%6 <= 1
    else:
        # A diagonal mesh with a horizontal break and two narrow bridges.
        inside = min((x+y+3)%19, (x-y-8)%23) < 4
        if -6 <= y <= -2 and abs(x-9)>2 and abs(x+20)>3:
            return 1
        if inside:
            return 190
        hot = ((2*x+y)//14 + (x-3*y)//12 + 2*axis)%7 <= 1
    return 148+r%43 if hot else 2+r%22


def graph(case):
    nx,ny = SHAPE[case]
    n = nx*ny
    rng = np.random.Generator(np.random.PCG64(894320300+case))
    rows = [(i,i,512) for i in range(n)]
    for i in range(n):
        y,x = divmod(i,nx)
        for dx,dy in ((1,0),(0,1)):
            if x+dx == nx or y+dy == ny:
                continue
            j = i+dx+dy*nx
            w = edge(case,2*x+dx+1-nx,2*y+dy+1-ny,dy,int(rng.integers(2**30)))
            rows.extend(((i,i,w),(j,j,w),(i,j,-w),(j,i,-w)))
    i,j,w = np.array(rows,dtype=np.int64).T
    a = coo_matrix((w,(i,j)),shape=(n,n)).tocsr()
    a.sum_duplicates()
    a.sort_indices()
    return a


def sources(case):
    nx,ny = SHAPE[case]
    y,x = np.divmod(np.arange(nx*ny,dtype=np.int64),nx)
    x -= nx//2 + (3,-4,1)[case]
    y -= ny//2 + (-3,2,-1)[case]
    u = np.maximum(0, 25+case - (1+case)*x*x - (3-case)*y*y)**2 * 2**42
    dy = y - (1,-2,2)[case]
    dx = (5,4,3)[case]
    d = np.maximum(0,6-(x-dx)**2-dy**2)-np.maximum(0,6-(x+dx)**2-dy**2)
    return np.column_stack((u,u+d))


def irregular(h):
    return all(np.any(h[p:]!=h[:-p]) for p in range(1,M))


def schedule(case):
    if case == 0:
        return np.full(M,2.**-6)
    rng = np.random.Generator(np.random.PCG64(899114808+case))
    if case == 1:
        v = np.ldexp(np.array([64,69,77,82,93,107,119,133,144,168,194,215,242,256],float),-14)
        h = np.resize(v,M)
        while True:
            rng.shuffle(h)
            if irregular(h):
                return h
    v = np.ldexp(np.array([128,131,137,144,149,154,27835,28341,29443,30701,32059,32768],float),-21)
    h = np.empty(M)
    while True:
        h[0::2] = rng.permutation(np.resize(v[:6],M//2))
        h[1::2] = rng.permutation(np.resize(v[6:],M//2))
        if irregular(h):
            return h


def histories(case,h):
    # Smooth polynomials in scaled physical midpoint time.
    c = np.zeros((3,M,2),dtype=np.float64)
    t = (2*np.cumsum(h)-h)/(2*h.sum())
    c[0,:,0] = 0.73+0.05*case + t*(1-t)*(1.2-2*t)
    c[0,:,1] = 0.28+0.09*case + t*(0.6+t*(1.1-1.53*t))
    j = np.arange(M)
    z = np.ldexp(135.+((j*j+17*j+11*case)%111),-8)
    sign = np.where(((3*j+case)%7)<3,-1.,1.)
    c[1,:,0] = sign*z
    c[1,:,1] = -sign*z + np.ldexp(np.where((j+case)%2,1.,-1.),-52+((j+2*case)%3))
    c[2,START[case]:JUMP[case]] = np.ldexp([1.,-1.],-70)
    c[2,JUMP[case]:] = np.ldexp([1.,-1.],70)
    return c


def check(case,path):
    nx,ny = SHAPE[case]
    n = nx*ny
    assert 850<=n<=1100
    with np.load(path,allow_pickle=False) as z:
        assert set(z.files)=={'data','indices','indptr','B','C','h'}
        a = csr_matrix((z['data'],z['indices'],z['indptr']),shape=(n,n))
        B,C,h = z['B'],z['C'],z['h']
    assert a.dtype==np.int64 and a.has_canonical_format and (a-a.T).nnz==0
    assert a.nnz==n+2*((nx-1)*ny+(ny-1)*nx) and np.max(np.diff(a.indptr))==5
    assert np.all(a.sum(axis=1)==512) and np.max(abs(a).sum(axis=1))<=2032
    r,s = a.nonzero()
    p,q = r[r<s],s[r<s]
    assert np.all(((q-p==1)&(q//nx==p//nx))|(q-p==nx))
    w = -np.asarray(a[p,q]).ravel()
    assert w.min()==1 and w.max()==190
    assert np.any(np.ptp(w[q-p==1].reshape(ny,nx-1),axis=0))
    assert np.any(np.ptp(w[q-p==nx].reshape(ny-1,nx),axis=1))
    assert B.dtype==np.int64 and B.shape==(n,2) and np.max(abs(B))<2**52
    u = B[:,0]
    d = B[:,1]-u
    assert 0<np.max(abs(d))<=6 and np.any((u!=0)&(d!=0))
    assert sum(int(v)*int(a) for v,a in zip(u,d))==0
    assert 10**28*sum(int(a)**2 for a in d)<sum(int(v)**2 for v in u)
    assert C.dtype==np.float64 and C.shape==(3,M,2) and (C[0]>0).all()
    z = np.abs(C[C!=0])
    assert np.all((2.**-100<=z)&(z<=2.**100))
    rem = C[1].sum(axis=1)
    assert np.all((2.**-52<=abs(rem))&(abs(rem)<=2.**-50))
    assert np.min(rem)<0<np.max(rem) and np.all(C[1,:,0]*C[1,:,1]<0)
    assert not C[2,:START[case]].any() and not C[2].sum(axis=1).any()
    assert (C[2,START[case]:JUMP[case],0]==2.**-70).all()
    assert (C[2,JUMP[case]:,0]==2.**70).all()
    assert h.dtype==np.float64 and h.shape==(M,)
    assert h.min()==(2.**-6,2.**-8,2.**-14)[case] and h.max()==2.**-6
    v,reps = np.unique(h,return_counts=True)
    assert len(v)==(1,14,12)[case] and reps.min()>=18
    if case:
        assert irregular(h)
    if case==2:
        assert h[::2].max()<1.25*h.min() and h[1::2].min()>.84*h.max()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    bound = [ROOT/'gen.py',ROOT/'NOTE.md']
    for case in range(3):
        a = graph(case)
        h = schedule(case)
        path = ROOT/f'case{case}.npz'
        np.savez(path,data=a.data,indices=a.indices,indptr=a.indptr,
                 B=sources(case),C=histories(case,h),h=h)
        check(case,path)
        bound.append(path)
    manifest = ROOT/'SHA256SUMS'
    manifest.write_text(''.join(digest(p)+'  '+p.name+'\n' for p in bound),encoding='ascii')
    print(digest(manifest))
