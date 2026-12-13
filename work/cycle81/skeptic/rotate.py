"""A same-data control. Use a different dyadic source basis, leave solver untouched."""
from full import *
from chart81 import lattice,require


def rotate(raw):
    V,D,W,p=lattice(raw)
    u,v=p
    k=max(u,v)
    a=[x<<(k-u) for x in W[0]]
    b=[x<<(k-v) for x in W[1]]
    R=([x+y for x,y in zip(a,b)],[x-y for x,y in zip(a,b)])
    Dnew=(D[0]+D[2],D[1]+D[3],D[0]-D[2],D[1]-D[3])
    require(max(map(abs,Dnew))<=1<<80 and k+1<=80,'chart')
    require(all(x==int(float(x)) for col in R for x in col),'exactly represented rotation')
    Vnew=np.asfortranarray(np.array(R,float).T*2.**(-k-1))
    assert np.array_equal(np.array(R,object).T@np.array(Dnew,object).reshape(2,2),raw.astype(object)*(1<<(k+1)))
    return Vnew,Dnew,R,(k+1,k+1)


def main():
    solver.prepare()
    a=2**27-1
    A=np.array([[a+1,-a],[-a,a+1]])
    b=2**51
    B=np.array([[b,b-1],[b+1,b]],np.int64)
    # The revised solver looks up lift for its default chart.
    solver.lattice=rotate
    solver.lift=lambda A,B:rotate(B)
    print('name N M width prefixes bound exact_worst ratio')
    for n in [8,128,256]:
        p=run('constant-rot',A,B,np.full(n,.125),b,each=n<10)
        print('charges',p.stats['trials'][-1])
    run('alternating-rot',A,B,np.tile([1/512,.125],64),b,each=False)
    run('contrast-chunk-rot',A,B,np.r_[1/512,[.125]*95],b,each=False)
    run('contrast-cap-rot',A,B,np.r_[1/512,[.125]*255],b,each=False)

if __name__=='__main__':main()
