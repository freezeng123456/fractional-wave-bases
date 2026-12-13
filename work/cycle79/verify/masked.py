"""Boundary control. Masked arrays have inconsistent semantics and should be excluded."""
from check import np,w,check,diags
steps=np.array([2.**-7,2.**-5])
masked=np.ma.array(steps,mask=[False,True])
A=diags([16384.],format='csr')
B=np.array([1.])
for taylor in [False,True]:
    for s in (steps,masked):
        try:
            p=w.fit(A,B,s,1,16384,taylor=taylor)
        except Exception as e:
            print(taylor,type(s).__name__,str(e))
            continue
        c=np.array([1.,1.])
        a=p.evaluate(c)
        print(taylor,type(s).__name__,p.u.shape[1],p.bound,a.u.ravel(),a.v.ravel())
        try:
            print(check(steps,[16384],B,c,p))
        except AssertionError:
            print("Masked-array ambiguity violates the underlying storage guarantee")
