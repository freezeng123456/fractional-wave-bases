import contour82 as c, numpy as np
h,p=c.demo(); c.build()
x=float.fromhex('0x1.00058ba01fba0p+0')
a=int(x*2**53); b=2**53
assert (a-1)**8192<2*b**8192<(a+1)**8192
print('nearest base checked')
for desc,t,q in [('reference',h,p),('reverse',h[::-1],p),('same degree concentrated',h,np.full_like(p,p[110])),('all halfsteps .03',np.full_like(h,.03),p),('short steps',np.full_like(h,2.**-14),p),('too large p',h,np.full_like(p,1e5)),('infinite',h,np.full_like(p,np.inf))]:
    print(desc,c.verify(t,q))
