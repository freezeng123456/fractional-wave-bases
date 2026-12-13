"""Exact-arithmetic check of the first-prefix representation obstruction."""
from fractions import Fraction as F
L=2**84
alpha=2**27
q=F(1,2**56)
A=((L,-L,1),(-L,2*L,-L),(1,-L,L))
B=(1+alpha,F(1,2),1-alpha)
a=(1,0,-1)
u=(1+q,F(1),1-q)
def dot(x,y):
    return sum(a*b for a,b in zip(x,y))
def Ax(x):
    return tuple(dot(row,x) for row in A)
assert all(F(float(x))==x for x in sum(A,())+B)
assert Ax(a)==tuple((L-1)*x for x in a)
assert tuple(x+y for x,y in zip(Ax(u),u))==tuple(2*b for b in B)
en=dot(u,Ax(u))+dot(u,u)
assert en==5+F(1,2**27)
gap=u[0]-u[2]
assert gap==F(1,2**55)
floor2=F(L-1,2)*gap**2/en
assert floor2>F(38,10**6)**2
assert en*floor2*2<F(1,4)
print('unavoidable relative error > 3.8e-5, antisymmetric floor approximately',float(floor2)**.5)
