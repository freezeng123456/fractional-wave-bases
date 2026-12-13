"""Small exact and binary64 checks of the Hankel comparison. No external modules."""
from fractions import Fraction as F
from math import sqrt, pi
from cmath import exp


def multiply(x, y):
    return [[sum(a*b for a,b in zip(row,col)) for col in zip(*y)] for row in x]


def solve_lower(a, y):
    x = []
    for i, row in enumerate(y):
        x.append([(v-sum(a[i][k]*x[k][j] for k in range(i)))/a[i][i]
                  for j,v in enumerate(row)])
    return x


def diag(x):
    return [[a if i == j else F(0) for j in range(len(x))] for i,a in enumerate(x)]


def pencil(b):
    return tuple([[(p if i==j else q if i==j+1 else F(0))
                   for j in range(len(b))]
                  for i,(p,q) in enumerate(zip(left,right))]
                 for left,right in (([F(1)]*len(b),b),(b,[F(1)]*len(b))))


def apply_C(t, s):
    x = diag([F(1)]*len(t))
    for a in s:
        def combine(c,d):
            return [[(c if i==j else 0)+d*v for j,v in enumerate(row)]
                    for i,row in enumerate(t)]
        x = solve_lower(combine(1,-a),multiply(combine(-a,1),x))
    return x


def g(a, z):
    return (z-a)/(1-a*z)


def prod(xx):
    y = 1
    for x in xx:
        y *= x
    return y


# Rational b and A so the two coordinate descriptions agree exactly.
b = [F(0), F(3,5), -F(5,13), F(3,5)]
A = [F(1), F(4,5), F(12,13), F(4,5)]
s = [F(1,5), F(0), -F(2,5), F(1,5)]
r = [(1+v)/(1-v) for v in b]
a, d = pencil(b)
R = solve_lower(a,d)
J = multiply(diag([1/v for v in A]),a)
T = [[v if i==j else A[i]*A[j]*prod(-v for v in b[j+1:i]) if i>j else F(0)
      for j in range(len(b))] for i,v in enumerate(b)]
assert multiply(T,J)==multiply(J,R)
CT = apply_C(T,s)
assert multiply(CT,J)==multiply(J,apply_C(R,s))
print("exact similarity passed before and after rational functional calculus")

# A direct Fourier test. q=(1+z)^2/sqrt(6) cancels both free columns.
# Test each prefix against independent integration of the finite projection.
n = 256
q = lambda z: (1+z)**2/sqrt(6)
bb, aa, ss = map(lambda x: list(map(float,x)), (b,A,s))
angles = [exp(2j*pi*(k+.5)/n) for k in range(n)]
phi = lambda i,z: aa[i]*prod(g(x,z) for x in bb[:i])/(1-bb[i]*z)
C = lambda z: prod(g(a,z) for a in ss)
mom = [sum(phi(i,z).conjugate()*q(z) for z in angles)/n for i in range(len(b))]
cmom = [sum(float(a)*u for a,u in zip(row,mom)) for row in CT]
worst, total = 0., 0.
for k in range(len(b)):
    def transformed_error(z):
        f = prod(g(x,z) for x in bb[1:k+1])
        m = q(z).conjugate()*g(bb[0],z)/(z*C(z))
        den = prod((z-a)*(1-a*z) for a in ss)
        p = (1-bb[0]*z)*((1+2*z**7)/den + 1/(1+z) + (z-1)/(1+z)**2)
        return m*(f-p)
    samples = [transformed_error(z) for z in angles]
    power = sum(abs(sum(v*z**(-l) for v,z in zip(samples,angles))/n)**2 for l in range(n//2))
    expected = sum(abs(c)**2 for c in cmom[:k+1])
    worst = max(worst, abs(power-expected))
    total += float(r[k])*power
expected_total = sum(float(sum(r[i:]))*abs(c)**2 for i,c in enumerate(cmom))
assert worst < 2e-11 and abs(total-expected_total)<2e-11
print("binary64 Fourier comparison, max squared defect %.3g"%worst)
print("binary64 weighted sum defect %.3g"%abs(total-expected_total))

# (3,1/3) single-impulse comparison
tr = F(1,4)+F(1,10)*(F(9,16)+F(1,4))
det = F(1,10)*F(1,16)
assert tr == F(53,160) and tr*tr-4*det == F(2169,160**2)
u = F(13,40)
assert 2*u>tr and u*u-tr*u+det>0
w = [F(3,4), F(1,4)]
z = [F(1),F(-1)]
for row in ([x/2 for x in z],[g(-F(1,2),x) for x in z]):
    assert sum(m*(1-x/2)*y for m,x,y in zip(w,z,row))==0
assert F(9,10)*F(1,4)+F(1,10)==u
print("two-step exact squared gap %.12f < %s"%((float(tr)+sqrt(tr*tr-4*det))/2,u))

# Physical (3,1/3) example with unscaled W=(3,1/3) and one pole.
# Here normalized B=[[1/2,0],[5/12,-1/2]] so B²=I/4.
def transpose(x):
    return list(map(list,zip(*x)))


def plus(x,y,d=1):
    return [[a+d*b for a,b in zip(r,s)] for r,s in zip(x,y)]


I = diag([F(1),F(1)])
B = [[F(1,2),F(0)],[F(5,12),-F(1,2)]]
G = multiply(transpose(B),B)
X = [[a*F(16,15) for a in row] for row in plus(I,G)]
assert plus(X,multiply(transpose(B),multiply(X,B)),-1)==I
P = plus(I,X,-F(3,5))
assert P[0][0] > 0 and P[1][1]>0 and P[0][0]*P[1][1]==P[0][1]**2
assert P[0][0]+P[1][1]<1
assert plus(multiply(transpose(B),multiply(plus(I,P,-1),B)),P)==diag([F(2,5)]*2)
assert P[0][1]!=0
print("exact one-pole final-prefix squared optimum 2/5; noncausal entry", -P[0][1])
