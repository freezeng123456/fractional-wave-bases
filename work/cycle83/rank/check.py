"""Independent exact-rational checks. No held inputs or transcendental calls."""
from fractions import Fraction as F

def propagate(hs,t,impulse):
    v = F(0 if impulse else 1)
    u = F(0)
    out=[]
    for j,h in enumerate(hs):
        # v'-v = -h t (u'+u)+source, u'-u=h(v'+v)
        rhs = int(j==0 and impulse)
        vn = ((1-h*h*t)*v-2*h*t*u+rhs)/(1+h*h*t)
        u += h*(v+vn)
        v = vn
        out.append(v)
    return out,u

def inner(hs,g,h):
    return hs[0]*(g[0]*h[0]+g[-1]*h[-1])/2 + sum(
        hs[j]*(g[j]+g[j-1])*(h[j]+h[j-1])/4 for j in range(1,len(hs)))

def diag(hs,s):
    return sum(h/(1+h*h*s) for h in hs)/(2*(1+hs[0]**2*s))

def kernel(hs,t,s):
    w,u = propagate(hs,s,False)
    sign=w[-1]
    assert u==0 and abs(sign)==1
    y,_ = propagate(hs,s,True)
    z,_ = propagate(hs,t,True)
    dot = inner(hs,z,y)
    if t==s:
        assert dot==diag(hs,s)
    else:
        _,U = propagate(hs,t,False)
        assert dot==sign*t*U/(2*(1+hs[0]**2*s)*(t-s))
    return dot/diag(hs,s)

def verify():
    nodes=[4,24,144]
    a,b=F(1,4),F(1,6)
    for hs in [[a,b,a,b],[b,a,a,b],[a]*6+[b]*6,[b,a,b,b,a,a]*4]:
        ts=nodes+[F(1,3),F(10,9),576,20736,12,2,F(24*10**30+1,10**30)]
        for s in nodes:
            for t in ts:
                k=kernel(hs,t,s)
                assert abs(k)<=2
                if t in nodes:
                    assert k==int(t==s)
        print(f'N={len(hs)} h_first={hs[0]} 30 rational kernel checks passed')
    base=2
    U=[1,2,3,4,6,12]
    a,b=F(1,2*base**6),F(1,3*base**6)
    s=base**12
    for hs in [[a,b,a,b],[b,a,a,b]]:
        # lambda_i=2^(12 i), alpha_j=1/j. Their product in log coordinates is integral.
        assert all(12*i%j==0 for i in U for j in U)
        beta2=max((hs[j]+hs[(j+1)%len(hs)])/(2*hs[j]) for j in range(len(hs)))
        H=sum(1/(1+hs[0]**2*base**(12*i//j)) for i in U for j in U)
        defect2=sum((kernel(hs,base**(12*i//j),s)-int(i==j))**2 for i in U for j in U)
        amp2=H*beta2*sum(hs)/diag(hs,s)
        assert defect2<F(4,25) and amp2<81
        print(f'N={len(hs)} h_first={hs[0]} cross defect^2 ~ {float(defect2):.8g} < 4/25; '
              f'error coefficient^2 ~ {float(amp2):.8g} < 81')
    print('All comparisons rational and exact. Rank >=6 at relative error 1/15.')
if __name__=='__main__':
    verify()
