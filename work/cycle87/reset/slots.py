"""Minimum extra scalar slots with integer row capacities and d equal channels.
Output is compressed per row. See SLOTS.md. Exact small rational implementation.
"""
from collections import deque
from fractions import Fraction as Q
from reset import coeff,plan

identity = (1,0,0,1)


def matmul(u,v):
    a,b,c,d = u
    e,f,g,h = v
    return a*e+b*g,a*f+b*h,c*e+d*g,c*f+d*h


class Window:
    """Two stacks for products. Push at the left and pop at the right."""
    def __init__(self):
        self.left = []
        self.right = []

    def prepend(self,M):
        old = self.left[-1][1] if self.left else identity
        self.left.append((M,matmul(M,old)))

    def fails(self,F,exclude_last=False):
        if exclude_last and not self.right:
            acc = identity
            while self.left:
                M,_ = self.left.pop()
                acc = matmul(acc,M)
                self.right.append(acc)
        A = self.left[-1][1] if self.left else identity
        B = self.right[-1-int(exclude_last)] if len(self.right)>int(exclude_last) else identity
        _,x,_,y = matmul(A,B)
        return x>F*y

    def pop(self):
        self.right.pop()


def slots(h,a,b,D,d,capacity):
    """Count extras per row 1..N. Returns None if infeasible."""
    h = list(map(Q,h))
    if d<1 or int(d)!=d or len(capacity)!=len(h) or any(c<0 or int(c)!=c for c in capacity):
        raise ValueError("integer d>=1 and nonnegative integer capacity for each row required")
    b = Q(b)
    ordinary = plan(h,a,b,D)
    if ordinary is None:
        return None
    n = len(h)
    h = [Q(0)]+h+[Q(0)]
    t = n
    picked = [0]*(n+1)
    count = 0
    available = deque()
    window = Window()
    for j in range(n,1,-1):
        A,_,C,det = coeff(h[j],h[j+1],1,b*b)
        window.prepend((A,det,1,C))
        if capacity[j-1]:
            available.appendleft((j,min(capacity[j-1],d)))
        F = ordinary.capacities[j-2]
        if not window.fails(F):
            continue
        while window.fails(F,exclude_last=True):
            window.pop()
            count -= picked[t]
            if available and available[-1][0] == t:
                available.pop()
            t -= 1
        while count<d:
            if not available:
                return None
            q,c = available.popleft()
            add = min(c,d-count)
            picked[q] += add
            count += add
            if c>add:
                available.appendleft((q,c-add))
    return tuple(picked[1:])
