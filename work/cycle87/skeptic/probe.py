"""Two small controls and exact-rational comparison for the C87 caller."""
from fractions import Fraction as F
from pathlib import Path
import sys, json, hashlib
import numpy as np
cwd=Path(__file__).resolve().parent
codec=cwd.parent/'codec'
caller=cwd.parents[2]/'outputs'/'WaveReset'
sys.path[:0]=[str(codec),str(caller)]
import codec87,placement87
print(json.dumps({x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in [codec/'codec87.py',codec/'codec87.c',codec/'CODEC.md',caller/'placement87.py',caller/'wave87.py']}))
h=np.array([2.**-14,1./64])
a=b=1.
D=2.
pl=placement87.plan(h,a,b,D)
assert not pl.reset.any()
p=codec87.fit(h,b,pl.reset)
u=np.array([1.,0.])
v=np.zeros(2)
y=p.encode(u,v)
z=y[0]/(2*h[0])**.5
t,k=map(F,h)
s=t+k
P=2*k/(1+k*k)
D1=1+P*s*s/(2*t*(1+t*t))
R=2*t*(1+t*t)/(s*s)+P
G1sq=(2*t*t/s+P)**2/(2*t*R)
assert D1 < 2 and G1sq>15 and p.amp(a)>z
print(json.dumps(dict(h=h.tolist(),a=a,b=b,D=D,reset=p.reset.tolist(),D1=str(D1),first_row_gain_squared=str(G1sq),gain=float(z),G=p.amp(a))))
# A supported on-input encoder field can result in an above-cap code.
h=np.array([1./64])
p=codec87.fit(h,16384.,np.array([False]))
y=p.encode(np.array([2.**194]),np.array([2.**200]))
assert y[0] > 2.**200
try:p.decode(y)
except ValueError as exc:
    print(json.dumps(dict(y=y.tolist(),eligible_input=True,decoder_refusal=str(exc))))
else:raise AssertionError('missing refusal')
# A lack of zeroing after a large global amplitude could hide a cap error.
s=codec87.fit(np.full(2048,2.**-14),1.,np.zeros(2048,bool))
assert s.decode_rel>5.e-14
u=np.zeros((1,s.N)); u[0,-1]=2**200
d=s.decode(u)
assert not d.u[0,:-1].any() and not d.v[0,:-1].any()
print(json.dumps(dict(H=s.H,rel=s.decode_rel,exact_zero_prefix=True)))
