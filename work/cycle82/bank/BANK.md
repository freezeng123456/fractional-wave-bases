# Certified site construction by rational rotations

Call `bank82.prepare()` once to compile the C source, then
`bank82.prepare_sites(P)`. The scale contract and the returned
`nodes, L, lo` agree with `sites82.prepare_sites`. The `nodes` enclose
the exact spectral sites. For each entry the sum of the binary64 values
`L+lo`, taken exactly, differs from the interpolation coefficient by
less than $2^{-96}$ in absolute value. Existing `frequencies` and
`make_table` remain responsible for their own acceptance checks.
A failed guard raises an exception before a table is returned.

## How to certify a site without inverse trigonometric functions

Append the unit scale to $p_1,\ldots,p_{K-1}$ and put
$\phi_i(t)=2\arctan(p_i t)$ and $\Phi=\sum_i\phi_i$.
The scalar seed bisections, one double-double step and Newton updates
are untrusted. The final verification multiplies the rational rotations
$$
 z_i=\frac{1-(p_i t)^2+2\mathrm i p_i t}{1+(p_i t)^2},
 \qquad S=\sum_i \Im z_i=\frac{d\Phi}{d\log t}.
$$
At a checked $t$, the computed real part of the product has magnitude
at most $2^{-124}$, with complex error below $2^{-125}$ as shown below.
Thus $|\cos\Phi|<2^{-123}$, and $\Phi$ is within $2^{-122}$ of a
half-odd multiple of $\pi$. Since $\Phi$ increases from zero to $K\pi$,
this target has a unique finite positive preimage $t_*$.
Along the intervening segment,
$S\ge|\sin\Phi|>1/2$ by the sine addition identity. Consequently
$|\log(t_*/t)|<2^{-121}$ and $t_*\in t[1-2^{-120},1+2^{-120}]$.
Arb encloses the image of this interval under
$x(t)=(17+2^{29}t^2)/(1+t^2)$. Requiring all $K$ images to be
strictly ordered, disjoint, and inside $(17,2^{29})$ accounts for
all targets exactly once. Every prefix phase changes by at most the
total phase change, since all angles increase together.

## Arithmetic checks

The C code uses two unsigned 128-bit words with a two's-complement
interpretation and grid $\delta=2^{-192}$. Addition and subtraction
are exact in range. For magnitude multiplication the inner accumulator
never exceeds $(2^{64}-1)^2+2(2^{64}-1)=2^{128}-1$.
Dropping three low limbs rounds toward zero with error below $\delta$.
The same bound holds for `fixed` on guarded finite doubles by exact
binary significand extraction. Every input scale is exactly representable.
Assume binary64, exact `frexp`, nontrapping arithmetic with gradual
underflow, ordinary valid storage, and a C compiler with unsigned
128-bit arithmetic. All conversions to floating point are proposals.

For each reciprocal proposal $q$ the code checks
$0\le q\le3$ and $|1-\operatorname{trunc}(dq)|\le 2^{-139}$.
All such arguments satisfy $1/2\le d<2^{47}$.
For $y=p_i t$, $0<t\le1024$ gives $y\le2^{23}$.
The constructed denominator $d=1+\operatorname{trunc}(\operatorname{trunc}(y)^2)$
differs from $1+y^2$ by less than $2^{25}\delta$. Therefore
$|q(1+y^2)-1|<2^{-138}$. The computed real and imaginary parts
$2q-1$ and $2\operatorname{trunc}(q\operatorname{trunc}(y))$ each have
error below $2^{-137}$, using $2y/(1+y^2)\le1$ for the latter.
The Euclidean error per rotation is below $e=2^{-136}$.
The three-product complex multiply introduces at most $4\delta$ in
Euclidean norm, since it loses at most $2\delta$ on the real part
and $3\delta$ on the imaginary part. After any $m\le513$ rotations
the error is at most $m(e+4\delta)(1+e)^{m-1}<2^{-125}$. The sum
$\widehat S$ has error below $2^{-127}$.

All intermediates above are in range. Reciprocal iteration starts in
$(0,3)$ and guards every iterate. Its residual is below $2^{49}$
before the guard and at most $1/2$ before an update. Unit rotation
formation uses products below $2^{47}$, prefixes stay below two in
norm, and the complex product intermediates are below 32. The guarded
sum $\widehat S\in[1/2,514]$ has reciprocal at most three. Root
updates therefore stay below $2^{14}$ in magnitude before retesting.
The table expressions below have magnitude below $2^{18}$.
These bounds fit the signed range $[-2^{63},2^{63})$.

## Transfer to cardinal coefficients

With $C_i$ the cosine of the first $i$ angles, $C_0=1$, the checked
prefix cosine at $t$ has error below $2^{-121}$ relative to $C_i(t_*)$
in absolute value. The weight is $w=\Im z_K/S\le1$. Its computed
value at $t$ uses $g$ with $|g\widehat S-1|<2^{-138}$ and $0\le g\le3$.
Its error is at most $\delta+3\cdot 2^{-137}+3\cdot 2^{-127}+2^{-138}<2^{-124}$
by the reciprocal and sum bounds. Since $d\sin\phi_i/d\log t=\sin\phi_i\cos\phi_i$,
$|dw/d\log t|\le2w\le2$. Hence $|\widehat w-w(t_*)|<2^{-119}$.

Expand the real two-term conversion in [BASIS.md](../basis/BASIS.md).
Initially $d_0=1$, other entries zero. For $1\le i<K$ put
$h_i=(p_i+1/p_i)/2$, add $h_i+1$ to $d_i$, add $h_i-1$ to $d_{i-1}$,
and put $b_i=(p_i-1/p_i)/2$. Row $i$ in this column is
$$
  w\big[b_i C_{i-1}+d_i C_i+b_{i+1} C_{i+1}\big]
$$
with missing terms omitted. Each row has absolute coefficient sum below
$2^{15}$ and each computed $d_i,b_i$ differs by less than $2^{-136}$
by the reciprocal guard and truncation. The entry error before conversion
is below
$$
 2^{15}2^{-119}+2(2^{15}2^{-121}+6\cdot2^{-136}+3\delta)+\delta
 <2^{-102}.
$$
Finally `emit` reconstructs both proposed binary64 parts on the grid
and requires residual at most $2^{-97}$. Allowing $2\delta$ for this
reconstruction gives a total error below $2^{-96}$.

## Development check

Run `OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ../../venv/bin/python -B check_bank82.py`.
[Five alternating runs](check_bank82.log) gave median process CPU time
17.321 ms versus 262.703 ms for the Arb implementation on 198 sites.
This excludes imports and one compiler invocation, which took 1.775 s wall
in this run. All twelve public scale patterns with 2, 18 or 513 sites
passed the frequency checks. Four invalid scale sets and four corrupted
proposals were rejected. The empirical comparisons are separate from the
uniform arithmetic bounds above.
