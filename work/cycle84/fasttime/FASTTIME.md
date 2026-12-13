# Uniform midpoint with rounded rotation coefficients

`fasttime84.prepare()` compiles once. `solve(h,omega,c)` has the same output
format and statistics as [time84](../../../outputs/WavePairs/time84.py).
Only the exact halfstep $h=1/64$ is accepted, with $1\le N\le1536$,
$1\le K\le513$ and two or four real forcing rows. This kernel rejects
other schedules. The caller must choose the compensated kernel if its
smaller error budget is required.

## Conditional prefix guarantee

Use the arithmetic and input assumptions of
[C82](../../cycle82/temporal/TEMPORAL.md). Every nonzero forcing magnitude
lies in $[2^{-392},1]$. The caller certifies $1\le w\le32768$ and
$|\omega_0+\omega_1-w|\le 2^{-96}w$ in exact arithmetic. The range
checks alone cannot certify this. Require binary64 nearest-even with
gradual underflow, correctly rounded FMA including SIMD lanes, intact
inputs and the supplied build options. Write $e=2^{-53}$ and $m=2^{-1074}$.

For each row and mode, let $(u_i,v_i)$ solve the exact zero-start forced
midpoint equations. With
$\ell_i=2h|c_i|/\sqrt{1+h^2w^2}$ and $S_i=\sum_{j\le i}\ell_j$,
the returned physical pair satisfies

$$
 \|(w(\widehat u_i-u_i),\widehat v_i-v_i)\|_2
 \le (3i+3.1)e S_i \le (12N+5)e S_i .
$$

Every zero prefix is exact. This absolute per-row result does not by
itself imply a relative bound for a nearly cancelling combination.

## Proof

Set $Z=(wu,v)$, $t=hw$, $z=1/(1+t^2)$, $a=2z-1$, $b=2tz$,
$p=hb$, $q=2hz$. With $J(x,y)=(y,-x)$ the exact step is
$RZ+g$ for $R=aI+bJ$, $g=c_i(p,q)$.
$R$ is orthogonal, $\|g\|=\ell_i$, $\|Z_i\|\le S_i\le48$.
All norms in this proof are Euclidean or induced.

The C file reuses C82 TwoSum and double-double arithmetic. Its coefficient
expressions agree with C82 exactly and are evaluated once per mode.
The C82 coefficient bounds before taking the high words are
$2^{16} e^2$ in spectral norm for $R$, $2^{16}e^2\ell_i$ for $g$,
and $4096e^2$ relatively for $1/w$. Those calculations use the wider
C82 halfstep range and are independent of $N$. For a normalized pair
taking the high word costs at most $e$ times the magnitude of the pair.
Since $\|aI+bJ\|=\sqrt{a^2+b^2}$ this componentwise rounding preserves
the same relative norm allowance for the coefficient vectors, including
$a$ near zero. With $\sigma=1+10^{-10}$ the resulting high coefficients
obey

$$
 \|\widetilde R-R\|\le\sigma e,\quad
 \|\widetilde g-g\|\le\sigma e\ell_i,\quad
 |w\widetilde{iw}-1|\le\sigma e.
$$

Here $\widetilde g=c_i(\widetilde p,\widetilde q)$ before multiplication
roundoff. The inequalities use $(1+e)(1+2^{16}e^2)-1\le\sigma e$.

Let $X$ be the previous binary64 state in energy coordinates and
$T=\|X\|+\ell_i$. Both scalar and SIMD code execute the following
operations independently for each mode and row, with one componentwise
rounding at each line. In particular, the two sums are each computed by
a pair of FMAs.

$$
 G=\mathrm{fl}(\widetilde g),\qquad
 D=\mathrm{fl}(\widetilde b JX+G),\qquad
 X'=\mathrm{fl}(\widetilde a X+D).
$$

For each such rounding of a vector $Y$ the error norm is at most
$e\|Y\|+2m$. The first error is at most
$e(1+2e)\ell_i+2m$, hence $\|G\|\le(1+3e)\ell_i+2m$.
Since $|\widetilde b|\le1+2e$, the second error is at most
$e(1+3e)T+3m$. Before the last rounding the vector is
$\widetilde R X+\widetilde g$ plus the first two errors, of combined
norm at most $(1+5e)T+5m$ including the unrounded terms. Thus the
last error is at most $e(1+5e)T+3m$. Adding the coefficient errors gives

$$
 \|X'-(RX+g)\|\le (3+10^{-9})e T+e\ell_i+8m .
$$

The zero state remains zero under a zero load. Otherwise
$S_i>2^{-410}$ from the minimum nonzero load and $hw\le512$.
Inductively assume $\|X\|\le(1+10^{-11})S_{i-1}$.
The last display is then bounded by
$(3+2\cdot10^{-9})e S_i+e\ell_i$, absorbing $8m$.
Orthogonal propagation and monotonicity of $S_i$ give state error at most
$[(3+2\cdot10^{-9})i+1]e S_i$, proving the induction since
$i\le1536$. States have norm below 49 and all arithmetic is far from
overflow.

Only the output uses $\widehat u_i=\mathrm{fl}(\widetilde{iw}X'_1)$.
Its extra error in energy units is bounded by
$[\sigma e+e(1+\sigma e)]\|X'\|+32768m$.
This is at most $(2+10^{-9})e S_i$ on nonzero prefixes. Adding both
bounds proves the claim. If the exact scaled chart is first rounded
once to $c$, charge another $eS_i$ by orthogonality and replace $S_i$
in the kernel estimate by $(1+e)S_i$, now measuring $S_i$ on the
unrounded chart. The total is at most $(3N+4.2)e S_i$. In the setup
calculation use this coefficient in place of $5.1e$ and retain the
assembly charge, upward padding and absolute floors.

## Synthetic checks and cost

Run `../../venv/bin/python -B check84.py` and
`../../venv/bin/python -B cost84.py` in this directory.
The [diagnostic](check84.log) eliminates displacement in the physical
midpoint equations. It checked 42 exact rational prefixes using
$2h|c_i|/(1+hw)$ as a lower bound on each increment and 55,296
200-digit decimal prefixes. The latter reached $748.16e S_i$ and
at most 0.212 of the stated bound. Cases include the extreme frequencies,
both signs of the admissible frequency perturbation, a tiny free impulse,
an exact quarter turn, signed near-identical rows, odd tails and the
maximum output shape. Scalar and SIMD results agreed. Eighteen invalid
inputs were refused. These checks are empirical.

[Timing samples](cost84.log) include array allocation, checks and Python
overhead, with compilation and input creation separate. On this arm64
machine the once-only compile and load took 0.643 s. The first query
at $N=1024,K=300,r=2$ took 9.00 ms wall. Medians over 15 calls per size,
including the first, were as follows.

| N | K | r | Kernel CPU ms | Total CPU ms | Wall ms |
|---:|---:|---:|---:|---:|---:|
| 1024 | 300 | 2 | 1.002 | 1.406 | 1.414 |
| 1024 | 300 | 4 | 2.182 | 3.336 | 3.355 |
| 1536 | 513 | 2 | 2.732 | 3.876 | 3.884 |
| 1536 | 513 | 4 | 5.866 | 8.413 | 8.424 |

Retained bytes are $16rKN$. Peak dense bytes add one finite-check mask
of $rKN$ bytes plus the contiguous inputs. This omits Python, allocator,
caller-owned noncontiguous originals and constant-size stack storage.
These timings exclude site construction, frequency certification,
spatial assembly and any fallback.
