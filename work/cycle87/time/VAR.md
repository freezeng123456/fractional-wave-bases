# Variable-step midpoint rotations

`var87.prepare()` loads the C kernel once. `solve(h,omega,c)` returns
physical fields `u,v` of shape $(r,K,N)$ and C84-style statistics.
Binary64 halfsteps may vary arbitrarily in $[2^{-14},2^{-6}]$.
Require $1\le N\le768$, $1\le K\le513$, $r\in\{2,4\}$, and each
binary64 forcing entry zero or of magnitude in $[2^{-392},1]$.
For each mode the caller certifies a true frequency $1\le w\le32768$
with $|\omega_0+\omega_1-w|\le2^{-96}w$ in real arithmetic. The kernel
screens the normalized high word and individual word magnitudes only.
Assume nearest-even binary64 with gradual underflow, correctly rounded
FMA (including SIMD), intact inputs and the supplied compiler options.

## Conditional prefix bound

For one row, mode and prefix ending at $1\le i\le N$, define

$$
 e=2^{-53},\qquad
 \ell_i=2h_i|c_i|/\sqrt{1+h_i^2 w^2},\qquad S_i=\sum_{j\le i}\ell_j .
$$

Relative to the exact zero-start midpoint solution with the supplied
binary64 row, the output satisfies

$$
 \|(w(\widehat u_i-u_i),\widehat v_i-v_i)\|_2\le(3i+3.1)eS_i.
$$

For an ideal chart $c^*$ with $|c_j-c^*_j|\le1.1e|c^*_j|$, compare
instead with the exact solution for $c^*$ and measure $S_i^*$ on that
row. The bound becomes **$(3i+4.25)eS_i^*$**, so $(3N+5)e$ suffices
as a common multiplier. These are absolute per-row estimates. Later
linear combinations require propagating all row errors and assembly
roundoff, including under near cancellation. Neither estimate covers
discretization or spatial errors.

## Proof

Use energy coordinates $Z=(wu,v)$ and $J(x,y)=(y,-x)$. At each step
$t=h_iw$, $z=(1+t^2)^{-1}$, $a=2z-1$, $b=2tz$, $p=h_ib$, $q=2h_iz$.
Then $Z'=RZ+g$, $R=aI+bJ$, $g=c_i(p,q)$.
$R$ is orthogonal and $\|g\|=\ell_i$, hence $\|Z_i\|\le S_i\le24$.
Every nonzero prefix has $S_i>2^{-415}$ from $h_i\ge2^{-14}$,
$h_iw\le512$ and the minimum nonzero input.

The [C82 coefficient proof](../../cycle82/temporal/TEMPORAL.md)
covers every allowed halfstep independently, including a vanishing $a$.
The same TwoSum, product and inverse code computes each distinct
coefficient tuple. A hash collision never aliases two unequal steps,
because each lookup compares exact binary64 halfsteps and at most 768 of
2048 slots can be occupied. Reuse changes no operation on the state.
The two-word error for $R$ is at most $2^{16}e^2$ in spectral norm,
for $g$ at most $2^{16}e^2\ell_i$ before multiplying by $c_i$ in
floating point, and for $1/w$ at most $4096e^2$ relatively.
Taking normalized high words adds at most $e$ times each pair's
magnitude. Since $\|aI+bJ\|=\sqrt{a^2+b^2}$, for $\sigma=1+10^{-10}$
this gives
$\|\widetilde R-R\|\le\sigma e$,
$\|\widetilde g-g\|\le\sigma e\ell_i$ and
$|w\widetilde{iw}-1|\le\sigma e$.

The [C84 update](../../cycle84/fasttime/FASTTIME.md) runs identically
on each scalar or SIMD lane. Set $T=\|X\|+\ell_i$ for the old stored
state $X$ and $m=2^{-1074}$. The three componentwise roundings are
$G=\mathrm{fl}(\widetilde g)$,
$D=\mathrm{fl}(\widetilde b JX+G)$,
$X'=\mathrm{fl}(\widetilde a X+D)$, with both additions fused.
Their respective error norms are bounded by
$e(1+2e)\ell_i+2m$, $e(1+3e)T+3m$, $e(1+5e)T+3m$.
The last bound uses $\|\widetilde R X+\widetilde g\|\le(1+2e)T$
plus the first two errors. Including coefficient errors yields

$$
 \|X'-(RX+g)\|\le(3+10^{-9})eT+e\ell_i+8m.
$$

Zero prefixes remain exact. Otherwise, assuming
$\|X\|\le(1+10^{-11})S_{i-1}$ bounds this by
$(3+2\cdot10^{-9})eS_i+e\ell_i$, absorbing the floor. Products of the
varying rotations are still orthogonal. Summation and monotonicity give
state error at most $[(3+2\cdot10^{-9})i+1]eS_i$, closing the induction
for $i\le768$ and keeping all states below 25. The stored output alone
uses $\mathrm{fl}(\widetilde{iw}X'_1)$. In energy units its extra error
is at most $[\sigma e+e(1+\sigma e)]\|X'\|+32768m\le(2+10^{-9})eS_i$.
This proves the first bound. Orthogonality also bounds the change
from the ideal chart to its supplied row by $1.1eS_i^*$.
Since $S_i\le(1+1.1e)S_i^*$ and
$(3i+3.1)(1+1.1e)+1.1<3i+4.25$, the second follows.

## Accounting and diagnostics

For $D$ distinct halfsteps, `ncoefficients` counts $KD$ coefficient
tuples in addition to $K$ reciprocal frequencies. `nrotations` is $KN$
and `nupdates` is $rKN$. The table is local to one call and one mode
or SIMD pair. Retained outputs cost $16rKN$ bytes. Peak array bytes
include contiguous inputs and the larger of the finite-check mask
($rKN$ bytes) or the fixed cache arrays (56,320 bytes on ARM, also
charged conservatively on scalar builds). Python and allocator overhead,
scalar temporaries and caller-owned noncontiguous originals are excluded.
Compilation is outside measured calls after `prepare()`.

Run `../../venv/bin/python -B check87.py` here.
The [synthetic checks](check87.log) compare 54 exact rational prefixes
and 15,360 direct 190-digit physical solves per chart condition.
Peak fractions of the stated bounds were 0.171 for supplied rows and
0.296 for perturbed ideal rows. Adjacent halfsteps, all 768 steps
distinct, repeated steps, tiny impulses, near-identical rows, frequency
endpoint perturbations, odd tails, SIMD agreement, uniform C84 bitwise
agreement and 24 refusals are covered. These checks are empirical.
