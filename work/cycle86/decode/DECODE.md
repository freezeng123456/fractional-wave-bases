# One-state decoder for a real midpoint history

[decode86.py](decode86.py) compiles [decode86.c](decode86.c) on the first
`prepare()`. For a real binary64 matrix `P` with spatial rows and time
columns, `solve(P,sigma)` returns two read-only arrays `.u`, `.v`, two
error coefficients `.rel`, `.floor`, and a dictionary `.stats`.
`coeff(N,sigma)` supplies the same two error coefficients before execution.

## Contract

Let $1\le n\le8192$, $1\le N\le1536$, $|P_{ij}|\le 2^{200}$, and let
$1\le\sigma\le 16384$ be an integer or binary64 value. Use $h=1/64$ and
zero initial conditions. Interpret the submitted values exactly. Each row
is decoded by
$$
 p_j=v_j+\sigma u_j,\qquad
 u_j-u_{j-1}=h(v_j+v_{j-1}).
$$
For any nonempty prefix of any subset of rows, take Frobenius norms over
that prefix. With $e=2^{-53}$ and $t=h\sigma$, the kernel guarantees
$$
 \|(\widehat v-v,\sigma(\widehat u-u))\|
 \le {\tt rel}\,\|P\|+{\tt floor},\qquad
 {\tt rel}=\operatorname{RN}\left(e[12+3\min(N,\max(t,1/t)/2)]\right),
 \quad {\tt floor}=2^{-1022}.
$$
The largest relative coefficient is $396e < 4.4\cdot10^{-14}$.
Every zero prefix gives exact zeros. An upstream error in $P$ costs its
own norm separately by the contraction below. For a physical weight
bounded above by $w_{\max}$, multiply the pair bound by
$\max(1,w_{\max}/\sigma)$. When using a constant time weight $h$, multiply
the additive floor by $\sqrt h$ as well, or retain the larger unweighted
floor. There is no relative guarantee here with respect to an arbitrarily
small combined input before computing $P$.

Assume valid, intact arrays and code, IEEE binary64 gradual underflow and
nearest-even rounding, correctly rounded FMA including SIMD lanes, no
reassociation, and correctly rounded conversion of exact Python fractions
to binary64. The C code screens input bit patterns and tests rounding mode
and gradual underflow. A rejection carries no certificate.

## Exact contraction

Put $r=(1-t)/(1+t)$, $b=1-r^2>0$, $q_0=0$ and use
$$
 \xi_j=r p_j+q_{j-1},\qquad q_j=r q_{j-1}-b p_j.
$$
Eliminating $q$ gives $\xi_j=r p_j-p_{j-1}+r\xi_{j-1}$, equivalent to
the stated equations with $\xi=v-\sigma u$. The map from
$(p_j,q_{j-1}/\sqrt b)$ to $(\xi_j,q_j/\sqrt b)$ is orthogonal.
Summation from rest gives $\|\xi\|\le\|P\|$, and
$\|(v,\sigma u)\|^2=(\|P\|^2+\|\xi\|^2)/2\le\|P\|^2$.
This applies to perturbations too, independently of the direction of
the forcing.

## Rounding proof

Set $m=2^{-1074}$, $\eta=\sqrt{nN}m$, $L=\|P\|$, $\rho=|r|$ and
$G=\min(N,(1-\rho)^{-1})$. Then $G\le128.5$, $bG\le 1+\rho\le2$.
The norm of causal filtering with impulse response $(1,r,r^2,\ldots)$
is at most $G$ on each prefix by the shift triangle inequality. Thus
$\|q\|\le bG L$. The Python wrapper forms $r,-b,w=1/(2\sigma)$
as exact fractions and rounds each once. The rounded values are denoted
by tildes. Each scalar or vector lane performs
$$
 B_j=\operatorname{fl}(-\widetilde b\,p_j),\quad
 \widehat q_j=\operatorname{fma}(\widetilde r,\widehat q_{j-1},B_j),\quad
 \widehat\xi_j=\operatorname{fma}(\widetilde r,p_j,\widehat q_{j-1}).
$$
The last state update can be omitted. Since
$(1+e)|\widetilde r|<1$ and $|\widetilde b|\le1$, each state increases
in magnitude by at most $2^{201}$ per step. Hence all states are below
$2^{212}$ and the subsequent sums are below $2^{214}$.

Use $|\operatorname{fl}(x)-x|\le e|x|+m$. The coefficient and FMA
roundings on the feedback term contribute $((1+e)^2-1)\rho\|\widehat q\|$.
The feedforward term has three roundings. Filtering the joint local
defect yields, with $E=\|\widehat q-q\|$,
$$
 E\le G\left[(2+e)e\rho(E+bG L)
       +(3+3e+e^2)e b L+(2+e)\eta\right].
$$
Moving the $E$ term to the left and using $G\le128.5$, $bG\le2$ gives
$$
 E\le (4.02\rho G+6.02)eL+2.01G\eta.
$$
The second FMA gives
$$
 X=\|\widehat\xi-\xi\|\le(1+e)(E+e\rho L)+eL+\eta
 \le (4.03\rho G+8.03)eL+(2.02G+1)\eta.
$$
Reconstruction from $(P,\widehat\xi)$ in exact arithmetic would cost
$X/\sqrt 2$ in the pair norm. The actual operations are
$\operatorname{fl}(\operatorname{fl}(p_j+\widehat\xi_j)/2)$ and
$\operatorname{fl}(\widetilde w\operatorname{fl}(p_j-\widehat\xi_j))$.
Including the coefficient, the three roundings add at most
$3.01e(L+X/\sqrt2)+(\sigma+3)\eta$. The additive term covers
$(1+e)^2\eta$ from the two input sums after scaling, and
$(1+\sigma)\eta$ from the final products. Together this costs at most
$$
 (3\rho G+9)eL+(2G+\sigma+4)\eta.
$$
Finally $\rho G\le\min(N,(\max(t,1/t)-1)/2)$ and $\eta\le2^{12}m$.
The three units of slack in the reported coefficient cover its final
rounding, and the reported floor exceeds the additive term.

## Synthetic checks and costs

From this directory run `../../venv/bin/python -B check86.py` and
`../../venv/bin/python -B cost86.py`. No held cases entered these checks.
[Independent checks](checks.jsonl) eliminate velocity directly in the
midpoint equations. They tested 858 exact rational and 299,468
160-digit decimal row prefixes. The largest observed decimal error
divided by $\sqrt{({\tt rel}\,L)^2+{\tt floor}^2}$ was 0.179.
Tests included constant, alternating, nearly coincident, delayed and
subnormal rows, the adjacent floats on both sides of $\sigma=64$, and
extreme scales. Scalar and NEON outputs agreed bitwise. The maximum
shape stayed finite, and 26 inadmissible cases were refused. These
observations supplement the proof.

[Wall measurements](cost.jsonl) include allocation, input screening,
Python calls and returning both arrays. They exclude input generation,
compilation, upstream work and subsequent use. Compilation and loading
took 1.140 s once. Over 41 calls per shape including the first on this
arm64 VM, wall times in milliseconds were

| n | N | $\sigma$ | First | 10th percentile | Median | 90th percentile | Median kernel CPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 800 | 1024 | 2048 | 37.36 | 1.91 | 2.42 | 3.54 | 2.25 |
| 801 | 1535 | 16384 | 34.17 | 3.17 | 4.27 | 6.91 | 4.14 |

The first allocation was much slower than repeated allocations. VM load
also varied. The benchmark releases each result before the next call.
Output storage is $16nN$ bytes. Total dense storage including the
contiguous input is $24nN$ bytes, excluding caller-owned originals if
conversion was necessary, allocator and Python overhead. The C recurrence
uses constant additional storage. It vectorizes across rows and is
sequential along time.
