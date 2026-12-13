# One-pole wave transfer in floating point

## Working brief

Can a scalar filter charge rounding once for all temporal histories, including tiny prefixes and cancellation? For one real load and bounded binary64 halfsteps, factor each root recurrence into a unit phase times a prefix sum. Check the roots with Arb, accumulate the reusable phases in fixed point, then use a binary64 scan and a specified Fourier transform. The coefficient error bound below is valid for every weighted prefix. A 320-bit direct recurrence and polynomial evaluation gave errors below $1.8\times10^{-15}$ for the scan on five small controls. Those observations cover only the scalar filter. The full solver still needs the interpolation, spatial orbit, and final assembly charges. The decisive comparison is the cost at matched certified accuracy, including refusals, against direct marching.

## Contract

Use [filter79.py](filter79.py) and [filter79.c](filter79.c). Call `prepare()` before timing and `plan=fit(steps,h,M)` to build the reusable tables. Here `steps` are **halfsteps** $h_j$, $\tau_j=2h_j$, $1\le N\le256$, and $M=2,4,\ldots,512$. The halfsteps and reference are binary64 in $[2^{-12},2^{-3}]$ with $1/4\le h_j/h\le4$. Each element of the real binary64 load $c$ is zero or has magnitude in $[2^{-100},2^{100}]$. Preserve the plan, use a fixed IEEE environment with round-to-nearest, gradual underflow and nearest integer-to-binary64 conversion, and avoid concurrent changes to the global Arb precision during setup.

Write $b_j=(h_j-h)/(h_j+h)$ and define the following exact functions on the $M$ roots of unity $z$.
$$
 G_j=(z-b_j)/(1-b_jz),\quad K_j=(1-b_j)/(1-b_jz),\quad
 F_j=G_jF_{j-1}+K_j\tau_jc_j,\quad F_0=0.
$$
Let $C_{:j}$ be the ascending real coefficients of the interpolating polynomial of degree below $M$ for $F_j$. Define $\|V\|_r^2=\sum_{j\le r}\tau_j\|V_{:j}\|_2^2$. Every prefix satisfies
$$
 \|\widehat C-C\|_r\le E\|\tau c\|_r,\qquad
 \|C\|_r\le H\|\tau c\|_r.
$$
For `ans=plan.evaluate(c)`, $\widehat C$ is `ans.coef`, binary64 $(M,N)$ in Fortran order, $E$ is `ans.bound=plan.bound`, and $H$ is `plan.gain`. The optional `serial=True` replaces the scan by a serial sum and uses `plan.serial_bound` as `ans.bound`. A zero input prefix produces exactly zero columns. These bounds are relative to the weighted input. A separate lower bound on physical energy is required, e.g. the impulse argument of [GUIDE.md](../waveguide/GUIDE.md). The exact interpolant's error at spatial frequencies is separate, see [SPACE.md](../skeptic/SPACE.md).

## Setup independent of the history

For $P_j=\prod_{i\le j}G_i$ with $P_0=1$, unitarity gives
$$
 W_j=\tau_j(1-b_j)\overline{P_{j-1}}/(z-b_j),\qquad
 F_t=P_t\sum_{j\le t} W_j c_j.
$$
This requires only a scalar sum per root and a final pointwise multiplication. Only the upper semicircle is stored.

Put $u=2^{-53}$ and $q=2^{-61}=u/256$. All fixed-point rounding is nearest with spacing $q$. Arb at 160 bits verifies the unique integer $\lfloor x/q+1/2\rfloor$ for each exact root component $x$. The rational $b_j$ is rounded exactly with integers since all halfsteps are multiples of $2^{-64}$. Use capitals $X,Y,B$ for the rounded $x=\Re z,y=\Im z,b=b_j$. In units of real numbers let $[\cdot]$ round to the lattice. The C table uses
$$
 D=[(X-B)^2+Y^2],\qquad T=[B^2],\qquad
 L=([(1+T)X]-2B)+i[(1-T)Y].
$$
For $d=|z-b|^2$ one has $0.16\le d\le2.56$ and $dG=(1+b^2)x-2b+i(1-b^2)y$. The perturbation of $z-b$ is at most $\sqrt5 q/2$. Squaring and rounding gives $|D-d|<4.08q$. Also $|T-b^2|<1.101q$, so the two component errors of $L$ are below $3.29q$ and $2.11q$. Thus $|L-dG|<3.92q$. Division and a final component rounding imply
$$
 |[L/D]-G|<52q,\qquad
 |[(X-B-iY)/D]-U|<39q|U|,\qquad U=1/(z-b).
$$
For the latter estimate divide $(1.12q/|U|+4.08q)$ by $0.16-4.08q$ and add $0.71q/|U|$, using $1/|U|\le1.6$.

The old fixed-point phase multiplies the rounded $G$, and its conjugate multiplies the rounded $U$. Each complex product uses exact double-width integers before one rounding per component. Induction bounds each relative error after step $j$ by $54jq$. Indeed the new phase error in units of $q$ is at most $54(j-1)(1+52q)+52+0.71$, and the second product replaces 52 by 39 and 0.71 by $0.71/|U|$. All stored real lattice components are below 3 in magnitude, including $D,L$, and exact products and dot products fit signed 128 bits at scale $2^{122}$. Positive-denominator ratios round by signed integer division. No floating-point division enters the phase recurrence.

Convert to binary64 and scale the second product by $\tau_j(1-B)$ in binary64. Writing $a=54N/256$, relative errors of the phase and the scaled summand $W_jc_j$ are bounded respectively by $(a+2)u$ and $(a+7)u$. The latter covers the cast of each component, the relative perturbation $q/(2(1-b))\le1.25q$, the cast of $1-B$, multiplication by $\tau_j$, scaling each component, and multiplication by $c_j$. The same bounds give zero error for a vanishing summand. The following derivation first uses the usual relative rounding model. A separate absolute term below handles underflow.

## Prefix scan and Fourier transform

Brent–Kung inclusive scan gives each term at most $D_s=2\lceil\log_2N\rceil$ additions on its path, including when $N$ is not a power of two. The serial control uses $D_s=N-1$. Real and imaginary additions cost at most $u$ times the modulus of their exact result. A complex multiplication using four products and two sums costs at most $(1+\sqrt2+\sqrt2u)u<3u$ times the product of moduli. With $S_t=\sum_{j\le t}|K_j\tau_jc_j|$, the computed root value has error at most
$$
 \left((1+(a+2)u)(1+(a+7)u)(1+u)^{D_s}(1+3u)-1\right)S_t
 \le (2a+13+D_s)u S_t.
$$
Here all quantities in $S_t$ refer to that same root. No step divides by a cancelling sum.

For $M=2^p o$ with $o$ odd, use a decimation-in-time transform with exact permutations and conjugate reflection. The roots at $1,-1$ are real. Each conjugated twiddle has absolute error at most $2u$ from Q61 rounding and conversion. Compare each stage in Euclidean norm after analytically dividing by the square root of its radix. The implementation postpones all normalization until a final division by $M$.

* The odd core is a direct $o$-point transform with balanced pairwise additions of depth $l=\lceil\log_2o\rceil$. Each output error before normalization is at most $(l+7)u$ times the sum of absolute inputs by the product bound and the rounding path. Cauchy–Schwarz and normalization give an operator error bound $g u$ where $g=(l+7)(1+\lfloor\sqrt o\rfloor)$ for $o>1$ and $g=0$ for $o=1$.
* A radix-two stage perturbs the second butterfly input by at most $6u$ relatively before the exact normalized butterfly, which is unitary. Rounding the two sums adds at most $u$ times their norm. Hence the per-stage error is below $8u$ times the input norm. This also covers the last stage, which projects to real parts and divides by $M$ with one additional $u$.

Let $\langle f\rangle=(M^{-1}\sum_{z^M=1}|f(z)|^2)^{1/2}$. The exact coefficient transform is an isometry from this root RMS to the coefficient norm. Since $|F_t|\le S_t$, the preceding error bounds multiply. For
$$
 L_*=\lceil108N/256\rceil+16+D_s+8p+g,
$$
one has
$$
 (1+(2a+13+D_s)u)(1+gu)(1+8u)^p(1+u)-1\le(L_*-1)u.
$$
The sum of first-order coefficients is below 1000 and all higher terms together are below $u$. Thus the column charge is $(L_*-1)u\langle S_t\rangle$ before underflow.

## Converting the charge to a prefix bound

The triangle inequality and geometric series at the roots give
$$
 \langle S_t\rangle\le\sum_{j\le t}\langle K_j\rangle|\tau_jc_j|,\qquad
 \langle K_j\rangle^2=\frac{h}{h_j}\frac{1+b_j^M}{1-b_j^M}.
$$
For the identity, expand the two reciprocal denominators in $|K_j|^2$. Only exponents differing by a multiple of $M$ survive averaging. Use $|b_j|\le3/5$ and weighted Cauchy–Schwarz to bound both $\|C\|_r$ and the weighted norm of $\langle S_t\rangle$ through $r$ by $H\|\tau c\|_r$ with
$$
 H^2\ge\frac{5^M+3^M}{5^M-3^M}
 \sum_{t\le N}\tau_t\sum_{j\le t}\frac{h}{\tau_j h_j}.
$$
Setup rounds each positive summand $A/A_j^2$ upward in units of $2^{-128}$ for $A=2^{64}h$, $A_j=2^{64}h_j$. Weighting by $A_t$ and taking an integer square root plus one in units of $2^{-32}$ gives the stored $H$ exactly. The code rounds $E=L_*uH$ upward by one binary64 neighbor.

For completeness a relative rounding plus absolute residual of at most $2^{-1074}$ per real operation covers underflow. Introduce the same relative factors on a companion graph with the absolute residuals suppressed. The setup has no small nonzero numbers requiring this charge. In the query all products after forming the summands have a fixed operand bounded by 2, and each addition uses at most two inputs. The maximum absolute perturbation can therefore grow by a factor of at most 3 per operation plus $2^{-1074}$. Every dependency chain has fewer than 300 operations, even for serial sums (one input multiplication, at most 255 additions, two operations for phase multiplication on a path, at most ten for the odd core, at most 27 radix-two operations and one division). Hence the output perturbation per real entry is below $4^{300}2^{-1074}$. The weighted norm amplification is at most $\sqrt{M\sum\tau_j}<256$. Every nonzero input prefix has $\|\tau c\|_r\ge2^{-117}$ and $H\ge1/2$. This is covered by the spare $uH$. Exact zero prefixes remain zero by causality. Overflow cannot occur at these scales, since $S_t\le256\cdot4\cdot2^{-2}2^{100}$ and an unnormalized transform amplifies by at most $M$ up to the small rounding factors.

## Sharper gain if interpolation is already checked

Suppose a separate certificate yields $\|I_MF(z)-F(z)\|_r\le e_M\|F(z)\|_r$ for every point $|z|=1$ and prefix, as in [SPACE.md](../skeptic/SPACE.md). Integrating this inequality using the triangle inequality and Parseval gives
$$
 \|C\|_r\le(1+e_M)
 \left(\max_{1\le j\le N}\frac{h}{h_j\tau_j}
 \sum_{t=j}^N\tau_t\right)^{1/2}\|\tau c\|_r.
$$
Indeed, put $d_j=\sqrt{1-b_j^2}P_{j-1}/(1-b_jz)$. These functions are orthonormal for uniform continuous angular measure. Their norms follow by geometric series. For $j<k$ the product $\overline{d_j}d_k$ on the circle extends analytically to the disk with zero constant term, since the factor $G_j$ cancels the denominator $z-b_j$ and leaves a zero at 0. Now
$$
 F_t=z^{-1}P_t\sum_{j\le t}\sqrt{h/h_j}\,\tau_j c_j\overline{d_j}.
$$
Thus each integrated squared norm is $\sum_{j\le t}(h/h_j)|\tau_j c_j|^2$, yielding the stated maximum after swapping the sums. A caller may use this checked gain in place of the larger unconditional gain for the exact coefficient norm in assembly. The rounding bound $E$ still uses its original unconditional $H$.

## Costs and diagnostic checks

Setup uses $M/2+1$ checked roots and $N(M/2+1)$ fixed-point phase updates. The latter are serial in time, parallel across roots. Retained array bytes are $32N(M/2+1)+20M$. A query uses fewer than $2N$ complex row additions in the scan, one vectorized scaling and phase product per row, and $O(NM(p+o))$ transform work. Choose small $o$ for speed. The dependency depth after setup is logarithmic under independent row and butterfly execution. The supplied C implementation executes on a single thread and measures CPU time with `process_time_ns`. The serial option changes only the sum. Statistics count principal arrays, a conservative input copy and C work arrays. Python and Arb objects, library overhead and compilation are excluded from byte counts. Compile once outside the timing loops. Setup `total_ns` includes root checking, table generation, validation and bound computation.

Run `work/venv/bin/python -B work/cycle79/filter/check79.py` from the workspace root. The [small controls](check.log) use a separate 320-bit Acb recurrence, direct Horner evaluation of each returned polynomial at the roots and Parseval to check every prefix. They include roots $1,-1$, a cancelling endpoint, a $2^{-100}$ prefix before a $2^{100}$ suffix, leading zeros, nonuniform steps, and a zero history. Replacing the suffix by zero produced bitwise equal prefix columns. The largest observed scan ratio was $1.761\times10^{-15}$ rounded upward. In the 64-by-128 scalar timing control, median CPU times were 1.381 ms for setup, 0.115 ms for the scan query and 0.113 ms for the serial query. These are local diagnostics only. They establish no elapsed-time parallel speedup or PDE crossover.
