# Checked midpoint march and an independent prefix test

## Working brief

Can the same inexpensive acceptance test cover a direct march, ParaDiag and a reused real basis? For the [cycle 77 midpoint problem](../../cycle77/wave/WAVE.md), a single sparse product per time node suffices for a conservative floating-point bound on every weighted prefix of one submitted history. The test uses only the original represented data and the returned fields. It assumes SPD, IEEE binary64 and the size limits below. It needs no information about the basis, factors or filter coefficients.

The direct solver passed all 25 tiny rational-reference histories. Among 100 direct and perturbed candidates, every finite bound dominated an independent dyadic enclosure of the ideal residual test. The largest ratio of the latter to the former reached 0.999999999874. A tiny nonzero input demonstrated the conservative refusal path. Major risks are accumulating local errors by the triangle inequality, very small prefixes and the memory required to retain all direct factors. The decisive comparison is a fresh large heterogeneous test charging setup, queries, checks, failures and release. No uniform all-input guarantee follows from a pass on one history.

## Contract and API

The caller supplies a real SPD CSR stiffness $A$ of order $1\le n\le8192$, integer entries, at most five stored entries per row and $\|A\|_\infty\le2^{28}$. The wrapper checks symmetry, positive diagonal, size and stencil restrictions, then relies on the caller for positive definiteness. Positive ordered spectral bounds are accepted for interface consistency. The certificate uses neither endpoint. The source $B$ is one real column. Represented binary64 data must satisfy $1\le N\le256$, $2^{-20}\le h_j\le16$, $|B_i|\le2^{40}$ and $|c_j|,|u_{ij}|,|v_{ij}|\le2^{160}$. Maintain these inputs and the plan unchanged during calls. Assume nearest-even binary64 arithmetic with correctly rounded FMA, square root and elementary operations, gradual underflow and no reassociation. The [C helper](march79.c) checks the rounding mode and gradual underflow at entry.

~~~python
import march79
march79.prepare()
plan = march79.fit(A, B, h, l, upper, cache=False)
result = plan.evaluate(c)
if result.stats["accepted"]:
    u, v = result.u, result.v
bound = march79.check(plan, c, candidate_u, candidate_v)
release_ns = plan.close()
~~~

The [Python wrapper](march79.py) accepts $B$ of shape $(n,)$ or $(n,1)$ and $h,c$ of shape $(N,)$ or $(N,1)$. Fields have shape $(n,N)$. Fortran-contiguous aligned binary64 fields pass directly to C. Others incur layout copies or a type error. A plan with caching off can check any method without constructing an LU. Numerical refusals return a bound above $10^{-6}$ or infinity. Failed candidates are diagnostic only. Invalid structure or shape raises an exception. Exactly zero forcing before the first active step requires identically zero fields. An entirely zero history then has bound zero. The criterion uses relative energy of the *exact* history, summed with weights $h_j$. The common factor two cancels.

## Exact residual argument

Write $x_j,y_j$ for the submitted displacement and velocity and start at zero. With $t=h_j$, $z=c_j$ and subscript $p$ for the previous step, put

$$
 r_u=x_j-x_p-t(y_j+y_p),\qquad
 r_v=y_j-y_p+t(Ax_j+Ax_p-2zB).
$$

The homogeneous midpoint map is orthogonal in energy. In each mode of eigenvalue $\lambda>0$, the inverse of the implicit factor scales the energy norm by $(1+t^2\lambda)^{-1/2}$. The error introduced at this step has energy norm at most

$$
 d_j=\sqrt{\|r_u\|^2/t^2+\|r_v\|^2}.
$$

Consequently the prefix error has norm at most $D_r$ where

$$
 D_r^2=\sum_{j\le r} h_j\left(\sum_{a\le j}d_a\right)^2,\qquad
 L_r^2=\sum_{j\le r} h_j(x_j^TAx_j+y_j^Ty_j).
$$

If $q\ge D_r/L_r$ and $q<1$, the relative error is at most $q/(1-q)$ by the reverse triangle inequality. This remains true after maximizing $q$ over prefixes. A zero initial prefix is checked explicitly. This argument follows the [tiny exact integer checker](../paradiag/CONTROL.md).

## Why the rounded check is conservative

Put $e=2^{-53}$, $w=2^{-1022}$, $\gamma_k=ke/(1-ke)$. Allow an absolute rounding error $e|s|+w$ for an exact operation result $s$. Uppercase $X,Y,P,F$ denote Euclidean norms of $x,y,p=|A||x|,B$, respectively. A bar denotes a computed norm. Both $Ax$ and $p$ use up to five FMAs per row. Save the previous $Ax$ vector in one scratch column. Norms use $n$ FMAs and a square root.

**Norm reduction.** Expanding an FMA dot product bounds the error by $\gamma_n \sum |a_i b_i|+2nw$. In particular any norm $Z$ of a stored vector is at most $(1+2^{-38})\bar Z+2^{-500}$ since $\sqrt{2nw}\le 2^{-504}$. This bound also covers $P$, whose entries first incur at most $\gamma_5 p_i+10w$ absolute error. It applies to the computed residuals as stored operands of the sum of squares.

**Local residual.** The code forms $\hat r_u$ with one sum, one difference and a final FMA. For $\hat r_v$, it forms the product $(-2t)z$, adds the product with $B_i$ to the velocity difference by FMA, then adds $t$ times the sum of the two computed stiffness products by FMA. Multiplication by two is exact. Each stiffness term traverses at most seven rounded operations. Each forcing or velocity term traverses at most three. Therefore

$$
\begin{aligned}
 \|r_u-\hat r_u\|/t &\le \gamma_2[(X+X_p)/t+Y+Y_p]+2^{-930},\\
 \|r_v-\hat r_v\| &\le \gamma_7 t(P+P_p)+\gamma_3(Y+Y_p+2t|z|F)+2^{-930}.
\end{aligned}
$$

Each component has fewer than 32 additive underflow terms. Subsequent factors amplify any one by at most $2^{42}$, including $|B_i|$ or $1/t$. Taking vector norms fits the displayed allowances. For the square root of the sum of the two scaled squared residual norms, the sum-of-squares bound and the remaining division, additions, multiplication and square root give

$$
 \sqrt{\|\hat r_u\|^2/t^2+\|\hat r_v\|^2}
 \le (1+2^{-37})\,\mathtt{sqrt(ru2/(t*t)+rv2)}+2^{-470}.
$$

The additive term accommodates the $2^{-500}$ norm allowances amplified by $1/t\le 2^{20}$ and square roots of scalar underflow errors. The bounds on $X,Y,P,F$ substituted in the two residual inequalities yield the following implemented local sum $a_j$

$$
 \mathtt{sqrt(ru2/(t*t)+rv2)}
 +e\left(3\frac{\bar X+\bar X_p}t+7(\bar Y+\bar Y_p)
 +8t(\bar P+\bar P_p+|z|\bar F)\right)+2^{-380}.
$$

Here $3e>\gamma_2$, $7e>\gamma_2+\gamma_3$, $8e>\gamma_7,2\gamma_3$. The largest additive norm allowance occurs for $F$, where $8et|z|2^{-500}\le 2^{-386}$. The other allowances sum to less than $2^{-460}$. Each remaining nonnegative arithmetic chain has fewer than 24 operations, and no scalar underflow term is amplified by more than $2^{168}$. Thus $d_j\le (1+2^{-36})a_j$ including rounding of the floor and sum.

**Energy lower estimate.** Let $E=x^TAx+Y^2$. Write $v_2$ for the computed squared velocity norm and $s$ for the rounded sum of $v_2$ and the FMA dot product of $x$ with the computed $Ax$. Expanding all paths gives

$$
 s\le E+\gamma_{n+6}(Y^2+XP)+2^{-840}.
$$

The stiffness underflow contribution is at most $10w\sum_i |x_i|$ times $(1+e)^{n+1}$, with less than $8nw$ for the outer sums. The positive integer diagonal implies $X\le P$, and symmetry implies $P\le 2^{28}X$. When $X\le2^{-425}$, $XP\le2^{-822}$. Otherwise both $X,P$ exceed $2^{-425}$, so the additive norm terms are negligible relative to both, bounded by $2^{-75}$ of their values. Together with the bound on $v_2$ this gives

$$
 Y^2+XP\le(1+2^{-35})(v_2+\bar X\bar P)+2^{-820}.
$$

The computed subtraction allowance $2(n+16)e(v_2+\bar X\bar P)+2^{-800}$ dominates $s-E$. Its nonnegative paths cost at most six additional roundings and $\gamma_{n+6}<(n+7)e$. After subtraction and clipping at zero the implemented energy is at most $(1+e)E$. Indeed a positive difference has operands separated by at least the binary64 spacing at $2^{-801}$, hence it is normal.

**Prefixes.** The computed positive energy sum is at most $(1+e)^{N+1}L_r^2$. The accumulated squared error estimate is at least $(1-e)^{3N+2}D_r^2/(1+2^{-36})^2$ by applying the nonnegative summation bound first to the local errors, then to the weighted sum of their squared cumulative values. Exact-zero leading states can be skipped in both sums. The active error accumulator contains at least the $2^{-380}$ floor before squaring. A positive weighted energy term exceeds $2^{-880}$. Hence all these prefix reductions are normal. The input limits imply squared accumulators below $2^{480}$ and a relative quotient between the square roots in the normal range whenever the denominator is positive. The code refuses on a zero denominator after activation. Multiplication by $1+2^{-34}$ covers the preceding factors and the square roots, division and multiplication. A ratio reaching one causes refusal. The same padding on the final $q/(1-q)$ covers its last three operations. All-prefix acceptance is conditional on the supplied binary64 fields and load history.

## Direct control and cost

The direct method factors $A+t^{-2}I$ by symmetric-mode SuperLU with minimum-degree ordering on $A^T+A$ and zero pivot threshold. It solves for the midpoint $p$ with right side $(x_p+t y_p)/t^2+zB$, then sets $x_j=2p-x_p$ and $y_j=2(p-x_p)/t-y_p$. If the final check fails it recomputes the history with one compensated residual correction per active step and checks again. The correction solves against $(x_p+t y_p+t^2 z B-p-t^2Ap)/t^2$, estimated using FMA product residuals and TwoSum. Neither this candidate generation nor the quality of SuperLU enters the certificate.

Caching factors all $N$ shifted matrices in setup. Streaming factors only active steps and releases each factor immediately. Prefixes of zero force cost no substitutions. A failed history requiring a retry costs three substitutions per active step in total and two checks. Streaming also refactors the active steps on retry. A check costs $O((n+\mathrm{nnz}(A))N)$ with one $n$-entry work vector on the fast layout path.

The setup and query dictionaries use CPU nanoseconds. Factor, solve, certification and other times partition each total. The solve total includes vector updates and any correction, with correction time reported as a subset. Cached release is separately returned by `close()`. The memory model estimates each SuperLU factor as $12\,\mathrm{nnz}_{LU}+40n+16$ bytes from the stored count, index arrays and permutations. Query estimates include retained data, outputs, a vector allowance and, for streaming, the shifted matrix and largest factor. These are storage estimates excluding Python objects, allocator overhead and opaque SuperLU workspace. The setup estimate allows three copies of input data and index work. Cache retention and estimates can differ from peak resident memory.

## Reproduction and scope

From the workspace root

~~~sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 work/venv/bin/python -B work/cycle79/march/test79.py
~~~

The [test](test79.py) solves the first-order block system by exact rational elimination for five operators/loads and five six-step histories. It compares every finite returned bound against the exact squared relative errors and a separate rational residual test with square roots enclosed on a $2^{-512}$ grid. Including perturbations, 47 of 100 candidates passed at $10^{-6}$. The largest accepted exact error was $5.305\times10^{-9}$ rounded up and the largest direct bound was $5.045\times10^{-10}$ rounded up. A $2^{-500}$ initial active force incurred the correction and a second refusal in both modes.

In the [tiny timing diagnostic](small79.log), a $12\times12$ heterogeneous grid and 16 distinct steps used 95,920 estimated bytes streamed versus 535,876 cached. Five paired runs after warmup gave median setup costs 1.617 and 13.499 ms, query costs 8.684 and 1.410 ms including checks of 0.333 and 0.328 ms, and releases 0.002 and 0.096 ms, respectively. The fitted crossover is 1.65 queries. An [earlier run](before_zeros.log) before removing explicitly stored zeros from the input pattern gave 0.96 on the same zero-free example. This variability precludes a general performance conclusion. See [raw timings](small79.csv) and [earlier timings](before_zeros.csv). No held-out inputs were used.
