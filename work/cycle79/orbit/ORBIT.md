# A checked one-factor wave orbit

## Working brief

Can a single real factor give a usable binary64 certificate on all columns of the Cayley orbit at high Courant number? Assume the SPD stencil contract below and certify the represented system. A compensated displacement state keeps high-frequency rounding error out of later columns. Residual-triggered refinement delivers a scaled upper bound below $10^{-9}$ on four small cases, including a signed high-contrast path at Courant bound 208. A localized stiff load needs no corrections there, while a mixed load needs 119 extra substitutions in 128 steps. An 85-digit full-state reference checks 1,536 column bounds. The remaining obstacle is the cost of correcting almost every smooth step. The decisive test is whether setup amortizes, including certified synthesis, against equally checked direct marches.

## Interface and hypotheses

Call `orbit79.prepare()` once before timing. Then use `fit(A,B,h,M,l=17,upper=2**28,budget=7.5e-10)`. Its returned Fortran-contiguous arrays `u,v` have shape $(n,M)$. For $j=0,\ldots,M-1$ they satisfy
$$
 \| (\mathtt{u}_{:j},\mathtt{v}_{:j})-U^j Q\|_E\le \mathtt{err}[j],\qquad
 \mathtt{low}\le \|Q\|_E\le \mathtt{high},
$$
where $L(u,v)=(v,-Au)$, $U=(I+hL)(I-hL)^{-1}$, $Q=(I-hL)^{-1}(0,B)$ and $\|(u,v)\|_E^2=u^TAu+v^Tv$. These bounds refer to the exact discrete system on the supplied binary64 data. A synthesis procedure must also charge temporal approximation and output rounding.

The caller supplies valid, immutable real binary64 CSR data with signed 32-bit indices and offsets. Require $A=A^T\succeq lI$, $1\le l\le D_0=\mathtt{upper}\le2^{28}$, $1\le n\le8192$, at most five stored entries per row, integer entries with sum of absolute values per row at most $D_0$, $1\le M\le512$, $2^{-12}\le h\le2^{-5}$, and a real binary64 $B$ of shape $(n,)$ or $(n,1)$. The code checks the row restrictions but assumes the spectral floor and symmetry. A computed squared load norm outside $[2^{-32},2^{32}]$ or a computed squared norm above $2^{64}$ for a trial, correction or carried state component causes refusal. Arithmetic follows [the binary64 assumptions](../../../outputs/FracTransfer/REFINE.md), including correctly rounded FMA and square root, gradual underflow, round to nearest ties to even, no reassociation and no excess precision. No accuracy of sparse LU is assumed.

## Recurrence

Write $s=h^2$ exactly, $H=I+sA$, $D=1+sD_0$. Carry the scaled displacement $p=u/h$ as an unevaluated sum $p_h+p_l$ and the velocity $v$ as one number per site. With $p_h=p_l=0,v=B$ initially, propose $a=x+z$ from one solve and an optional correction. Let $r_*=p+v-Ha$. At the first step use $(p',v')=(a,a)$. Thereafter use
$$
 p'=2a-p,\qquad v'=p'-p-v .
$$
The error relative to an exact step from this stored state is $m_j\sqrt{r_*^TH^{-1}r_*}\le m_j\|r_*\|_2$ with $m_0=1$ and $m_j=2$ for $j>0$. This follows by substituting $a-H^{-1}(p+v)$ for the midpoint error in both fields. Orthogonality of $U$ in the energy norm allows summation of step bounds.

A displacement represented at every step by one binary64 number could accumulate a charge proportional to $M\sqrt{D_0/l}$. Instead the code rounds each reported displacement separately, measures its error, and propagates the compensated pair. This matters even when the exact displacement is in a smooth mode.

## Enclosing the defects

All vector norms below are Euclidean. Use $e=2^{-53}$ and $w=2^{-1022}$ with the local rounding allowance $e|t|+w$ for a result $t$. For readability the formulas omit additive underflow allowances until the scalar guard paragraph. Set
$$
 T=\|p_h\|+\|v\|+D\|x\|,\qquad
 E_1=4e\|r\|+8192e^2 T+32e\|p_l\|.
$$
The first pass returns an approximation $r$ to $p+v-Hx$ with error at most $E_1$. The uncorrected residual bound is $d=\|r\|+E_1$. For a candidate correction $z$ from solving with $r$, compute $q\approx r-Hz$ by ordinary FMAs and use
$$
 d=\|q\|+32e(\|r\|+D\|z\|)+E_1.
$$

Details for the first pass follow. TwoSum returns an exact signed tail under the stated arithmetic assumptions. In row $i$, set $C=(|A||x|)_i$ and $P=|p_h|+|v|+|x|+sC$, with scalar arguments indexed by $i$.

1. Accumulate a high and low part of $(Ax)_i$ by rounded products with FMA residuals and TwoSum additions. The high part has magnitude at most $2C+32w$. The sum of the magnitudes of the recovered product and addition errors is at most $32eC+64w$ for five products. Rounding the five product residuals and at most ten low additions costs at most $512e^2C+256w$. The low part has magnitude at most $64eC+128w$.
2. Split $s=s_h+s_l$ by FMA, exact in the stated range. For high and low parts $a,b$ of the sparse dot product, form $y=\mathrm{fl}(s_ha)$ and evaluate the low part $y_l$ by three FMAs for $(s_ha-y)+s_la+s_hb$. The omitted term is $s_lb$. Using $|s_l|\le es$ and the preceding bounds, the resulting pair has error at most $2048e^2sC+1024w$ and $|y_l|\le128esC+512w$.
3. Three TwoSum operations add $p_h,v,-x,-y$. The sum of absolute tails is bounded by $16eP+64w$. Summing these tails and $p_l-y_l$ costs at most $1024e^2P+8e|p_l|+128w$. Rounding the final high plus low costs at most $2e|r_i|+2w$. Taking vector norms and using $\||A|\|_2\le D_0$ gives the displayed allowance, up to $4096\sqrt n\,w$. For $q$, five FMA terms for the sparse product, a subtraction, the rounded square $s_h$ and one outer FMA cost at most $16e(\|r\|+D\|z\|)+32\sqrt n\,w$.

## State and output rounding

On the first step use TwoSum on $x,z$ to get the next pair $P_h,P_l$, and return the high part as the velocity. Subsequently compute
$$
 (b,c)=\operatorname{TwoSum}(2x,-p_h),\qquad
 (P_h,P_l)=\operatorname{TwoSum}(b,\mathrm{fl}(\mathrm{fl}(c+2z)-p_l)).
$$
Since $|c|\le e(2|x|+|p_h|)+w$, the error in $P_h+P_l$ relative to $p'$ is bounded by
$$
 d_p=32e(eT+\|z\|+\|p_l\|).
$$
For the velocity, use two TwoSum calls to subtract $p_h,v$ from $P_h$, add the two tails and $P_l-p_l$ in low precision, then TwoSum the high and low parts. Let $t$ be its final signed tail, or $P_l$ on the initial step. Each of the two intermediate subtraction tails has magnitude at most $2e(|P_h|+|p_h|+|v|)+4w$. Rounding the low part and dropping $t$ yields the bound
$$
 d_v=d_p+\|t\|+32e\left(e(\|P_h\|+\|p_h\|+\|v\|)+\|P_l\|+\|p_l\|\right).
$$
Store $u_o=\operatorname{fma}(h,P_h,\mathrm{fl}(hP_l))$ and compute $o=\mathrm{fl}(\operatorname{fma}(h,P_h,-u_o)+\mathrm{fl}(hP_l))$. The FMA in this check rounds a residual whose magnitude is bounded by $2eh|P_h|+2h|P_l|+2w$. A displacement output bound in energy is
$$
 d_o=\sqrt{D_0}\left(\|o\|+16eh(e\|P_h\|+\|P_l\|)\right).
$$
Each of these three estimates can use the additional allowance $4096\sqrt{nD_0}\,w$. The cumulative carried-state error adds $m_jd+h\sqrt{D_0}d_p+d_v$ each step. Only the current $d_o$ is added to the reported error.

## Injection norm and guards

For the initial uncorrected $x$, write $g=\|Q\|_E=\sqrt{B^TH^{-1}B}$. By Cauchy–Schwarz, $|g^2-B^Tx|\le g\|B-Hx\|\le gd$. If $[a,b]$ encloses $B^Tx$, then
$$
 \max\left(\frac{\|B\|}{\sqrt D},\sqrt{\max(a,0)}-d\right)\le g\le
 \min\left(\|B\|,\sqrt{\max(b,0)}+d\right).
$$

All C norm reductions are sums of squares by FMA. A computed sum for $n\le8192$ is bounded below by $(1-e)^n$ times the exact sum minus $nw$, and above by $(1+e)^n$ times that sum plus $2nw$. Each norm can therefore use a relative allowance $2^{-39}$ and an absolute allowance $2^{-490}$. The dot product for $g$ uses the interval centered on its FMA reduction with radius $2^{-35}(|\widehat{B^Tx}|+\widehat{\|B\|}\widehat{\|x\|})+2^{-400}$. This exceeds the reduction allowance $2^{-39}\|B\|\|x\|+2nw$ and also covers rounding the endpoints and their square roots before subtracting or adding $d$. In particular for a positive lower endpoint the squared perturbation from rounding its subtraction and root is bounded by $16e(|\widehat{B^Tx}|+\text{radius})+32w$, inside the slack. A negative endpoint is clamped to zero. The first $d$ and final upper bound are inflated by $1+2^{-35}$ and the final lower bound shrunk by $1-2^{-35}$.

For each positive term in the error bounds, a path from a norm reduction to the reported error has at most $M+100$ further scalar roundings, including the square $h^2$, partial sums and final guard multiplication. The factor $1+2^{-35}$ on the final result covers these losses and the norm allowance together. Add $2^{-400}$ to $E_1$ and to every step error. These floors cover all omitted underflow contributions since $n\le8192$, $D\le1+2^{18}$, $\sqrt{D_0}\le2^{14}$ and even $2^{40}$ times the additive norm allowance is below $2^{-400}$. A nonfinite or out-of-range trial or state is rejected. Proposals above the size limit are not used to produce bounds.

## Policy, costs and controls

The default correction policy tries to keep the cumulative error below the linear ramp ending at $7.5\times10^{-10}\mathtt{low}/\sqrt M$. A trial exceeding the current allocation before state rounding gets one correction. The policy does not certify success. Always use the returned `err`, including on steps that took the correction. Setting `budget=0` or `budget=math.inf` requests all or no corrections.

The `stats` dictionary records process CPU nanoseconds. The disjoint `factor_ns` (including CSC assembly and release), `solve_ns` and `cert_ns` (remaining work) sum to `total_ns`. `correction_ns` is included in `solve_ns`. The one real SuperLU factor uses symmetric mode, zero diagonal pivot threshold and MMD_AT_PLUS_A. There are $M$ initial solves and `ncorrect` more, with one short sparse pass per solve. `factor_bytes` estimates equivalent 32-bit-index binary64 CSC storage using SuperLU's reported stored nonzeros, two column-pointer arrays and two permutations. It excludes supernodal overhead and factorizer workspace. `csc_bytes` charges the shifted input separately. `orbit_bytes` counts the two stored fields and error vector, while `work_bytes` counts four work vectors, up to three live solver returns, and the scalar array. These are storage counts, not peak process memory.

Run from the workspace root.

~~~sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 work/venv/bin/python -B work/cycle79/orbit/check79.py
~~~

The [small diagnostic](check79.py) compares against an independent 85-digit dense full-state elimination on a signed 13-site path with extreme edge contrast and $M=128$. Define the scaled bound as $\sqrt M\max_j\mathtt{err}[j]/\mathtt{low}$. The same scaling with the exact norm and observed field errors gives the diagnostic observation. The table gives bounds rounded upward.

| Load | $2h\sqrt{D_0}$ | Uncorrected | Selective | Extra solves | Every step corrected |
|---|---:|---:|---:|---:|---:|
| Mixed, smaller step | 51.4 | $4.13\times10^{-9}$ | $7.51\times10^{-10}$ | 86 | $1.35\times10^{-12}$ |
| Lowest mode | 208.1 | $1.79\times10^{-8}$ | $7.08\times10^{-10}$ | 111 | $2.22\times10^{-12}$ |
| Local stiff contrast | 208.1 | $1.57\times10^{-13}$ | $1.57\times10^{-13}$ | 0 | $4.22\times10^{-14}$ |
| Mixed | 208.1 | $1.74\times10^{-8}$ | $6.87\times10^{-10}$ | 119 | $1.34\times10^{-12}$ |

The largest observed per-column error divided by its reported bound was 0.982 rounded upward. Corrupting both solves returned a scaled bound above one. The [log](check.log) also contains five-repeat median-run CPU diagnostics for a separate $16\times16$ problem. These small timings do not establish a crossover. For arbitrary nonuniform queries use the separate [direct check](../march/march79.py) on the actual output when a per-query fallback is desired.
