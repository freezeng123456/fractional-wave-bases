# Grouped real halfsteps and a second wave-history check

## Working brief

Can a few real factors advance nonuniform midpoint waves while certifying the delivered histories? On the [march79 contract](../../cycle79/march/MARCH.md), a conservative two-scalar recurrence uses one solve per basis column. Its energy balance covers every time prefix in exact arithmetic. The established residual check verifies each query. It sometimes refuses even a history independently rounded from a 100-digit reference. A compensated second check plus eight sparse projection steps passes that example and all 270 development histories. Tiny rational tests also cover deliberately corrupted candidates. This provides a guarantee for each accepted history. A uniform floating-point guarantee over future queries remains open. The next test should charge pole design, assembly, primary checks, fallback and refusals against direct marches using the same acceptance rule.

## Interface and cost

~~~python
import apply80
apply80.prepare()
plan = apply80.fit(A,b,steps,ref,poles,l,upper)
ans = plan.evaluate(c)
if ans.stats["accepted"]:
    u,v = ans.u,ans.v
~~~

Require an integer symmetric positive definite CSR stiffness with at most five stored entries per row, order through 8192 and absolute row sums at most $2^{28}$. The caller guarantees SPD. Keep the plan and arguments intact during calls. Supply ordinary unmasked binary64 vectors. The actual halfsteps satisfy $2^{-14}\le h_j\le2^{-3}$, $\max h_j/\min h_j\le64$ and $1\le N\le256$. Supply $1\le M\le512$ actual replacement halfsteps $p_i$ in the same interval with equal entries grouped consecutively. The reference is finite and positive. Its value cancels algebraically. The forcing is a fixed velocity column $|b_i|\le2^{40}$ times a history $|c_j|\le2^{160}$. The spectral bounds are positive, finite and ordered. They are unused in the checker. Both returned fields have shape $(n,N)$. Failed candidates are diagnostic only.

[apply80.py](apply80.py) streams one LU per distinct replacement halfstep using the same canonical sparse matrix template and SuperLU configuration as [march79](../../cycle79/march/march79.py). Setup uses $M$ substitutions and retains $2nM$ basis entries plus inputs. The [coefficient kernel](apply80.c) needs $O(MN)$ arithmetic, two 256-entry scratch vectors and an $M\times N$ query matrix. Two dense products reconstruct the histories. Primary checking takes one sparse pass per time step. Calling `fit(...,fallback=False)` disables the second check. The standalone `apply80.sharper(march_plan,c,u,v,iterations=8)` accepts a `march79.fit` plan. The second check uses at most ten sparse passes per active step at the default setting, four scratch vectors and zero factorizations. Every query attempts the primary check. Setting `iterations=0` disables projection in the standalone checker.

Setup and query stats report process CPU nanoseconds and numeric payload estimates in bytes. Setup `solve_ns` includes field updates, `factor_ns` includes release, and `factor_bytes` is the largest LU estimate using the march79 convention. Query `cert_ns` includes the primary check and any fallback. `nretry` counts primary refusals sent to the fallback and `nfailed` counts finally refused histories. `peak_bytes` is an estimate for arrays and sparse factor payload. Measure process RSS separately for BLAS, SuperLU, Python and allocation overhead.

## Exact conservative recurrence

Put $L(u,v)=(v,-Au)$, $B=(0,b)$, $Q_t=(I-tL)^{-1}$, $J_t=2Q_t-I$. Start from zero with
$$
X_j=J_{h_j}X_{j-1}+Q_{h_j}B y_j,\qquad y_j=2h_j c_j.
$$
For a replacement halfstep $p$, initialize $d_0=0$ and process times in order.
$$
q_j=\frac{h_j-p}{h_j+p},\qquad
d_j=y_j-q_j(y_j+d_{j-1}),\qquad
y'_j=d_{j-1}+q_j(y_j+d_{j-1}).
$$
Emit the entire row $d$ and use $y'$ as the next input. Write $X'$ for the history driven by $y'$. Then
$$
X_j=Q_p B d_j+J_p X'_j.
$$
Indeed $d_j+y'_j=d_{j-1}+y_j$ and $-h_j d_j+p y'_j=h_j d_{j-1}-p y_j$. Multiplying the proposed identity by $(I-h_jL)(I-pL)$ after substituting both time recurrences reduces it to these two equations by induction. Each cell also obeys
$$
d_j^2/p+(y'_j)^2/h_j=d_{j-1}^2/p+y_j^2/h_j.
$$
Summing on any rectangle of initial poles and times proves conservation on its boundary. The remaining error equals the residual history acted on by the product of the $J_{p_i}$. Equivalently it is the separated projection error of [MULTIPOLE §1](../multipole/MULTIPOLE.md). There, with $s=(p-\mathrm{ref})/(p+\mathrm{ref})$, the emitted coefficient including the spatial scaling is $(1+s)(I-sR)^{-1}v$.

The spatial columns are $Z_i=Q_{p_i}\prod_{k<i}J_{p_k} B$. Starting at $Z_1=Q_{p_1}B$, propagate directly by
$$
Z_i=\big[(1+r)Q_{p_i}-r I\big] Z_{i-1},\qquad r=p_{i-1}/p_i.
$$
This follows by applying $Q_{p_i}(I+p_{i-1}L)$ to the preceding filtered state. For input $(u,v)$ the displacement of $Q_p(u,v)$ is $x=(A+p^{-2}I)^{-1}(u+pv)/p^2$ and the velocity is $(x-u)/p$. The first column uses $(A+p^{-2}I)^{-1} b/p^2$ directly for velocity and multiplies by $p$ for displacement. This keeps filtered fields throughout even for stiff sources. All generator and product rounding is included in the subsequent residual checks.

## A tighter local energy enclosure

For a submitted step $(x,y)$ with predecessor $(x_0,y_0)$, set $t=h_j$ and form the same defects as the primary check.
$$
a=x-x_0-t(y+y_0),\qquad d=y-y_0+tA(x+x_0)-2t c_j b.
$$
Write $H=I+t^2 A$. The squared norm in energy injected at this step is exactly
$$
a^T A H^{-1}a+d^T H^{-1}d.
$$
The cross terms cancel in the squared norm of $(I-tL)^{-1}(a,d)$. The first term is at most $\|a/t\|^2$. For every real trial $q$,
$$
d^TH^{-1}d\ \le\ \|d-tAq\|^2+q^TAq.
$$
The difference equals $\|q-tH^{-1}d\|_{AH}^2$. The residual check can therefore improve its treatment of high-frequency defects with an inexpensive trial vector. The [fallback](sharper80.c) begins at $q=0$, $z=d$ and iterates
$$
\alpha=\frac{t z^TAz}{z^TAz+t^2\|Az\|^2},\quad
q\gets q+\alpha z,\quad z\gets z-\alpha(z/t+tAz).
$$
This minimizes the trial quantity along $z$ in exact arithmetic since $z=d-Hq/t$. In floating point the checker recomputes the final quantity independently and takes the smaller of this and the unprojected enclosure. Even a poor trial is admissible. Grossly oversized or nonfinite trials revert to zero.

For any upper bounds $\delta_j$ on these local errors, unitarity of $J_t$ gives
$$
D_r^2=\sum_{j\le r} h_j\left(\sum_{k\le j}\delta_k\right)^2,\qquad
L_r^2=\sum_{j\le r}h_j(x_j^TAx_j+y_j^Ty_j).
$$
Maximize $D_r/L_r$ over prefixes to get $\rho$. For $\rho<1$ the reverse triangle inequality gives $\rho/(1-\rho)$ relative to the exact discrete history at every prefix. The common multiplier two in the physical quadrature cancels. Exactly zero initial forcing requires zero submitted fields. Any unresolved nonzero prefix or $\rho\ge1$ causes refusal. The threshold is $10^{-6}$.

### Floating-point proof for the second check

Use the [primary checker's arithmetic assumptions](../../cycle79/march/MARCH.md), including gradual underflow, nearest-even binary64, correctly rounded FMA and square root, no reassociation, and intact verified CSR arrays. The proof allows the broader primary bounds $2^{-20}\le t\le16$ and $|x_i|,|y_i|,|c_j|\le 2^{160}$. Put $e=2^{-53}$, $w=2^{-1022}$ and $P=2^{28}$. Bound one rounding by $e$ times its exact magnitude plus $w$. The verified paths have ample exponent range. In particular a trial is bounded by $2^{220}$ componentwise before its final verification, so $tAq$ is bounded by $2^{252}$ componentwise, and the checked sums of squares are below $2^{530}$. Iteration arithmetic is untrusted. Arithmetic exceptions must be nontrapping.

**Compensated defects.** Let $m$ be the maximum componentwise sum $|x_i|+|x_{0i}|$, $k$ the analogous velocity maximum, and
$$
S=k+m/t+t(Pm+2|c_j|\|b\|_\infty).
$$
The absolute term sums of the scaled displacement and velocity defects are each bounded by $S$. For either stored component $s$ of $(\hat a,\hat d)$ approximating $(a/t,d)$, the error is bounded by
$$
8 e |s|+2^{16}e^2 S+2^{-800}.
$$

To see this, work first in the unscaled sum with absolute term sum $F\le tS$ or $F\le S$. `add_scalar` uses TwoSum, splitting each high addition exactly under gradual underflow. `add_two` adds the leading product and its FMA tail. The tail differs from the exact product error by at most $e^2$ times the term magnitude plus $2w$. For `add_three` with $p=\mathrm{fl}(xy)$, also add $\mathrm{fl}(\mathrm{fma}(x,y,-p)z)$. The difference from $(xy-p)z$ is bounded by $4e^2|xyz|+8(1+|z|)w$. Here $|z|\le2^{40}$. There are at most 13 high terms, at most 40 additions into the low accumulator, and each high partial sum is bounded by $2F+2^{-920}$. The total absolute size of all low contributions is below $64e F+2^{-900}$ by summing the high addition errors and product tails. With $\gamma_j=je/(1-je)$, the low accumulation adds at most $\gamma_{40}$ times this size plus $80w$. Thus before combining high and low, the total discrepancy is below $2^{15}e^2 F+2^{-880}$. One final addition and possible division by $t$ establish the stated component estimate, allowing the error relative to the returned component. Since $\sqrt{2n}\le128$, a joint norm allowance is
$$
8e\sqrt{\|\hat a\|^2+\|\hat d\|^2}+2^{23} e^2 S+2^{-790}.
$$
The code uses $16e$ in the first term and $2^{-380}$ for the aggregate absolute floor. $S$ uses positive operations of depth below 16. Its rounding and that of the remaining scalar evaluations are covered below.

**Dot products and trial verification.** All norm-squared reductions have relative error at most $\gamma_n<2^{-39}$ plus additive $2^{-990}$. For any covered $f$, a computed $f^TAf$ using at most five row FMAs and $n$ further FMAs has absolute error bounded by
$$
2^{-39}P\|f\|^2+2^{-770}.
$$
Indeed $\gamma_{n+6}<2^{-39}$ and $|f|^T|A||f|\le P\|f\|^2$ by symmetry and the row bound. Underflow in a row product is multiplied by at most $2^{220}$ before reduction, and $16n\,2^{220}w<2^{-770}$. The extra scalar sum for velocity still fits $\gamma_{n+6}$. It follows that adding $2^{-37}P\widehat{\|q\|^2}+2^{-700}$ to the trial quadratic form gives a true upper bound. Subtracting $2^{-37}(P\widehat{\|x\|^2}+\widehat{\|y\|^2})+2^{-700}$ from the computed field energy gives a lower bound. For both operations the factor-four margin over $2^{-39}$ covers the rounding of norm reductions, the guard expressions and the final addition or subtraction. Negative lower energies are replaced by zero.

The independently recomputed vector $\mathrm{fl}(\hat d-tAq)$ differs from the desired vector with stored $\hat d$ by at most
$$
8e(\|\hat d\|+t P\|q\|)+2^{-950}
$$
in norm from the five row products and one final FMA. The code adds $16e$ times the corresponding norm expression. Errors in $(\hat a,\hat d)$ enter either candidate additively by the triangle inequality in the direct sum of the residual and trial energy spaces.

**Final padding.** For either choice the exact local contribution is at most $1+2^{-34}$ times the returned local number. The norm reductions contribute at most $2^{-39}$ relative error before square roots. Their additive absolute errors become at most $2^{-495}$ after square roots, with any subsequent factor $tP\le2^{32}$. The remaining positive scalar operations per path have depth below 64, so the relative allowance exceeds $4\cdot2^{-39}+\gamma_{64}$. All these absolute remainders fit the $2^{-380}$ floor. The minimum of two such upper bounds is valid. Each active local number is at least $2^{-380}$. A positive guarded field energy is a difference at scale at least $2^{-700}$ and is at least $2^{-754}$ by binary64 spacing. Consequently active squared sums do not underflow. At most 256 terms contribute to each of the nested positive accumulations. Their relative errors, the square roots and division fit $\gamma_{4N+16}<2^{-42}$. Multiplying the computed ratio by $1+2^{-27}$ therefore gives an upper bound. For a stored ratio below one, a second factor $1+2^{-27}$ covers the final subtraction and division. Exact zero histories bypass the ratio and return zero.

## Development evidence

[Small tests](test80.py) and [checked log](test80_checked.log) compare all prefixes by exact rational elimination on five tiny systems. For each exact or perturbed history, an independent exact solve with $I+t^2A$ gives the optimum local injected energy. Dyadic upper and lower square roots at 512 binary places enclose its ideal accumulated triangle test. Of 300 checker configurations (0, 1 or 8 trial iterations), all 188 finite bounds cover both that ideal value and the exact relative error. 154 pass tolerance. The largest exact error divided by its finite bound was 0.999999742. A deliberately inadequate four-pole inventory failed its six-step test as intended. Its independently evaluated separated error identity agreed within $3.70\,10^{-16}$ in absolute value.

A more revealing example has 32 sites, $A=I+(2^{26}-1)L_{\rm path}$ with the unit-weight path Laplacian, $b=\mathbf1/\sqrt{32}$, $c=\mathbf1$, $N=M=256$ and $h=p=1/8$. The uniform mode has eigenvalue one. The following bounds refer to the same two submitted histories.

| History | Primary | Compensated | One trial step | Eight trial steps |
|---|---:|---:|---:|---:|
| Independently rounded 100-digit scalar mode | 6.14e-6 | 5.57e-14 | 5.57e-14 | 5.57e-14 |
| Grouped basis | 8.48e-6 | 2.36e-6 | 4.62e-7 | 6.79e-8 |

The empirical maximum prefix error against that rounded reference was $1.17\,10^{-8}$. The first line isolates the effect of the primary $|A||u|$ guard. The second shows the additional benefit of spatial projection. A [development stress check](stress80.py) of nine sources, five exact pole inventories and six histories each had 20 primary refusals in the [initial log](stress80.log). All 270 pass [with fallback](stress80_fallback.log). Exact inventories exercise synthesis and rounding. These are development checks and offer no evidence about optimal pole selection or query break-even on held-out systems.

