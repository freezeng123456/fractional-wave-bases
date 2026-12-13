# Independent fractional midpoint wave audit

## Working brief

Can we resolve narrow prefix error margins even when the forcing cancels across columns? For an integer weighted tensor grid and binary64 inputs, the audit uses verified spatial transforms, exact rational cancellation and a recentered Arb midpoint recurrence. It avoids eigenvalue gaps and step-ratio assumptions. All 3,073 tiny adversarial and 1,152 synthetic timing prefixes agreed with independent higher-precision solutions. The 1,025-step near-π/4 rotation case gave maximum upper error below $6.48\times10^{-17}$ at 192 bits. This audit addresses supplied histories only. Its cost is too high to count as a cheap online certificate. The decisive next use is to compare the frozen solver's all-prefix claims with lower and upper bounds on fresh data.

## Interface and target

Run from the project root with `PYTHONPATH=work/cycle63/deps:work/cycle82/oracle` and `work/venv/bin/python -B`.

~~~python
from fractions import Fraction
from ref82 import Oracle

o = Oracle(w0, w1, B, h, bits=192)
upper = o.check(Fraction(7, 13), c, u, v)
lower = o.last_interval[:, 0]
~~~

Positive integer path weights define $X,Y$, the two weighted path Laplacians with $m=1+|w_0|$, $r=1+|w_1|$, $n=mr$. Empty weights give one vertex. Set $A=17I+X\otimes I+I\otimes Y$ in row-major order, $G=A^\alpha$, $0\le\alpha\le1$. Use integer $B$ of shape $(n,2)$, finite positive float64 **halfsteps** $h$ of length $N\ge1$, integer or Fraction order, and finite float64 or complex128 arrays $c,u,v$ of shapes $(N,2),(n,N),(n,N)$. Each input float is interpreted as its exact binary value.

For exact physical solution $z_j=(u_{*,j},v_{*,j})$ starting from zero, write $\tau_j=2h_j$, $\bar z_j=(z_j+z_{j-1})/2$. The target satisfies

$$
 (u_{*,j}-u_{*,j-1})/\tau_j=\bar v_{*,j},\qquad
 (v_{*,j}-v_{*,j-1})/\tau_j=Bc_j-G\bar u_{*,j}.
$$

For each prefix $1\ldots k$, the returned bounds enclose $\|x-z\|_{G,k}/\|z\|_{G,k}$ with $x=(u,v)$ and

$$
 \|x\|_{G,k}^2=\sum_{j\le k}\tau_j\left(u_j^*G u_j+v_j^*v_j\right).
$$

A prefix vanishes exactly iff every force through it vanishes. On such prefixes the endpoints are both zero for exact matches and both infinite otherwise. Mismatches remain in all subsequent numerators. To recognize cancellation, [C76](../../cycle76/oracle/ref76.py) supplies the exact shear $q=p/d=B_{i1}/B_{i0}$ at a largest first-column entry, or zero for a zero first column. Use the integer columns $a=B_0$, $b=dB_1-pa$ and exact rational real and imaginary coefficients $c_0+qc_1,c_1/d$. The retained nonzero columns are independent. This separates true dependence from a large but nonzero cancellation.

## Transform bounds

As in [C79](../../cycle79/oracle/README.md), [C74](../../cycle74/reference/ref74.py) checks dyadic path transform proposals and residuals directly with Arb. For tensor transform $Q=Q_x\otimes Q_y$ and diagonal candidate spectrum $S\succeq I$, the code obtains

$$
 \|I-QQ^T\|_2\le\delta=d_x+d_y+d_xd_y,\qquad
 \|AQ-QS\|_F\le\rho=p_x\sqrt{r(1+d_y)}+p_y\sqrt{m(1+d_x)}.
$$

Here $d_i,p_i$ bound the path orthogonality and spectral residuals in Frobenius norm. Expanding the tensor products gives the bounds. In an eigenbasis of $A$, each entry of $A^\beta Q-QS^\beta$ is the corresponding residual entry multiplied by a divided difference of $t^\beta$, bounded by one on $[1,\infty)$ for $0\le\beta\le1$. The power defect vanishes for equal arguments. Hence its spectral norm is at most $\rho$, also at $\beta=\alpha/2$.

Write $H=S^\alpha$ and $P=\mathrm{diag}(Q^T,Q^T)$. In energy coordinates, the displacement transform $H^{1/2}Q^T u$ differs from $Q^T G^{1/2}u$ by at most $\rho\|u\|\le\rho\|G^{1/2}u\|$. Singular values of $Q$ lie between $\sqrt{1-\delta}$ and $\sqrt{1+\delta}$. Thus for $D=\delta+\rho<1$ and any prefix,

$$
 (1-D)\|x\|_{G,k}\le\|Px\|_{H,k}\le(1+D)\|x\|_{G,k}.
$$

At order zero the actual computation uses $P=I$, $G=H=I$ and all spatial error constants zero.

## Recentered recurrence and enclosure

For a modal value $s=H_{ii}$, halfstep $t$, forcing $f=(Q^T Bc_j)_i$, evaluate the midpoint update on the previous candidate $(a,b)$ with Arb

$$
 d=(1-t^2s)/(1+t^2s),\quad F=2t/(1+t^2s),\qquad
 a'=da+F(b+tf),\qquad b'=db+F(f-sa).
$$

Store the exact ball midpoints as $w_j$. Let $M_j$ bound their single-node $H$ energy norm and $r_j$ bound the energy norm of the component radii, including both real and imaginary components. Then $r_j$ bounds the difference from the exact update on the previous stored midpoints. Recenter at each step to avoid passing increasingly wide interval boxes through rotations.

The homogeneous update is an isometry in coordinates $(\sqrt{s}a,b)$. Forcing gain is $F\sqrt{1+t^2s}\le2\min(t,1)$ because $s\ge1$. The projected true history $Pz$ follows this same modal equation with additional force $(HQ^T-Q^TG)\bar u_{*,j}$, bounded by $\rho\|\bar u_{*,j}\|$. For the actual node discrepancy $e_j=\|w_j-Pz_j\|_H$,

$$
 \|u_{*,j}\|\le(M_j+e_j)/\sqrt{1-\delta},\qquad
 e_j\le e_{j-1}+r_j+b_j(M_j+M_{j-1}+e_j+e_{j-1}),\quad
 b_j=\frac{\min(h_j,1)\rho}{\sqrt{1-\delta}}.
$$

Starting from zero, compute upper bounds $E_j$ by

$$
 E_j=\frac{(1+b_j)E_{j-1}+r_j+b_j(M_j+M_{j-1})}{1-b_j},
 \qquad R_k=\sqrt{\sum_{j\le k}\tau_j E_j^2}.
$$

The code checks $b_j<1$. No step ratio enters this estimate. For $m_k=\|w\|_{H,k}$, $d_k=\|Px-w\|_{H,k}$, put $C=(1+D)/(1-D)$. Applying the two triangle inequalities in modal coordinates and the norm equivalence gives

$$
 \frac{\max(0,d_k-R_k)}{C(m_k+R_k)}
 \le \frac{\|x-z\|_{G,k}}{\|z\|_{G,k}}
 \le C\frac{d_k+R_k}{m_k-R_k}.
$$

All quantities are enclosed by Arb, including the transforms of supplied outputs and energy sums. Binary64 endpoints use the checked outward C74 conversion. Upper overflow returns $[0,\infty]$. Unresolved spatial or conversion checks, a nonfinite enclosure, or $m_k\le R_k$ on a known nonzero prefix cause refusal. Use one audit at a time per process because python-flint precision is process-global. These checks verify an individual order and supplied history. They do not certify untested orders, directions or shifts.

## Reproduction and cost

~~~sh
export PYTHONPATH=work/cycle63/deps OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work/venv/bin/python -B work/cycle82/oracle/test_ref82.py
work/venv/bin/python -B work/cycle82/oracle/bench_ref82.py
~~~

* [Tiny checks](test_ref82.log) compare 2,048 brackets to direct 1,536-bit complex physical solves with analytic tensor powers for fractional cases, heterogeneous operators at the endpoints, near-dependent columns, mixed field types, step jumps by $2^{50}$, and orders near zero and one. Another 1,025 brackets use 4,096-bit physical solves for sustained near-π/4 rotations. Separate assertions exercise exact dependence, terminal cancellation, subnormals, overflow, cache invalidation and refusals.
* [Timing checks](bench_ref82.log) use a synthetic $30\times34$ grid with 96 halfsteps, $\alpha=7/13$, $B_1=2^{54}B_0+\mathbf1$ and forcing coefficients $(-2^{54}f,f)$. A separate 768-bit scalar midpoint solve for the constant mode checks 1,152 brackets. It distinguishes relative perturbations $0.999\times10^{-6}$ and $1.001\times10^{-6}$ for real and complex fields. No held data were used.

| Audit cost in seconds | Setup | Fresh target | Comparison | Peak process MiB |
|---|---:|---:|---:|---:|
| Real, 3-run median | 0.102 | 0.429 | 0.516 | 60 |
| Complex, one run | 0.111 | 0.825 | 1.155 | 83 |

Peak memory is the largest observed process high-water mark for each group. These are reference costs, separate from solver certification. Construction time is `setup_seconds`. Each `last_seconds` includes `last_target_seconds` for formation of a fresh modal history in $O(nN)$ arithmetic and storage. Only the last order and exact force bytes with dtype are cached. A cache hit has zero target time. Each comparison costs $O(nN(m+r))$ arithmetic for the projected fields, or $O(nN)$ at order zero. Call `clear_cache()` to release the history.
