# A setup-only wave certificate for an arbitrary real forcing history

## Working brief

Can repeated real midpoint factors certify a complete wave history at high Courant numbers, including rounded assembly? Use the exact discrete SPD problem and the weighted prefix energy from [cycle 77](../../cycle77/wave/WAVE.md), one fixed nonzero real spatial load, arbitrary real temporal coefficients, zero initial state and binary64 operations within range. The key is a load-dependent lower bound from the norm of a single injected impulse. It survives temporal cancellation and costs no extra solve. A checked interpolation matrix accepts rounded sites directly. A defect recursion certifies the fictitious spatial march and bounds the stiffness norm of its midpoint velocities without multiplying by the largest frequency. Scalar filters and final dense products are charged separately.

The small check below accepts a 32-step, nine-factor field at Courant number 178. At Courant number 2851 straightforward residual checks fail the tolerance even when three observed errors are tiny. Spending the extra solve on an unrounded midpoint correction recovers a certificate below $2.75\times10^{-8}$. A separate three-node SPD construction proves that sufficiently stiff systems can preclude accurate binary64 output even after exact solves. The remaining limitation is dense all-time reconstruction. Factor savings alone imply no speedup. The decisive next experiment is a matched-guarantee crossover against direct marching where sparse factor storage dominates.

## One lower bound for all temporal inputs

Write $\tau_j=2h_j$, $H_h=I+h^2A$, $z=(A^{1/2}u,v)$, and $\|z\|_r^2=\sum_{j\le r}\tau_j\|z_j\|^2$. The exact step is an orthogonal Cayley map $S_h$ plus the injected force $Bc_j$. In each scalar mode the injection vector is
$$
 \frac{\tau_j}{1+(h_j\omega)^2}(h_j\omega,1)^T B_\omega c_j.
$$
Hence
$$
 \|z_j-S_{h_j}z_{j-1}\|=\tau_j |c_j|\sqrt{B^TH_{h_j}^{-1}B}
 \quad\ge\quad \tau_j |c_j| g,\qquad
 g=\frac{|x^TB|}{\sqrt{x^TH_{h_{\max}}x}}.
$$
Take any trial $x$ with nonzero numerator, for example the first midpoint of the fictitious orbit with the largest replacement halfstep first. The ratio can be enclosed directly. Reject if its lower bound is zero. Weighted triangle inequality and $z_0=0$ give
$$
 \|\tau c\|_r\le (1+\sqrt\rho)\|z\|_r/g,\qquad
 \rho=\max_{j>1}\tau_j/\tau_{j-1}
$$
with $\rho=0$ for one step. Let $C_j=\sum_{k\le j}\tau_k|c_k|$. Weighted Cauchy–Schwarz gives
$$
 \|C\|_r\le K\|z\|_r,\qquad K=\frac{1+\sqrt\rho}{g}
 \left(\sum_{j\le N}\tau_j\sum_{k\le j}\frac1{\tau_k}\right)^{1/2}.
$$
This estimate covers every prefix simultaneously. It gives no relative accuracy at a single cancelling time. A zero prefix requires an exactly zero returned prefix. A rank-deficient load chart cannot use the same argument on uncompressed coordinates.

## Arbitrary represented sites, no certified trigonometric roots

Use the original $N$ halfsteps and $M=N$ replacement halfsteps $a_k$ with the positive rational multiplier $R$ of cycle 77. Independently certify $\sup_{\lambda\ge0}|R-1|\le\epsilon_R$ by its exact Chebyshev test. For each $k$, $q_k(\lambda)$ is the midpoint velocity in the unforced scalar orbit on the replacement steps starting at $(0,1)$. Let $Q_{:k}=q_k(A)B$. Choose any distinct positive represented frequencies $\omega_i$, $x_i=\omega_i^2$ **without rounding the square**, and positive represented scalings $s_i,\ell_k$. Near the cycle 77 choices the following matrix is close to orthogonal,
$$
 H_{ik}=s_i q_k(x_i)\ell_k,\qquad L=\operatorname{diag}(\ell_k),\qquad G=QLH^{-1}.
$$
Use a verified $\eta\ge\|H^{-1}\|_2$. The program computes exact rational scalar samples and floors $H$ entrywise to a dyadic matrix $H_0$ with spacing $2^{-140}$. Set $\delta=M2^{-140}$. One admissible bound is
$$
 \eta=\left(\sqrt{1-\|I-H_0^TH_0\|_F}-\delta\right)^{-1}
$$
when the radicand and denominator are positive. Failure means refusal. The positions of the roots and their approximation errors need no further analysis. For each time $j$, solve the scalar problem with unit spatial load and forcing $c$ at each $x_i$, and put $y_{ij}=(\omega_i u_{ij},v_{ij})$. The exact multiplied physical fields are
$$
 R(A)u_j=G\,\left(\frac{s_iR(x_i)}{\omega_i}y_{ij,1}\right)_i,\qquad
 R(A)v_j=G\,\left(s_iR(x_i)y_{ij,2}\right)_i.
$$
Indeed each scalar response times $R$ is a proper rational function with the replacement denominator and numerator degree below $M$. Invertibility of $H$ makes the $q_k\ell_k$ a basis, and the right sides interpolate at all $M$ sites. This uses the span theorem and does not evade it. The complete history's two spatial ranks can each reach $N$.

## Charging every inexact spatial solve and stored entry

Use the actual incoming orbit state $(\widehat u,\widehat v)$ and any proposed midpoint $p$. All formulas here refer to exact real quantities computed or enclosed from the stored data. At halfstep $a=a_k$ define
$$
 r=H_a p-\widehat u-a\widehat v,\qquad
 \widehat q=(p-\widehat u)/a,\qquad (u_*,v_*)=(2p-\widehat u,2\widehat q-\widehat v).
$$
The energy distance of this predicted state from an exact step starting at the incoming state is
$$
 d=\frac{2}{a}\sqrt{r^TH_a^{-1}r}\le\frac2a\|r\|.
$$
Indeed the two displacement and velocity errors are $2H_a^{-1}r$ and $2H_a^{-1}r/a$. With any extra solve $t\approx H_a^{-1}r$ there are two choices.

* Keep $p$ and bound $\sqrt{r^TH_a^{-1}r}\le\sqrt{t^TH_at}+\|r-H_at\|$.
* Replace $p$ by the unevaluated difference $p-t$. The residual becomes $r-H_at$. The new predicted state and the recorded $\widehat q$ must use this corrected value. Rounding $p-t$ early can destroy the gain. If it is rounded, verify the resulting residual directly.

Let $D_0=0$. Update
$$
 D_k=D_{k-1}+d+\|(A^{1/2}(\widehat u_{new}-u_*),\widehat v_{new}-v_*)\|.
$$
This certifies the actual state by orthogonality. The midpoint velocity is both a velocity average and a scaled displacement difference, hence
$$
 \|\widehat q-Q_{:k}\|\le(2D_{k-1}+d)/2,
 \qquad \|A^{1/2}(\widehat q-Q_{:k})\|\le(2D_{k-1}+d)/(2a).
$$
The second inequality avoids the largest eigenfrequency. Set $W_u=A^{1/2}$ and $W_v=I$. Take $E_b$ to be the root sum of the squared column bounds above weighted by $\ell_k^2$ for $b=u,v$. For the **actual stored** matrix $\widehat G$, let
$$
 F_b=\|W_b\widehat G\|_F,\qquad
 J_b=\|W_b(\widehat G H_0-\widehat QL)\|_F+\delta F_b.
$$
Then $\|W_b(\widehat G-G)\|_F\le\eta(E_b+J_b)$. This bound includes any inaccuracy in forming or solving the dense interpolation system. All weighted quantities follow from quadratic forms with $A$, without a square root factorization.

## Floating-point queries

Take real arithmetic with round to nearest, unit roundoff $u_{\rm fp}=2^{-53}$, $\gamma_m=mu_{\rm fp}/(1-mu_{\rm fp})$, and $2Mu_{\rm fp}<1$. Require finite inputs, arithmetic within the relative-error model, including exact subnormals and zeros, and no overflow. Extend the exponent range or reject on range failures. Store correctly rounded coefficients from the exact rational expressions in $b=h_j\omega_i$. The scalar recurrence is
$$
 y_{ij}=\frac1{1+b^2}
 \begin{pmatrix}1-b^2&2b\\-2b&1-b^2\end{pmatrix} y_{i,j-1}
 +\frac{\tau_j}{1+b^2}\binom b1 c_j.
$$
Apply it as two ordinary three-term dot products. No unverified fast trigonometry enters. Set
$$
 t_i=(1+h_{\min}^2\omega_i^2)^{-1/2},\qquad
 \alpha=(1+2\gamma_6)^N(1+\gamma_2)-1,
$$
$$
 Z_u^2=\sum_i(t_i s_i R(x_i)/\omega_i)^2,\qquad
 Z_v^2=\sum_i(t_i s_i R(x_i))^2.
$$
The exact state norm at site $i$ is at most $t_i C_j$. Each step's local arithmetic perturbation has norm at most $2\gamma_6(\|\widehat y_{i,j-1}\|+t_i\tau_j|c_j|)$. This follows by the ordinary componentwise dot-product bound including coefficient rounding, since the absolute rotation matrix has norm at most $\sqrt2$. Induction by orthogonality bounds the state error by $[(1+2\gamma_6)^j-1]t_iC_j$. Round the combined output coefficient $s_iR(x_i)$ or $s_iR(x_i)/\omega_i$ once, then multiply. The exact assembly vector for field $b$ has norm at most $Z_b C_j$ and its perturbation at most $\alpha Z_b C_j$.

Use conventional binary64 products and sums for the final dense multiplication. Put $P_v=1$, $P_u=\sqrt{\max_i\sum_k |A_{ik}|}$. Its rounded contribution in weighted norm is at most $\gamma_{2M}(1+\alpha) P_b F_v Z_b C_j$, by the componentwise bound and $\||\widehat G|\|_2\le F_v$. This term **does** grow with the largest frequency. The result does not automatically cover mixed-precision BLAS, compressed storage, flush-to-zero, or a different scalar update.

Write $\mathcal L(a_u,a_v)=K\sqrt{(Z_u a_u)^2+(Z_v a_v)^2}$. One outward certificate for all prefixes and all supported histories is
$$
 \boxed{\epsilon_R+\eta\mathcal L(E_u,E_v)+\eta\mathcal L(J_u,J_v)
 +\alpha\mathcal L(F_u,F_v)+\gamma_{2M}(1+\alpha) F_v \mathcal L(P_u,1).}
$$
Require this sum to be at most the target tolerance. The reference is the exact discrete solution with represented input. Each term follows by stacking its per-time bound and using $\|C\|_r\le K\|z\|_r$. No cancellation condition is imposed on the time history.

## Work and limits

There are $M$ real spatial substitutions, or $2M$ if every midpoint uses a second solve. Repeated halfsteps can share one factor at a time. Spatial residual checks cost $O(M\,\mathrm{nnz}(A))$ actions and quadratic forms. Dense table formation and its residual cost $O(nM^2+M^3)$ arithmetic. Additional exact scalar work in this diagnostic can be expensive in bit complexity. Store $O(nM)$ field entries plus $O(MN)$ precomputed filter scalars or recompute them. A query needs no spatial solves or sparse actions. It requires $O(MN)$ filter updates, $O(nMN)$ dense arithmetic, and $O(nN)$ output if retained. The orbit is serial. The dot products dominate for long grids, and no parallel speed or economic crossover follows from the theorem.

A cheap fallback for a *particular* query is to verify a supplied physical history directly. For residuals $a_j=\Delta u_j-\tau_j\bar v_j$, $b_j=\Delta v_j+\tau_j A\bar u_j-\tau_jBc_j$, the step defect squared is $a_j^TAH_{h_j}^{-1}a_j+b_j^TH_{h_j}^{-1}b_j\le\|a_j/h_j\|^2+\|b_j\|^2$. Accumulate square-root bounds as prefix sums, take the weighted prefix norm of those sums, then compare to $\varepsilon/(1+\varepsilon)$ times a lower bound on the returned prefix norm. This costs one sparse action per step and can become pessimistic at high contrast. It cannot certify unseen histories.

## An output barrier even with exact solves

There is no uniform small relative error guarantee in this model for single binary64 nodal values at unrestricted Courant numbers. Set $L=2^{84}$ and choose
$$
 A=\begin{pmatrix}L&-L&1\\-L&2L&-L\\1&-L&L\end{pmatrix},\qquad
 B=\begin{pmatrix}1+2^{27}\\1/2\\1-2^{27}\end{pmatrix}.
$$
All entries are exact binary64. The antisymmetric vector $a=(1,0,-1)^T$ has eigenvalue $L-1$. On the symmetric subspace $(x,y,x)$ the quadratic form is $2L(x-y)^2+2x^2\ge(2x^2+y^2)/2$. Thus $A\succeq I/2$. The positive corner entries mean this example concerns general SPD matrices.

At the first step $h_1=c_1=1$, direct substitution gives
$$
 u_1=v_1=2(I+A)^{-1}B=\mathbf 1+2^{-56}a,\qquad
 \|(A^{1/2}u_1,v_1)\|^2=5+2^{-27}.
$$
The true endpoint difference is $2^{-55}$. If either returned endpoint displacement is below $1/2$, the bound $A\succeq I/2$ already implies a large energy error. Otherwise both binary64 values are multiples of $2^{-53}$. Their difference misses the true one by at least $2^{-55}$. Projecting the displacement error on $a/\sqrt2$ proves the relative lower bound
$$
 \frac{\sqrt{(L-1)/2}\,2^{-55}}{\sqrt{5+2^{-27}}}>3.8\times10^{-5}.
$$
This is the first prefix, so appending any bounded-ratio nonuniform continuation preserves the failure. It is independent of linear solver, table rank, conditioning of the interpolation sites, and summation algorithm. Permitting a compensated pair of values or a different representation of the returned field changes this obstruction. See [exact check](floor.py) and [log](floor.log).

## Small reproducible checks

Run from the workspace root.

~~~sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 work/venv/bin/python -B work/cycle79/waveguide/guide.py 32
work/venv/bin/python -B work/cycle79/waveguide/floor.py
~~~

[The diagnostic](guide.py) uses a 24-node Dirichlet line with dyadic varying edge weights and a $2^{-8}I$ shift. Every fourth edge starting at the second is stiff, with weights $2^{12}$ or $2^{20}$. There are 32 distinct halfsteps in $[1/2,63/64]$, permuted with a fixed seed, and nine distinct replacement steps. The verified multiplier bound is below $1.233\times10^{-9}$. The stated Courant number is $\max_j\tau_j\sqrt{\lambda_{\max}(A)}$. It is estimated for reporting and is not used in the certificate.

| Courant | Spatial setup | Substitutions | All-history upper bound | Largest observed relative error |
|---:|---|---:|---:|---:|
| 178 | Ordinary | 32 | $5.80\times10^{-8}$ | $1.29\times10^{-10}$ |
| 2851 | Ordinary | 32 | $1.70\times10^{-5}$ | $6.93\times10^{-10}$ |
| 2851 | Dual residual trial | 64 | $7.32\times10^{-6}$ | $6.93\times10^{-10}$ |
| 2851 | Corrected midpoint | 64 | $2.75\times10^{-8}$ | $1.28\times10^{-10}$ |
| 178 | Injected midpoint fault | 32 | $12.77$ | $1.96\times10^{-5}$ |

The bounds are rounded upward. The observations compare alternating forcing, a normal random history and a last-step impulse with an independent 90-digit tridiagonal march converted to binary64 before norm comparison. These observations are diagnostic estimates. The certificate uses rational checks and outward dyadic root bounds. The refined solve retains the difference exactly during setup. The original uncorrected setup would need a fresh orbit to retry, giving 96 total substitutions if a full failed 32-step setup preceded the 64-step fallback. The two methods in the middle rows are separate runs.

The driver deliberately evaluates rejected tables for error diagnostics. A production caller must refuse any table above tolerance. The guarded query uses NumPy range exceptions and verifies the represented scalar coefficient errors. The final check exercises underflow rejection. The proof assumes IEEE round-to-nearest arithmetic without flush-to-zero. See the [raw log](check.log). At high contrast the correction changes the orbit term from $1.70\times10^{-5}$ to roughly $5.02\times10^{-9}$, while the dense assembly term remains around $2.04\times10^{-8}$. The test is small and carries no performance claim.
