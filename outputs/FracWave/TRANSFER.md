# A checked response table for fractional waves

## Question and target

Can a single table of real spatial vectors return both nodal fields when the source history **and the spatial exponent** change? Fix
$$
 u'=v,\qquad v'=-A^\alpha u+Bc,\qquad (u_0,v_0)=0,\qquad 0\le\alpha\le1 .
$$
Use midpoint on full steps $\tau_j=2h_j$, with the supplied force at the midpoint. The fractional power is spectral. In the error measure
$$
 \|X\|_k^2=\sum_{j\le k}\tau_j(\|A^{\alpha/2}u_j\|_2^2+\|v_j\|_2^2),
$$
the norm changes with the query. The setup bound $b$ must imply $\|\widehat X-X\|_k\le b\|X\|_k$ for every prefix $k$, every admitted exponent and every admitted history. Zero prefixes must be exact.

**Contract.** Use [the C81 integer source and arithmetic conditions](../WaveBlock/CERTIFICATE.md), now with $17I\preceq A$, supplied integral absolute row bound $17\le H\le2^{28}$ and $1\le N\le128$. Require $2^{-14}\le h_j\le 1/8$. The implementation supports orders expressed as Python integers or fractions with integer numerator and denominator. An order is fixed over one history. The two-column history is real or complex binary64. Each nonzero real and imaginary component has magnitude in $[2^{-100},2^{100}]$. Independent int64 spatial loads are transformed exactly or refused. Supply the spectral floor, ordinary valid symmetric integer CSR and intact arrays throughout. Use nearest-even binary64, gradual underflow, explicit FMA and classical dot products using each term once, with no reduced precision, unsafe compiler transformations or nonclassical products. Use single-threaded precision contexts, correct arbitrary precision enclosures and library storage semantics. The checks may decline unsupported cases. An exception, failed numerical check or bound above $10^{-6}$ supplies no certified answer.

## Ideal table

For each replacement scale $p_i>1$, $a=17$, $b_0=2^{29}$, use
$$
 s_i=(b_0-a p_i^2)/(p_i^2-1),\qquad
 t=\sqrt{(\lambda-a)/(b_0-\lambda)},\qquad
 C_i(\lambda)=\cos\left(2\sum_{l=1}^i\arctan(p_l t)\right).
$$
The actual binary64 scales define the poles $-s_i$. Require positivity by the [contour check](../../work/cycle82/fraction/CONTOUR.md). The constant $C_0=1$ completes the basis. There are $K=M+1$ interpolation sites $x_i$ where the phase of $C_M$ plus $2\arctan t$ is an odd multiple of $\pi/2$. For a scalar temporal transfer $f$ let $\mathcal I f(\lambda)=\sum_i l_i(\lambda)f(x_i)$ denote its rational interpolant with denominator $\prod_i(\lambda+s_i)$ and numerator degree at most $M$.

The [contour argument](../../work/cycle82/fraction/CONTOUR.md) bounds the relative error operator for the two fields by a common $\epsilon$ in every weighted prefix. It pairs the growth of each midpoint wave with the decay of the rational interpolant on the **same contour point**. Separately maximizing those two effects loses the compensation. The result holds simultaneously for every spectral value in $[17,2^{29}]$, every order and every modal history. Summation in the orthonormal eigenbasis therefore bounds the error on the combined history without any condition number of $B$. The [independent review](../../work/cycle82/review/REVIEW.md) tested the continuum multiplier, all sampled products and selected exact modal histories.

The [cosine identity](../../work/cycle82/basis/BASIS.md) gives the cardinal coefficient matrix $L$ by an orthogonal transformation and a two-term recurrence, $l_i=\sum_j C_j L_{ji}$. A real shifted solve plus one correction advances the spatial cosine table. The [paired implementation](pair82.py) carries the two right-hand sides in Fortran order, two contiguous vectors at each basis index. It calls the same checked residual kernel once on each trial and once after correction for each source. The untrusted substitutions share one sparse LU per pole group. Each column has its own absolute radius. There is no trust in eigensolver or sparse solver accuracy.

## From spatial radii to an online calculation

Let $B=VD$ be the exact dyadic source chart. Offline the solver constructs the cardinal table $F_{ia}=l_i(A)V_a$ and radii $e_{ia}\ge\|\widehat F_{ia}-F_{ia}\|_2$. This includes the spatial radii above, the checked coefficient split and the transformation. The [fixed-point kernel](../../work/cycle82/bank/BANK.md) encloses each true site and supplies $L^{hi}+L^{lo}$ with absolute error below $2^{-96}$ per entry. The [Arb alternative](sites82.py) and [independent verification](../../work/cycle82/bankreview/audit.py) give separate checks.

To avoid paying for long accurate dot products one element at a time, quantize each row of $\widehat C$ and each column of $L^{hi}$ at its own binary scale, obtaining $X,Y$ with integer mantissas of magnitude at most $2^{21}$. Every partial sum in $XY$ is exact since $K\le513$. The two small products
$$
 (\widehat C-X)Y+\widehat C\,[(L^{hi}-Y)+L^{lo}]
$$
supply the remainder. Their roundoff is charged with absolute norm products, followed by one rounding charge against the measured cardinal column. See the [independent numerical audit](../../work/cycle82/numericreview/REVIEW.md) for the bound, normal ranges and floors.

Per request, use the exact integer lift and common power-of-two scale of C81. Call the exact normalized source coefficients $c'$. No entries are dropped. At each site $x_i$, enclose the frequency $x_i^{\alpha/2}$ to relative $2^{-96}$ in two binary64 words using Arb. If its enclosure is within $2^{-96}$ of one, the exact lower bound one justifies the pair $(1,0)$ even for orders too small to resolve the sign of the displacement from one. The [compensated time sweep](../../work/cycle82/temporal/TEMPORAL.md) returns physical scalar pairs. With $u_f=2^{-53}$, including one initial conversion of $c'$, the error of the pair at time $t$ for channel $a$ in its **site energy** is bounded by $5.1 u_f S_{ita}$, where
$$
 y_{ja}=\tau_j c'_{ja},\qquad
 S_{ita}=\sum_{j\le t}|y_{ja}|/\sqrt{1+h_j^2 x_i^\alpha}.
$$
Indeed conversion costs $u_f S$ by modal unitarity, then the compensated sweep costs at most $4u_f(1+u_f) S$. The exact pair itself has norm at most $S$.

## One setup test for all orders and histories

Write $P$ for adjacent sums, $J$ for prefix sums, $W=\operatorname{diag}(h)$ and $X$ for the true normalized combined history. For any real $V^Tz_a=e_a$, define $\mu_a=z_a^TAz_a/\|z_a\|^2$. The exact energy increment from the source has squared norm $y_j^*V^T(I+h_j^2 A^\alpha)^{-1}Vy_j$. By the dual inequality of C81 and Jensen's inequality for the spectral measure of $z_a$,
$$
 |y_{ja}|\le \rho_{ja}(\|X_j\|_E+\|X_{j-1}\|_E),\qquad
 \rho_{ja}^2=\|z_a\|^2(1+h_j^2\mu_a^\alpha).
$$
Use the least valid upper at each time and order interval from the exact integer moments of three dual trials. Two proposals use filtered loads synthesized from the just-computed table. No additional solve is required.

For one real arithmetic path with at most $d$ roundings per term, define
$$
 e'_{ia}= e_{ia}+\big[5.1u_f+(1+5.1u_f)\gamma_d\big]\|\widehat F_{ia}\|,
 \qquad \gamma_d=d u_f/(1-d u_f).
$$
The same [blocking and tree fallback](../WaveBlock/CERTIFICATE.md) controls $d$. The field error from replacing the exact table, calculating the site histories and performing the final products is bounded in physical energy at time $t$ by
$$
 \sum_{ia} e'_{ia} \max(1,H/x_i)^{\alpha/2} S_{ita}.
$$
This follows by comparing each site norm with $\operatorname{diag}(H^{\alpha/2},1)$ before taking absolute-value sums for the product charge. For any bin $[\beta,\eta]$ containing $\alpha$, use the right endpoint for both numerators, the left for the denominator and verified lower endpoints for $x_i$. Thus take
$$
 \theta_j=\sum_{a,i} \rho_{ja}(\eta)e'_{ia}
 \sqrt{\frac{\max(1,H/\underline x_i)^\eta}{1+h_j^2\underline x_i^\beta}} .
$$
The error sequence is dominated by $J\operatorname{diag}(\theta)P$ on the sequence of true combined state norms. Every leading prefix is covered by the full norm through zero extension. The [implementation](transfer82.py) uses the nonnegative matrix $W^{-1}M^TWM$ with $M=J\operatorname{diag}(\theta)P$. For any positive vector, the maximum componentwise output/input ratio bounds its spectral radius. The final checked positive application takes linear work in time. Earlier applications only propose that vector.

The plan rounds upward from
$$
 \boxed{\epsilon+\max_{\rm bins}\|W^{1/2}J\operatorname{diag}(\theta)P W^{-1/2}\|_2+2^{-310}} .
$$
The norm is replaced by the certified upper just described. Real and imaginary parts add in squared norm. The [rounding audit](../../work/cycle82/numericreview/REVIEW.md) verifies the positive allowances and the underflow margin, including rescaling. The method returns actual arrays. A zero prefix remains exactly zero. This is a discrete, conditional result. There is no spatial or temporal continuum error estimate.
