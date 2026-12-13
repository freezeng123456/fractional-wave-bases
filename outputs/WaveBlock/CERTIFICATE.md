# Certifying every history on two loads before the first query

[Solver](block81.py) · [Source transformation](chart81.py) · [Dual test](dual81.py) · [Independent review and controls](../../work/cycle81/skeptic/REVIEW.md)

## Contract

Let $A=A^T\succeq lI$ be an integer-valued binary64 CSR matrix, at most five entries per row, $1\le l\le H\le2^{28}$ and absolute row sums at most $H$. The spectral floor is supplied. Assume valid ordinary CSR storage and $2\le n\le8192$. Use independent int64 columns $B$, $1\le N\le256$ binary64 halfsteps $h_j\in[2^{-14},2^{-3}]$ and at most 512 positive replacement halfsteps $p_i$ in that interval, with combined contrast at most 64. Query $c\in\mathbb C^{N\times 2}$ is real or complex binary64 with each real and imaginary component zero or of absolute value in $[2^{-100},2^{100}]$. The code checks additional representability and range conditions and may refuse a valid problem. Refused fits and failed calls provide no answer.

Use nearest-even binary64, gradual underflow, nontrapping operations, explicit FMA, correctly rounded square root and integer ratios, and the [spatial](../../work/cycle81/orbit/ORBIT.md), [cell](../../work/cycle81/cells/CELLS.md) and [Fourier](../../work/cycle80/fftcheck/REVIEW.md) arithmetic assumptions. Require ordinary full-precision dot products or FMA reductions using each term once, no approximate matrix products, and exact integer-valued sparse products whenever all products and partial sums have magnitude at most $2^{50}$. A BLAS interface alone does not ensure these properties. Leave plans and arrays intact.

For $\tau_j=2h_j$, $L(u,v)=(v,-Au)$, $Q_h=(I-hL)^{-1}$ and $J_h=2Q_h-I$, the zero-start target is
$$
 X_j=J_{h_j}X_{j-1}+Q_{h_j}(0,B\tau_j c_j),\qquad
 \|X\|_k^2=\sum_{j\le k}\tau_j(\|u_j\|_A^2+\|v_j\|^2).
$$
Whenever fit and evaluate succeed, the **returned, rescaled arrays** obey $\|\widehat X-X\|_k\le b\|X\|_k$ simultaneously for every $k$, with the same $b\le10^{-6}$ for every supported request.

## Exact coordinates and a cheap trial

Reduce the two integer generators by exact Gauss reduction and scale by powers of two. Write $B=VD$. To separate stiff and smooth components, take the lower generalized eigenvector of $(V^T A V,V^T V)$. Scale its largest entry to one and swap columns if necessary. For the resulting columns $P,Q$, choose a dyadic $a$ approximating the other entry and a dyadic $b$ approximating a projection coefficient. Set
$$
 F=P+aQ,\quad G=Q+bF,\qquad
 Pg+Qr=F[(1+ab)g-br]+G[r-ag].
$$
Try 18, 12 and 8 fraction bits in order. Normalize each new column by a power of two. Require exact representation, an exact integer round trip and absolute column cosine at most $1/2$. Otherwise keep the reduced pair. The eigenvectors merely propose a change of coordinates. The new $B=VD$ uses the accepted $V,D$. Its columns have norms at least $1/2$ and $\sigma_{\min}(V)\ge 1/(2\sqrt2)$ by the cosine bound.

Each binary64 request component lies on the $2^{-152}$ grid. Use integer sums to apply $D$, with shared denominator $2^f$, $0\le f\le50$. Divide by the common power-of-two scale in $[2^{-201},2^{240}]$ before one correctly rounded conversion. Each nonzero scalar is now at least $2^{-392}$ and at most one in magnitude. No cancellation or small term is discarded. Work below uses these exact normalized inputs, called $c'$.

## Cost of cancellation

Define $y_j=\tau_j c'_j$. The energy of the increment is exactly $y_j^* V^T(I+h_j^2A)^{-1}V y_j$. For any $z_a$ with $V^T z_a=e_a$, Cauchy–Schwarz and unitarity of $J_h$ give
$$
 |y_{ja}|\le\rho_{ja}\big(\|X_j\|_E+\|X_{j-1}\|_E\big),\qquad
 \rho_{ja}^2=z_a^Tz_a+h_j^2 z_a^T A z_a .
$$
Take the smaller squared cost at each time from two trial pairs. They are the reduced columns and the first computed velocity columns of the checked orbit, rounded to integer magnitude at most $2^{22}$ after scaling. For trial $Y$ use $Z=Y(V^TY)^{-1}$ and omit singular proposals. The method needs only the quadratic and mixed moments, computed exactly with integer products and a $2\times2$ inverse. Accuracy of $Y$ is immaterial.

Put $T_j=\sum_{i=j}^N\tau_i$, $W=\mathrm{diag}(\tau)$, and let $P_+$ have unit diagonal and first subdiagonal. For each channel use an upper bound
$$
 G_a^2\ \ge\ \lambda_{\max}\!\left(W^{-1/2}P_+^T
 \mathrm{diag}\left(T_j\rho_{ja}^2/h_j\right)P_+W^{-1/2}\right).
$$
The code scales the nonnegative matrix with $W^{-1}$ on the left by a positive trial vector and checks its maximum row sum. The trial comes from six power steps. Only the last tridiagonal application needs rounding control. Zero-extending an earlier prefix can only increase this bound. Thus $\sum_{j\le k} T_j |y_{ja}|^2/h_j\le G_a^2\|X\|_k^2$. This test controls error against the **combined** response even if one source nearly cancels the other.

## Joining the errors

The [projection identity](../../work/cycle80/apply/APPLY.md) expands the answer in columns $Z_{ia}=Q_{p_i}\prod_{r<i}J_{p_r}(0,V_a)$. The [signed Fourier test](../WaveShift/hankel80.py) bounds the relative analytic remainder by $\epsilon$ uniformly. The conservative cell proof gives, writing $d$ for exact coefficients and $\delta$ for the computed cell defect,
$$
 \|d_a\|_{p,k}\le G_a\|X\|_k,\qquad
 \|\widehat d_a-d_a\|_{p,k}\le\delta G_a\|X\|_k,\qquad
 \|d_a\|_{p,k}^2=\sum_{j\le k}\tau_j\sum_i|d_{ija}|^2/p_i .
$$
Indeed sum the boundary inequality over time, exchange the sums and extend the tail to $T_j$. Include the first conversion and multiplication in $\delta$.

Let $E_a^2=\sum_i p_i\,\mathrm{err}_{ia}^2$ using the checked absolute energy radii. Bound $L_a^2=\sum_i p_i\|Z_{ia}\|_E^2$ termwise by the smaller of $\|V_a\|^2/(1+l p_i^2)$ and $\mathrm{high}_{1a}^2\max(1,p_1^2/p_i^2)$ inside the weighted sum. This follows by commutation of the unitary factors and spectral comparison with $Q_{p_1}$. Let $F_a^2=\sum_i p_i(H\|\widehat u_{ia}\|^2+\|\widehat v_{ia}\|^2)$. Absolute-value products can destroy cancellation in spatial differences, explaining the use of $H$.

By weighted Cauchy–Schwarz on $(\widehat Z-Z)\widehat d+Z(\widehat d-d)$ and the absolute product bound on reconstruction, the check rounds upward from
$$
 \boxed{\epsilon+\sum_{a=1}^2G_a\big[(1+\delta)(E_a+\gamma F_a)+\delta L_a\big]+2^{-320}} .
$$
Here $\gamma$ bounds $\gamma_m=mu/(1-mu)$ on a product path, $u=2^{-53}$. For block length $w$ use $m=w+\lceil 2M/w\rceil+2$. If this remains expensive in error, split the sum into blocks of eight, then combine by a balanced tree. Its path is at most $8+\lceil\log_2\lceil2M/8\rceil\rceil+2$. Real and imaginary parts combine in squared norm. All displayed norm evaluations use positive sums after exact moments, a $2^{-300}$ additive floor for spatial sizes and relative padding $1+10^{-7}$. See the [detailed rounding audit](../../work/cycle81/skeptic/REVIEW.md) for operation counts.

The first active normalized prefix has norm above $2^{-425}$ by $\sigma_{\min}(V)$, $\tau_j\ge 2^{-13}$ and $\sqrt{1+h_j^2 H}\le 2^{11.5}$. Per-entry normalized underflow costs at most $(2^{15}+2^{201})2^{-1022}$ including rescaling. Aggregation in energy costs less than $2^{25}$. The stated additive guard suffices. Exact zero prefixes remain zero. No distributional assumption enters this proof.
