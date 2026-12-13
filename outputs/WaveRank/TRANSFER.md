# A common real spatial orbit for nonuniform waves

Take a symmetric positive definite stiffness $A$, velocity source $b$, energy generator $L=\left(\begin{smallmatrix}0&I\\-A&0\end{smallmatrix}\right)$ and $B=(0,b)^T$. Write $\|(u,v)\|_E^2=u^*Au+v^*v$. Start at zero, let $\tau_t=2h_t$, and solve
$$
 (I-h_tL)X_t=(I+h_tL)X_{t-1}+\tau_t Bc_t.
$$
All history norms below are through an arbitrary prefix, squared and summed with weights $\tau_t$. One fixed spatial input is used. The analytic interpolation bound alone also covers multiple inputs. [The earlier rank result](../../work/cycle77/wave/WAVE.md) explains why broad phase bandwidth can still require $N$ spatial directions.

## Two scalar rules and their error identities

Choose a reference $h$. Take $U=(I-hL)^{-1}(I+hL)$ unitary in energy, $Q=(I-hL)^{-1}B$, $r_t=h_t/h$, $\beta_t=(r_t-1)/(r_t+1)$, and $y_t=\tau_t c_t$. Define
$$
 G_t(z)=(z-\beta_t)/(1-\beta_t z),\quad K_t(z)=(1-\beta_t)/(1-\beta_t z),\qquad
 F_t(z)=G_t(z)F_{t-1}(z)+K_t(z)y_t.
$$
Direct substitution gives $X_t=F_t(U)Q$. In either rule, store $P=[Q,UQ,\ldots,U^{M-1}Q]$ using the same real LU and apply polynomial coefficients with two real matrix products, one per field. All powers act on the full first-order state. This keeps the same synthesis coefficients for velocity and displacement.

Let $S$ be the lower shift in time, $D=\mathrm{diag}(\beta)$, $W=\mathrm{diag}(\tau)$, $R=(I+DS)^{-1}(D+S)$. Then
$$
 (I-zR)F(z)=(I+DS)^{-1}(I-D)y=:a_0 .
$$
The matrix $R$ is causal and has spectral radius below one. For a spectral point $\lambda$ of $U$, every computed polynomial in exact arithmetic has an error that can be compared directly with $F(\lambda)$.

* **Taylor.** Use $a_q=R^q a_0$ for $q<M$. Subtract the first $M$ terms of the geometric series. The error operator is $-\lambda^M R^M$, with norm independent of $\lambda$. [The implementation](taylor79.c) applies the equivalent two-index recurrence, without forming powers or inverting a matrix. It costs $O(MN)$ and is sequential here.
* **Scan.** Interpolate at the $M$th roots of unity. The coefficient of $z^q$ is $R^q(I-R^M)^{-1}a_0$. The resulting relative error operator is $(1-\lambda^M)R^M(I-R^M)^{-1}$. The [filter](../../work/cycle79/filter/FILTER.md) uses precomputed phases, a causal sum tree and a discrete transform. For $M=2^a o$ with $o$ odd it costs $O(NM(a+o))$ with logarithmic prefix depth. A small odd core is preferable.

The factor of two in the scan estimate is sharp if $\lambda^M=-1$ and arbitrary complex scalar inputs are permitted. The unitary spectral theorem and lower triangular time matrices transfer both estimates to all physical prefixes. The Taylor error has **exact worst-case gain** $\|R^M\|_W$ over unconstrained SPD spectra even for real velocity forcing. Let a scalar oscillator's positive frequency tend to zero, so $\lambda\to1$. The real forcing-to-velocity map converges to an invertible real lower triangular map. Choose its limiting velocity history to be a right maximizing vector of the weighted time operator. This sharpness statement allows stiffness tending to zero and does not assert attainment on a particular finite test band.

## A cheap verified degree choice

Let $H(z)=R(I-zR)^{-1}$. Its diagonal is $\beta_t/(1-\beta_t z)$ and for $j<t$
$$
 H_{tj}(z)=\frac{1-\beta_j\beta_{j+1}}
 {(1-\beta_j z)(1-\beta_{j+1}z)}\prod_{a=j+2}^t G_a(z).
$$
On a circle of radius $\rho>1$ with $\rho\max|\beta_t|<1$, log moduli of all displayed factors are convex in $\cos\theta$. Each entry's maximum therefore occurs at $\rho$ or $-\rho$. Use the exact diagonal maxima and sum squared off-diagonal absolute values at both endpoints with weights $\tau_t/\tau_j$. This bounds $\|H(z)\|_W^2$ by a number $J^2$. The sum for each sign updates in constant work per row since all but the newest entries acquire the same multiplier $G_t(z)$. [rank79.py](rank79.py) checks these expressions in ball arithmetic. Reference, radius and optimization are untrusted proposals.

Cauchy coefficients give $\|R^q\|_W\le J\rho^{1-q}$ for $q\ge1$. Summing the positive geometric bounds over multiples of $M$ gives
$$
 b_{\rm scan}=\frac{2\rho J}{\rho^M-1},\qquad b_{\rm Taylor}\le b_{\rm scan}/2.
$$
Increasing the scan degree to reduce its odd core preserves the original allowance. On uniform steps the matched choice has $R=S$, and both methods are exact for $M\ge N$. The [phase-width analysis](../../work/cycle79/skeptic/SPACE.md) gives the leading small-tolerance degree $\max(\sum r_t,\sum1/r_t)$ and the balancing choice $h=\sqrt{\sum h_t/\sum h_t^{-1}}$. A rank obstruction requires worst-case spectral bandwidth. Other spectra can be substantially easier.

## Two endpoint tests for cancellation

Write $T_j=\sum_{t\ge j}\tau_t$. Continuous angular orthogonality gives
$$
 \sum_t\tau_t\int_{\mathbb T}|F_t(z)|^2\,d\mu(z)=\sum_j (T_j/r_j)|y_j|^2 .
$$
Indeed the diagonal contribution of $K_j$ has mean square $1/r_j$. For $j<k$ the cross term contains $G_k\overline{K_k}=zK_k$ and otherwise analytic factors after cancelling the common suffix, so has zero mean. Projection onto Taylor powers can only decrease the coefficient norm. For root interpolation use the relative error bound at every point on the circle and Parseval to multiply this gain by at most $1+b_{\rm scan}$ in norm.

For one spectral component of $U$, denote its state by $x_j$ and its projection of $Q$ by $q$. Then
$$
 |y_j q|^2=|K_j(\lambda)|^{-2}|x_j-G_j(\lambda)x_{j-1}|^2,\qquad
 |K_j(\lambda)|^{-2}=\tfrac12(1+\Re\lambda)+\tfrac12(1-\Re\lambda)r_j^2 .
$$
Phases can be removed by a diagonal unitary, replacing the last difference by adjacent sums. For a positive vector of weights $w$, set
$$
 g(w)^2=\max_{v\ne0}\frac{\sum_j w_j |v_j+v_{j-1}|^2}{\sum_j\tau_j |v_j|^2},\qquad v_0=0 .
$$
The weights interpolate affinely between the two endpoints, so it suffices to test
$$
 I_*=\max(g(\tau),g(\tau r^2)),\qquad
 C_*=(1+b)\max(g(T/r),g(Tr)).
$$
Consequently $\|Q\|\|y\|\le I_*\|X\|$ and $\|Q\|\|C\|_{\tau,F}\le C_*\|X\|$ for the exact $M\times N$ coefficient array $C$. Square and sum over spectral modes. Full tails and leading principal quadratic forms dominate every prefix. This step uses one spatial source, even though the interpolation identity works for arbitrary blocks.

[The gain test](wave79.py) applies the nonnegative tridiagonal Gramian divided by its row weights to a positive vector six times. An arbitrary positive vector suffices for the final maximum componentwise quotient. Both numerator and denominator weights can use halfsteps. A final quotient involves at most 256 positive summands in the tail, two neighbor additions, products, divisions and a square root. Ordinary binary64 reduction error is covered by $1+10^{-7}$ padding. Step ratios at most four, $N\le256$ and the halfstep range leave every term and test vector normal. [Independent checks](../../work/cycle79/verify/REVIEW.md) include interval pivots at the resulting upper bound.

## From coefficients to returned fields

The [orbit proof](../../work/cycle79/orbit/ORBIT.md) supplies $\nu\le\|Q\|_E$ and individual absolute energy bounds $d_j$ for stored columns of $\widehat P$. Let $f$ bound the computed coefficient error divided by $\|y\|$. Use the [checked scan](../../work/cycle79/filter/FILTER.md) or the Taylor estimate below. Set
$$
 e=f I_*,\qquad d=\|d_j\|_2/\nu,\qquad
 a=(H_{\rm sp}\|\widehat P_u\|_F^2+\|\widehat P_v\|_F^2)^{1/2}/\nu,
$$
where $H_{\rm sp}$ is the absolute row-sum bound for $A$. In the energy norm the exact orbit has operator norm at most $\sqrt M\|Q\|_E$. For an ordinary real matrix product with block width $w$ and linear accumulation of blocks, the maximum path length is bounded by $p=w+\lceil M/w\rceil+2$. Componentwise product error and Cauchy–Schwarz give the relative total
$$
 b+\sqrt M\,e + [d+\gamma_p a](C_*+e),\qquad \gamma_p=pu/(1-pu).
$$
The code pads $pu$ and positive reductions, and includes $2^{-160}$ for underflow. Real energy is recovered on the actual nodal arrays. There is no assumption that rounding displacement preserves its gradient. The optional smaller accumulation width reduces the error allowance at a possible speed cost.

For the supported arrays $n\le8192$, $M\le512$, $2^{-16}\le\nu$, $\|Q\|\le4$, $|c_t|\le2^{100}$. The earliest nonzero step of a nonzero prefix gives $\|X\|\ge2^{-135}$ from $\sqrt{\tau_t}\tau_t|c_t|\|Q\|/\max(1,r_t)$ and $\tau_t\ge2^{-11}$. More than $2^{20}$ absolute binary64 normal-threshold floors per output entry remain negligible after taking the energy norm and dividing by this lower bound. The largest positive squared-norm reduction has at most $2^{22}$ summands. The scalar checks add $2^{-200}$ before dividing column or matrix norms by $\nu$. Use IEEE nearest-even binary64 with gradual underflow and conventional double-precision GEMM or FMA dot products. All plans and raw buffers are immutable by contract. No reassociation in checked C kernels. The exact reference interval $[2^{-12},2^{-5}]$ is narrower than the standalone contour selector's range. A failed check gives no certificate.

## Taylor rounding

Write $J$ for the nilpotent delay in coefficient order. With $v_t$ the computed coefficient column, measure the defect
$$
 d_t=(I-\beta_t J)v_t-(J-\beta_t I)v_{t-1}-(1-\beta_t)y_t e_0 .
$$
For $q=\max|\beta_t|\le0.6$, $\|(I-\beta_tJ)^{-1}\|\le2.5$ and $(I-\beta_tJ)^{-1}(J-\beta_t I)$ is a contraction by expanding squared norms. This also follows by projecting multiplication by a scalar inner function. The causal sum in physical weights has norm at most $2N$ from the step ratio. Hence the coefficient error is at most $5N\|d\|$.

Subtraction, addition and division give $|\widehat\beta-\beta|\le3.01u|\beta|$. For each positive order the recurrence uses a rounded difference followed by one FMA. The coefficient of each contributing neighbor in the accumulated defect costs at most $0.6(3.01+1.01)u$ plus a last rounding measured against the computed entry. The zeroth entry uses one product for $y$, subtraction from one, multiplication, and an FMA. The $y$ coefficient costs at most $(1.61\cdot3.01+0.6\cdot3.01)u$ before the last rounding. The first row uses ordinary multiplication in positive orders. Combining these gives
$$
 \|d_t\|\le u(4\|v_t\|+5\|v_{t-1}\|+9|y_t|)+8\sqrt M\,2^{-1022}.
$$
A predecessor shift costs at most two in physical norm. The exact Taylor coefficient norm is at most $H\|y\|$ for $H^2=\max_j T_j/(r_j\tau_j)$ by the angular identity. Substituting the exact norm plus coefficient error for $\|v\|$ and absorbing $70Nu$ gives the [implemented bound](taylor79.py) $128Nu(H+1)\|y\|$. Every nonzero prefix has $\|y\|\ge2^{-117}$. The floor fits within the unused slack. These estimates also bound intermediates inductively on each causal partial calculation.
