# A common spatial table at the integrated phase speed

## Result

Use the zero-start [fractional midpoint problem](../../../outputs/FracWave/TRANSFER.md) in exact arithmetic, now for arbitrary $N$. Assume $x=\tfrac12\log\lambda\in[a,b]$, $0<a<b$, $0<h_0\le h_j\le h_1$, with these four bounds fixed. Write

$$
 \Phi_\alpha(x)=\sum_{j=1}^N 2\arctan(h_j e^{\alpha x}),\qquad
 S(x)=N^{-1}\max_{0\le\alpha\le1}\partial_x\Phi_\alpha(x).
$$

For $0<\varepsilon\le1$ and $L=\log(C N^2/\varepsilon)=o(N)$, one **real** spatial table per load, common to displacement and velocity, suffices with

$$
 \boxed{M=\frac{N}{\pi}\int_a^b S(x)\,dx
        +O(N^{1/3} L^{2/3})}.
$$

The span has dimension at most $M$. The relative error in weighted physical energy is at most $\varepsilon$ on every prefix, for every order fixed over the history, every real or complex history and every choice of loads. All constants depend only on the four bounds. The schedule can change with $N$ and is known at setup. There is no assumption that one order attains the maximum everywhere. The proof gives equispaced trigonometric interpolation after a real coordinate change. A polynomial implementation uses only actions of the spatial operator. These are existence and exact-arithmetic cost estimates. The constants are too conservative to recommend this as a short-history numerical implementation.

## Building the coordinate from the steps

Use $L\ge1$, $d=L/N$, $\sigma=d^{1/3}\le\min(1,a/4)$. With $g(y)=N^{-1}\sum_j\operatorname{sech}(\log h_j+y)$ we have $S(x)=\max_\alpha\alpha g(\alpha x)$. Each member has first and second derivatives bounded in modulus by one on the real line. Hence $S$ is 1-Lipschitz and $S(x)+x^2/2$ is convex. The maximizer need never be differentiated.

Set $\Delta=\sigma/\sqrt{1+4/a}$, $x_i=i\Delta$, $i_0=\lceil a/(2\Delta)\rceil$, $i_1=\lceil(b+1)/\Delta\rceil$. Interpolate linearly between the samples

$$
 q_i=x_i^{-1}\max_{0\le r\le i} x_r g(x_r),\qquad i_0\le i\le i_1 .
$$

Extend by one off this grid interval, allowing jumps at its ends. The running maximum needs $O(N/\sigma)$ scalar evaluations. On $[0,x_i]$, the second derivative of $yg(y)/x_i$ is bounded by $1+4/a$. Thus $S(x_i)-\sigma^2/8\le q_i\le S(x_i)$. Linear interpolation with the semiconvexity inequality gives $q\ge S-\sigma^2/4$ everywhere. Also $m\le q\le1$ with

$$
 m=\operatorname{sech}\big(\max(|\log h_0|,|\log h_1+b+2|)\big)>0
$$

by taking $r=i$. Define

$$
 K_\sigma(z)=\frac{2}{\pi\sigma}(1+(z/\sigma)^2)^{-2},\qquad
 p_0(z)=\int_{\mathbb R} q(t)K_\sigma(z-t)\,dt .
$$

For $|y|\le\sigma/2$ the kernel at $x+iy$ has nonnegative real part. Indeed the argument of $1+(u+iv)^2$ has modulus at most $\arcsin |v|$ for $|v|<1$. Also $|K_\sigma(x+iy)|\le (16/9) K_\sigma(x)$. The real part as a function of $x$ is even with integral one and second moment $\sigma^2-y^2$ by a horizontal contour shift. At a real point $x$ use the tangent of any maximizing member to obtain $S(t)\ge S(x)+c_x(t-x)-(t-x)^2/2$. Integration proves

$$
 |p_0(x+iy)|\le16/9,\qquad
 \Re p_0(x+iy)\ge\max\{m,S(x)-3\sigma^2/4\}.
$$

The integral error $\int_a^b(p_0-S)$ is $O(\sigma^2)$. Here are details because uniform error $O(\sigma)$ would lose the claimed remainder. Inside the grid the positive part of $q-S$ is bounded by the chord excess of $S+x^2/2$. On an interval of length $\Delta$ its integral is at most $\Delta^2$ times the variation of that convex function's one-sided slopes there. The total variation is bounded by $2+x_{i_1}-x_{i_0}$, counting interior slope jumps once. The off-grid contribution after convolution is $O(\sigma^2)$ by the second moment and the fixed gap $\min(a/4,1)$ to $[a,b]$. The negative part is bounded pointwise by $\sigma^2/4$. Finally $\int_a^b [S(x+t)+S(x-t)-2S(x)]\,dx$ has modulus at most $2t^2$ by pairing intervals at each endpoint and using the Lipschitz bound. This controls the integral change from smoothing $S$ itself.

Add an interior margin and two endpoint terms, and integrate to get a strictly increasing coordinate.

$$
 B_c(z)=\frac d{\sqrt{d^2+(z-c)^2}},\quad
 p=p_0+7\sigma^2+12(B_a+B_b),\quad
 s(x)=\int_{a-2d}^x p(t)\,dt,\quad T=s(b+2d).
$$

On the region $|\Im z|\le Y(\Re z)$ with
$Y(x)=\tfrac12\min(\sigma,d+\operatorname{dist}(x,\{a,b\}))$ the positive real square roots extend analytically. For $R^2=d^2+(x-c)^2$ the squared denominator has real part at least $R^2/2$ and modulus at most $3R^2/2$. Hence $|B_c|\le\sqrt 2$ and $\Re B_c\ge d/[2(d+|x-c|)]$. In particular $|p|\le P=44$ there and $m\le p(x)\le P$ on the entire real axis. Integrating the endpoint terms costs $O(d\log(2/d))$. Thus

$$
 T=\int_a^b S(x)\,dx+O(\sigma^2),\qquad
 K=\lfloor NT/(2\pi)\rfloor,\qquad M=2K+1 .
$$

Only real elementary functions are needed for $s$. Write $q$ as a constant plus translated steps and positive parts. Convolution with $K_\sigma$ maps the positive part to $H(t)=t(1/2+\arctan(t/\sigma)/\pi)+\sigma/\pi$ and a step to $H'$. A primitive of $H$ is $(t^2+\sigma^2)(1/4+\arctan(t/\sigma)/(2\pi))+\sigma t/(2\pi)$. The primitive of $B_c$ is $d\operatorname{asinh}((x-c)/d)$.

## Actual samples and their uniform error

Let $w$ be the indicator of $[a-d,b+d]$ convolved with the probability density $\sqrt{L/\pi}\,e^{-Lt^2/d^2}/d$. For $0\le i<M$ take $s_i=iT/M$, $t_i=s^{-1}(s_i)$ by real bisection. At each $t_i$ run the true scalar midpoint recursion using frequency $e^{\alpha t_i}$ and the requested history. Use the same coefficients for either physical field. The table columns for each load $V$ are $b_i(A)V$, where

$$
 b_i(\lambda)=\frac{w(t_i)}{M}\sum_{k=-K}^K
 \exp\!\left(2\pi \mathrm{i} k\,[s(\tfrac12\log\lambda)-s_i]/T\right).
$$

Symmetry gives real columns. The unwindowed cardinal vector has Euclidean norm one by discrete Parseval, and its absolute sum is $O(1+\log M)$ by the Dirichlet kernel formula and the harmonic series. Multiplication by the windows preserves both upper bounds.

Fix a unit impulse in the integrated force $2h_j c_j$ at step $j$, and a field at any step $n\ge j$. In the two coordinates $v\pm i e^{\alpha z}u$ the impulse factors are

$$
 f_\pm(z)=\frac1{1\mp i h_j e^{\alpha z}}
 \prod_{r=j+1}^n\frac{1\pm i h_r e^{\alpha z}}{1\mp i h_r e^{\alpha z}}.
$$

Take $f=(f_++f_-)/2$ or $(f_+-f_-)/(2i e^{\alpha z})$. On the real line $|f(x)|\le\max(1,e^{-x})$. For $z=x+iy$, $|y|\le Y(x)\le1/2$, the initial reciprocal has modulus at most two. Each log modulus of a product factor is bounded by

$$
 \operatorname{atanh}\big(\operatorname{sech}(\log h_r+\alpha x)|\sin(\alpha y)|\big)
 \le \alpha\operatorname{sech}(\log h_r+\alpha x)|y|+|y|^3 .
$$

All discarded terms in the full-schedule speed bound are nonnegative. Hence $|f(z)|\le2\max(1,e^{-x})\exp(N S(x)|y|+N|y|^3)$, uniformly in both impulse indices.

Periodize $G(s)=w(x(s))f(x(s))$ on the real line with period $T$, where $x(s)$ is the inverse coordinate. Gaussian decay makes the sum absolutely convergent. Its Fourier coefficient at $\xi=2\pi k/T$ is

$$
 \widehat G_k=\frac1T\int_{\mathbb R}w(x)f(x)p(x)e^{-i\xi s(x)}\,dx .
$$

For $|\xi|>N$ deform the integration to $z=x-i\operatorname{sign}(\xi)Y(x)$. The functions are analytic across the deformation, the Gaussian eliminates the vertical ends, and $|dz/dx|\le2$ almost everywhere. Write $D=\operatorname{dist}(x,\{a,b\})$. Along the vertical segment one has

$$
 \Re p\ge m,\qquad \Re p\ge S(x)+\tfrac{25}4\sigma^2+\frac{6d}{d+D}.
$$

After paying for $N S(x)Y+NY^3$, the Fourier exponential therefore supplies decay at least

$$
 \exp\left[-NY\left(6\sigma^2+\frac{6d}{d+D}\right)-(|\xi|-N)mY\right]
 \le e^{-3L-(|\xi|-N)md/2}.
$$

When $Y=\sigma/2$ the interior term suffices. When $Y=(d+D)/2$ the nearest endpoint term suffices. The small endpoint width is why a fixed-height strip is unnecessary.

For the window, $|w(x+iy)|\le e^{Ly^2/d^2}w(x)$. On $[a,b]$, subtract the two missing Gaussian tails from the integral over the whole line. Each tail is at most $\tfrac12 e^{L(y^2-r^2)/d^2}$ with $r$ the distance to the corresponding window edge, using the real Gaussian tail bound. Here $r\ge2Y$, so $|w|\le2$. In the two strips of width $d$ directly outside $[a,b]$, $Y\le d$. Beyond either window edge by distance $r\ge0$, $Y\le d+r/2$ and $Y^2-r^2\le2d^2-r^2/2$. Integration gives

$$
 \int_{\mathbb R}\!\max(1,e^{-x}) |w(x\pm iY)|\,dx\le C_w e^{2L},
 \qquad C_w=e(b-a+14).
$$

Indeed the exterior integrations can use $e^{1+r-r^2/2}$ and the interior bound $2$ is below $e^{2L}$. Consequently

$$
 |\widehat G_k|\le(4PC_w/T)e^{-L-(|\xi|-N)md/2}\quad (|k|>K).
$$

For exact periodized samples the trigonometric interpolation error is at most twice the sum of the absolute omitted coefficients. This follows by reducing each Fourier index modulo $M$ and also proves the aliasing bound. The error is at most $16PC_w(1/T+1/(\pi m d))e^{-L}$ by a geometric series.

The actual samples use only $G(s_i)$. For any $s\in[0,T]$ the image of $s+\ell T$ for nonzero integer $\ell$ lies at distance $r\ge d+(|\ell|-1)T/P$ outside the window edges. The omitted term has modulus at most $e^{d+r-Lr^2/d^2}\le e^{2-L-(r-d)}$. Thus the copies cost $C_p e^{-L}$ with $C_p=2e^2/(1-e^{-T/P})$. Allow this once at the target and $M$ times at the samples using the crude bound $|b_i/w(t_i)|\le1$. Also $1-w(x)\le e^{-L}$ on $[a,b]$. This yields a uniform absolute error for either physical impulse field

$$
 E=e^{-L}\left[1+(1+M)C_p+16PC_w\left(\frac1T+\frac1{\pi m d}\right)\right].
$$

## All directions and prefixes

In each spatial mode let $X_j$ be the norm of its true energy pair, and $y_j$ the **combined** integrated modal forcing from every load. The homogeneous step is unitary in this energy and the force increment has norm $|y_j|/\sqrt{1+h_j^2e^{2\alpha x}}$. Therefore

$$
 |y_j|\le\sqrt{1+h_1^2 e^{2b}}(X_j+X_{j-1}).
$$

Each output error is bounded in energy by $E\sqrt{1+e^{2b}}\sum_{j\le n}|y_j|$. The prefix summation matrix has Euclidean norm at most $N$, adjacent sums have norm at most two and passing to the weighted time norm costs at most $\sqrt{h_1/h_0}$. Thus every relative prefix bound is at most

$$
 C_f N E,\qquad C_f=2\sqrt{(h_1/h_0)(1+e^{2b})(1+h_1^2e^{2b})}.
$$

Sum the squared inequalities in the orthonormal eigenbasis. This argument uses no lower bound on the singular values of the loads. It enforces exact zero prefixes by linearity. For explicit constants put $T_-=m(b-a)$, $T_+=P(b-a+4)$ and use

$$
 C=C_f\left[1+e^2+(2+T_+/\pi)\frac{2e^2}{1-e^{-T_-/P}}
        +16PC_w\left(\frac1{T_-}+\frac1{\pi m}\right)\right].
$$

Indeed $T_-\le T\le T_+$, $1/d\le N$ and $1+M\le N(2+T_+/\pi)$. The extra $e^2$ pays for the polynomial implementation below.

## Spatial actions without diagonalization

Use Chebyshev interpolation of each $b_i$ on $[A_0,A_1]=[e^{2a},e^{2b}]$ at the same $Q+1$ first-kind roots. On the mapped Bernstein ellipse of parameter $e^r$ with $r=d A_0/(8 A_1)$ the real part of $\lambda$ exceeds $A_0/2$ and $|\Im\lambda|\le A_1 r$. Thus $|\Im(\log\lambda)/2|\le d/4$. The coordinate has imaginary part at most $Pd/4$ and $|b_i|\le e^{PL/4}$. Chebyshev coefficients of index $j$ are bounded by $2e^{PL/4-rj}$ by shifting the cosine contour. Each omitted cosine aliases at the roots to a signed cosine of modulus at most one or to zero. Take

$$
 Q=\left\lceil\frac{(1+P/4)L+\log(8M/(e^r-1))}{r}\right\rceil .
$$

The uniform error per column is then at most $e^{-L}/(2M)$. Reserve another $e^{-L}/(2M)$ for accelerated accumulation. Each real-site impulse has modulus at most $e^{2d}\le e^2$, so replace $E$ by $E+e^2e^{-L}$ above. This substitution leaves the stated $C$ valid. The common three-term recurrence on the scaled operator needs $Q=O(N)$ operator actions per source and can stream into $M$ outputs. Dense accumulation still costs $O(nQM)$ scalar operations for spatial dimension $n$. No eigenvectors, complex shifts or nonreal samples are needed. The matrix action count alone does not imply a runtime gain.

### Replacing dense accumulation by transforms

Let $\widetilde A$ be the affine scaling of $A$ to $[-1,1]$, $\theta_j=\pi(j+1/2)/(Q+1)$ and $\lambda_j$ the image of $\cos\theta_j$ under the inverse scaling. A type-III cosine transform of the orbit $T_l(\widetilde A)V$ gives

$$
 G_j=\frac{V+2\sum_{l=1}^Q\cos(l\theta_j)T_l(\widetilde A)V}{Q+1}.
$$

The interpolated column of index $i$ is $\sum_{j=0}^Q b_i(\lambda_j)G_j$. Put $\psi_j=s(\tfrac12\log\lambda_j)/T$, round $M\psi_j$ to a nearest integer $g_j$ and write $\delta_j=2(M\psi_j-g_j)$. Then for $|k|\le K$,

$$
 e^{2\pi\mathrm{i} k\psi_j}=e^{2\pi\mathrm{i}kg_j/M}
 \left[\sum_{r=0}^{R-1}\frac{(\pi\mathrm{i}k/M)^r}{r!}\delta_j^r+\eta_{kj}\right],
 \qquad |\eta_{kj}|\le(\pi/2)^R/R! .
$$

This is the real-angle Taylor remainder. Use the first $R$ with this bound below $e^{-L}/[2M(2Q+1)]$. Such an $R=O(L)$ suffices since successive terms eventually decrease geometrically. For each $r$ group $\delta_j^r G_j$ by $g_j$ modulo $M$, apply one positive-sign Fourier transform and accumulate its modes with the displayed weights. One normalized negative-sign transform and multiplication by the windows give all columns. The sum of the absolute Taylor weights at every frequency is below $e^{\pi/2}$. All powers of $\delta_j$ have modulus at most one.

In each scalar eigenmode the sum of the absolute coefficients mapping $V$ to the $G_j$ is at most $2Q+1$. The normalized final transform and windows thus give an extra absolute scalar multiplier error bounded by $e^{-L}/(2M)$, exactly the reserved allowance. Conjugate symmetry gives real multipliers. This factorization uses $O(nNL\log(2N))$ scalar arithmetic beyond the spatial actions and construction of the one-dimensional grid, with $O(nN)$ storage. For inverse-polynomial tolerance the accumulation is $O(nN\log^2(2N))$. The simpler dense implementation can be preferable if $L$ is very large. These counts assume exact scalar evaluations and transforms. For one schedule the coordinate can be evaluated in $O(1/\sigma)$ operations per scalar point, plus the iterations needed for each inverse.

The interpolation step has bounded row Euclidean norm and logarithmic growth of its absolute row sum. A certificate for actual floating-point spatial columns, node solves and query arithmetic would still require separate enclosures and a source-conditioning check, as in [the finite-precision solver](../../../outputs/FracWave/TRANSFER.md).

## Joint families of orders and schedules

The [lower bound](../rank/RANK.md) allows an arbitrary nonempty compact set of pairs of orders and step schedules subject to the same bounds, possibly changing with $N$. The upper bound extends to that case, even on an arbitrary fixed real interval $a<b$. Use $S=N^{-1}\max_{\mathcal P_N}\partial_x\Phi$ on the whole line. On a grid of spacing at most $\sigma$ spanning $[a-1,b+1]$ take its values exactly or from below within $\sigma^2/8$, clipped at zero. Extend by one as before. Computing these samples is an extra input requirement for unstructured families. The running maximum above suffices for one schedule with all orders.

The semiconvex argument is unchanged. As $0\le q\le1$, the margin in $p$ alone ensures $\Re p\ge\sigma^2$ in the deformation region. Set $m=\sigma^2$ in the estimates for $p,T,E$ and take $\sigma\le1$. Use $\max(b,0)$ in $C_f$ and multiply all impulse error allowances by $e^{\max(-a,0)}$. The minimum coordinate speed may now vanish asymptotically. The increase in the explicit constant relative to the formula with $m=1$ and $T_-=b-a$ is at most a factor $\sigma^{-2}$ by concavity of $1-e^{-t}$. Since $\sigma^{-2}\le N$, taking $L=\log(C_*N^3/\varepsilon)$ suffices with $C_*$ the modified constant at $m=1$. The same leading rank and excess follow. If every order is zero, one column per load is exact.

In particular the matching first-order worst-case rank follows whenever $\varepsilon_N\to0$ and $\log(1/\varepsilon_N)=o(N)$. For $N^{-c_2}\le\varepsilon_N\le N^{-1/2}$ with fixed $c_2\ge1/2$, the two inequalities confine it to an additive $O(N^{1/3}\log^{2/3}(2N))$ around the integrated phase speed divided by $\pi$. This last statement uses $q$ of order $(N/\log(2N))^{1/3}$ in the lower bound, where $q$ there denotes the count of spectral shells.

## Synthetic arithmetic checks

From the workspace root run the following with one numerical thread.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work/venv/bin/python -B work/cycle83/fourier/fourier83.py
work/venv/bin/python -B work/cycle83/fourier/fast83.py
~~~

[The scalar illustration](fourier83.py) uses $N=512$, $[a,b]=[2.5,6]$ and a deterministic three-size schedule. The [log](check.log) shows that the sampled maximizing order changes from one down to about 0.694. The conservative count is 3655 against a sampled leading count near 355. This confirms a large finite-size penalty. An impulse at step three with nearly equal dyadic columns and opposite signs gives maximum relative prefix errors of $3.93$ to $4.68$ times $10^{-6}$ in naive binary64 products. Exposing the exact load difference first brings all three below $2.1\times10^{-13}$. The exact-arithmetic bound evaluated in binary64 is about $5.14\times10^{-9}$. The discrepancy in the naive path illustrates why that bound alone cannot certify a rounded implementation.

[The transform example](fast83.py) uses an independent ten-point tridiagonal spatial action, $N=128$ and $[a,b]=[4,4.1]$. It compares the computed real table with direct spectral evaluation using the known sine transform only for the reference. The [log](fast.log) reports 1393 columns, 15334 matrix actions, 32 Taylor terms and relative Frobenius discrepancy $7.66\times10^{-13}$ or less. Both checks are empirical binary64 diagnostics. They use no held data and do not certify an implementation.
