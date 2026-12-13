# The rank cost of real negative poles

## Working brief

For a shared midpoint-wave basis, how much rank does a rational denominator with negative real poles cost? With a fixed positive spectral interval and halfsteps bounded above and away from zero, the leading answer is a covering problem in the cosine angle. It is strictly larger than the integrated local bandwidth. The lower bound allows adaptive pole placement and adaptive output coefficients on one finite SPD sequence. A nearby complex ellipse gives the matching exact-arithmetic upper bound at any subexponentially small tolerance. For schedules with $h_{\max}\sqrt H\le1$ the optimum is one repeated shift. On $[512,2048]$ with $h=1/64$, the leading ranks per step are $0.26955$ for real poles and $0.17548$ for the unrestricted phase count. An implementation needs to assess rounding in repeated shifted solves and interpolation. The next test is whether the lower factorization cost outweighs the additional vectors.

## Scope and statement

Fix $1<L<H<\infty$ and $0<h_-\le h_j\le h_+<\infty$. The schedule may change with $N$. Use the zero-start midpoint problem, step durations $2h_j$, scalar frequency $\omega=\lambda^{\alpha/2}$, $0\le\alpha\le1$, and relative error in the full time-weighted physical energy of $(v_j,\omega u_j)$ from [C82](../../cycle82/fraction/CONTOUR.md). Put
$$
\lambda(y)=L+(H-L)\sin^2(y/2),\quad x=\tfrac12\log\lambda,\quad
P=\sqrt{H/L},\quad 0\le y\le\pi,
$$
$$
\theta_j(y,\alpha)=2\arctan(h_j e^{\alpha x}),\qquad
F_N(y)=\max_\alpha \frac1N\sum_{j=1}^N\partial_y\theta_j(y,\alpha),\qquad
A_N=\pi^{-1}\int_0^\pi F_N(y)\,dy.
$$
Thus $N A_N$ is the proposed unrestricted phase count. In the following problem $\mu$ is a finite positive measure.
$$
K_p(y)=\frac{p}{\cos^2(y/2)+p^2\sin^2(y/2)},\qquad
Q_N=\min_{\mu\text{ on }[1,P]}\left\{
\mu([1,P])\ \middle|\ \int K_p(y)\,d\mu(p)\ge F_N(y)\quad\forall y\right\}.
$$
A pole $-s$ uses $p=\sqrt{(H+s)/(L+s)}$. Here $p=1$ represents a polynomial slot and $p=P$ a pole at zero. Either endpoint can be excluded by a limiting perturbation in the upper bound. Since $K_1=1$ and $F_N$ is uniformly bounded, compactness of bounded positive measures on a compact interval gives existence and a uniform bound for $Q_N$.

* **Necessity.** Use one source $b$ and any shared denominator of degree at most $k$ with nonpositive real poles. Allow numerators of degree at most $k$, with polynomial slots for unused poles. Every velocity output must be in this space applied to $b$. If the worst-case relative error tends to zero then $k/N\ge Q_N-o(1)$. This holds under uniform separated modewise approximation. It also holds if the poles are chosen after seeing the SPD matrix and source, fixed across orders and times, and coefficients are arbitrary functions of all inputs. In the latter case it suffices to require accuracy on the single diagonal sequence constructed below. There is no lower bound here for arbitrary individual SPD matrices, extra nonrational vectors, or different denominators per query.
* **Sufficiency.** If $\varepsilon_N\to0$ and $\log(1/\varepsilon_N)=o(N)$, at most
$$
 k=NQ_N+O\!\left(N^{1/3}\log^{2/3}(N/\varepsilon_N)\right)
$$
finite strictly negative pole slots and one free source vector suffice in exact arithmetic. The same space per source supports every order, every forcing history and every prefix. The constants may depend on $L,H,h_-,h_+$. Extremely small tolerances outside this asymptotic regime have only the necessary bound here.
* **Strict penalty.** Write $M=(H-L)/(4L)$ and $d_N=\max F_N$. Then
$$
 Q_N-A_N\ \ge\ \frac{d_N^2}{2\pi M}>0.
$$
Indeed each kernel is decreasing in $y$ and has integral $\pi$. At any maximizer of $F_N$, a covering mixture is at least $d_N$, hence it is also at least $d_N$ to the left. Since $\partial_y\theta_j=\alpha x'(y)/\cosh(\log h_j+\alpha x)$ and $x'=(H-L)\sin y/(4\lambda)$, one has $F_N\le My$. Integrate $d_N-My$ on $[0,d_N/M]$. For a uniform positive bound on $d_N$, take $\alpha=1$ at $y=\pi/2$ and minimize the positive derivative over the compact halfstep interval.

This comparison uses the unrestricted phase count as benchmark. The rational proof itself does not assume an unrestricted lower bound or optimality theorem.

## Why local bandwidth is necessary on finite inputs

It suffices to work along sequences $k\le CN$ with $C>0$ fixed, since $Q_N$ is uniformly bounded. Take $m=\lceil cN\rceil$ with $c>\max(4CP,P)$ and $y_l=2\pi l/m$ for $0\le l<m$. Use the diagonal matrix with entries $\lambda(y_l)$ and the source of all ones. Repeated eigenvalues are harmless. Equivalently merge duplicate entries and give each source component the square root of its multiplicity. Write $\|\cdot\|_m$ for the normalized discrete $L^2$ norm on these nodes.

Set $z=e^{iy}$ and $r_i=(p_i-1)/(p_i+1)$. The common product
$$
 B(z)=\prod_{i=1}^k\frac{z-r_i}{1-r_i z}=e^{i\Psi(y)},\qquad
 \Psi'(y)=\sum_i K_{p_i}(y)
$$
has unit boundary modulus. On $0\le y\le\pi$ the continuous phase starts at zero and each term is $2\arctan(p_i\tan(y/2))$. For any output rational function $R$, $g(z)=B(z)R(\lambda(y))$ is analytic in the disk. Indeed it has numerator degree at most $2k$ and denominator $\prod_i(1-r_i z)^2$, using
$\lambda=L+(H-L)(2-z-z^{-1})/4$ and including $r_i=0$ for a polynomial slot. Thus $g/B^2$ is analytic in the exterior, including infinity.

**Sampling lemma.** Uniformly over every allowed choice of poles, $g$ has an exponentially small Fourier tail beyond $m/2$ relative to its circle $L^2$ norm. To see it, fix $\eta>0$ with $(2+\eta)CP<c/2$. For a fixed radius $R_0>1$ sufficiently close to one,
$$
\max_{|z|=R_0}|B(z)|^2
 =\prod_i\left(\frac{R_0-r_i}{1-r_iR_0}\right)^2
 \le R_0^{(2+\eta)kP}.
$$
This follows by differentiation in $\log R_0$ at zero, where the derivative of each log factor before squaring is $p_i\le P$, and compactness of $0\le r_i\le(P-1)/(P+1)<1$. Choose $R_0(P-1)/(P+1)<1$. The exterior Laurent expansion of $g/B^2$ has only nonpositive powers, so its $L^2$ norm at radius $R_0$ is bounded by $\|g\|_2$. Cauchy–Schwarz on the power series of $g$ now gives
$$
 \sum_{n\ge m/2}|g_n|
 \le (1-R_0^{-2})^{-1/2}R_0^{-m/2+(2+\eta)kP}\|g\|_2.
$$
The low part has equal grid and circle norms by discrete orthogonality. Consequently $\|g\|_2\le(1+o(1))\|g\|_m$ uniformly. All circle norms and integrals here use normalized angular measure.

**A missed band.** If $(N F_N-\Psi')/N$ has a positive maximum bounded away from zero along a subsequence, choose the maximizing order $\alpha_N$ at that point. All normalized first derivatives are uniformly Lipschitz by compactness. Since $F_N$ vanishes at both endpoints, pass to a subsequence to obtain a fixed open interval $J\Subset(0,\pi)$ and $\delta>0$ such that
$$
 \Gamma_j'(y)-\Psi'(y)\ge\delta N,\qquad
 \Gamma_j=\sum_{\ell=1}^j\theta_\ell(y,\alpha_N)-\theta_1(y,\alpha_N)/2
$$
on $J$ for every $j$ in a fixed positive fraction of the last time steps. This uses $\theta_\ell'\le\max x'=(P-P^{-1})/4$ on the half circle. For a unit force in the first step alone, divide outputs by $2h_1$. The exact velocity is $Y_j=a\cos\Gamma_j$ with $a=(1+h_1^2\lambda^{\alpha_N})^{-1/2}$, and the energy amplitude equals $a$ at every step. This follows from the first factor $(1-i h_1\omega)^{-1}$ followed by midpoint rotations. Relative full-history error tending to zero forces some such late step to satisfy $\|R_j-Y_j\|_m=o(1)$ since $h_-\le h_j\le h_+$. In particular $\|B R_j\|_m=O(1)$.

Take a fixed smooth nonnegative nonzero bump $\chi$ supported in $J$, and test against
$$
 T(y)=\chi(y)e^{i(\Psi(y)-\Gamma_j(y))}.
$$
For $0\le n<m/2$ its discrete Fourier coefficients satisfy
$$
 |(T,e^{iny})_m|\le C_2\big[(N+n)^{-2}+m^{-2}\big].
$$
Here $(f,g)_m$ denotes the average of $f\overline g$. For the circle frequency $n$ the phase derivative is at most $-\delta N-n$. All second and third derivatives are $O(N)$, so integrating twice by parts gives the first term. The aliases $n+bm$, $b\ne0$, have absolute value at least $(|b|-1/2)m$. On the support of $\chi$ the unmodulated phase derivative has magnitude at most $\max(CP,P/4)N<m/2$ with fixed slack. The same two integrations therefore yield $O((|b|m)^{-2})$ per alias. The grid identity follows by absolute convergence of the Fourier series.

The sampling lemma and these estimates imply $(B R_j,T)_m=o(1)$ by summing the low coefficients and bounding the tail. Yet
$$
 (B Y_j,T)_m=\tfrac12\,\operatorname{avg}_m(\chi a)+
 \tfrac12\,\operatorname{avg}_m(\chi a e^{2i\Gamma_j})
$$
is bounded away from zero. The first term has a uniform positive lower bound. The second tends to zero by the same integration and alias bounds, using $2\delta N\le2\Gamma_j'\le NP/2$ on the support. This contradicts the vanishing error in velocity. Thus $\Psi'/N\ge F_N-o(1)$ uniformly. Adding $o(1)$ mass at $p=1$ to $\sum_i\delta_{p_i}/N$ yields a feasible cover, proving necessity.

Only a fixed common denominator and membership of each output in its rational space were used. No bound on the coefficients between samples and no assumed stability of a solution procedure enter. In particular, a solver with coefficients depending on the complete history cannot avoid this lower bound on the displayed finite sequence. A fixed matrix with few loaded eigenvalues can instead be interpolated exactly at those points.

## Matching upper bound from a thin ellipse

Take $n=\lceil N Q_N\rceil$ quantiles of an optimal measure normalized to probability, one at the midpoint of each successive interval of probability $1/n$. For every $y$, the sum of the $n$ kernels is at least $N F_N(y)-O(1)$. Indeed the discrepancy of the normalized empirical distribution is at most $1/n$ and $p\mapsto K_p(y)$ has uniformly bounded variation. Equivalently, bound each quadrature error by the oscillation on its quantile interval and sum. Moving endpoints a distance at most $N^{-2}$ into the open interval adds $O(N^{-1})$ to the total error. Add $b_N=o(N)$ arbitrary finite strictly negative poles, $b_N\to\infty$. Each contributes at least $1/P$. With $k=n+b_N$ now use one more factor $p=1$ to construct the rational interpolation function $\mathcal P(\lambda(y))=\cos\Psi(y)$ as in [C82](../../cycle82/fraction/CONTOUR.md). It has $k+1$ simple roots in the spectral interval and uses the selected $k$ finite poles. We have
$$
 \Psi'(y)\ge N F_N(y)+b_N/(2P).
$$
Extend $F_N$ evenly and periodically to the full circle. Each $\theta_j$ is even, so $\sum_j|\theta_j'(y,\alpha)|\le N F_N(y)$ there. Likewise $\Psi'$ is even and periodic.

For small $\tau>0$, take the ellipse $\lambda(y-i\tau)$, $0\le y\le2\pi$. It stays in the right half-plane and at distance at least $c_0\tau^2$ from $[L,H]$. Indeed its semiaxes are $(H-L)(\cosh\tau,\sinh\tau)/2$ and the distance to the focal segment is minimized at a major-axis vertex. All phase terms admit analytic continuation on a fixed strip, taking local real branches on the circle. This follows by compactness of the parameters, the positive spectral interval and the absence of poles or zeros of each rotation and Blaschke factor on the real circle. Their third derivatives are uniformly bounded there after shrinking the strip. Since the second-order term in the Taylor expansion is real,
$$
 -\Im\Psi(y-i\tau)\ge \tau\Psi'(y)-C_1(k+1)\tau^3,\qquad
 \sum_j|\Im\theta_j(y-i\tau,\alpha)|
 \le N\tau F_N(y)+C_2 N\tau^3.
$$

For clarity, fix a physical mode $\lambda_0$ and use exactly its modal forcing at all complex arguments $\zeta$ on the ellipse. Write $w=\zeta^{\alpha/2}$, $w_0=\lambda_0^{\alpha/2}$. In coordinates $(v,wu)$, the homogeneous step is a rotation with fixed orthonormal complex eigenvectors and eigenvalues $e^{\pm i\theta_j}$. The difference from the physical solution, in coordinates $(v(\zeta)-v(\lambda_0), w(u(\zeta)-u(\lambda_0)))$, obeys that rotation plus
$$
 (I-h_j w J)^{-1}
 \binom{-h_j(w^2-w_0^2)(u_j(\lambda_0)+u_{j-1}(\lambda_0))}{0},
 \qquad J=\begin{pmatrix}0&-1\\1&0\end{pmatrix}.
$$
All coordinate conversions and the single-step factors outside the propagator are bounded independently of the mode, order and schedule. The triangular sum has operator norm at most $C_3 N\exp(\sum_j|\Im\theta_j|)$ in time-weighted energy on every prefix, using the fixed halfstep bounds. This estimates the difference relative to the true physical history, including cases of forcing cancellation. Adding back that history gives the same bound, with a larger constant, on the complex solution measured with the real energy weight $w_0$.

Interpolate the physical variables $(v,u)$ at the $k+1$ roots with denominator $\prod_i(\lambda+s_i)$ and degree at most $k$ in the numerator. The error at $\lambda_0$ is the contour integral of the vector-valued solution times
$$
 \frac{\mathcal P(\lambda_0)}{\mathcal P(\zeta)}
 \frac{d\zeta}{2\pi i(\zeta-\lambda_0)}.
$$
This follows by residues at the roots and the evaluation point. Analyticity holds throughout the ellipse because $\Re\zeta>0$ there. The numerator is at most one in modulus and $|\mathcal P(\zeta)|\ge\sinh|\Im\Psi|$. Taking $\tau=c_1\sqrt{b_N/N}$ with $c_1>0$ sufficiently small, the real margin dominates the cubic remainders. Provided $b_N^{3/2}/\sqrt N\to\infty$, the resulting relative bound on each mode is
$$
 C_4 N\tau^{-2}\exp\!\left(-c_2 b_N^{3/2}/\sqrt N\right).
$$
Taking $b_N=\lceil C_5 N^{1/3}\log^{2/3}(N/\varepsilon_N)\rceil$ with sufficiently large $C_5$ proves the claim. A finite floating-point verifier needs explicit constants and rounding bounds.

The interpolation rule is linear in the forcing. Interpolating each source history and then combining the results is exactly equivalent, on each physical mode, to interpolating the already combined forcing. Hence the modal relative bounds sum in squared energy for arbitrary source combinations. The interpolation rational space has $k+1$ vectors per source including the source itself, generated by a chain of $k$ shifted inverses. Counting distinct factorizations alone would miss multiplicity.

## An exact one-shift solution for a useful range of steps

Assume $h_j\sqrt H\le1$ for every $j$. The maximizing order is $1$ because $\alpha/\cosh(\log h_j+\alpha x)$ increases with $\alpha$ for $x>0$ and $\log h_j+x\le0$. Suppress $N$ in the notation. Then
$$
 W(\lambda)=\frac1N\sum_j\frac{h_j}{1+h_j^2\lambda},\qquad
 F(y)=\sqrt{\frac{(\lambda-L)(H-\lambda)}{\lambda}}\ W(\lambda).
$$
Let $\lambda_*=\lambda(y_*)$ maximize $F(y)\sin y$ in the open interval. Then
$$
 \boxed{Q_N=F(y_*)\sin y_*,\qquad
 p_*=\cot(y_*/2)=\sqrt{\frac{H-\lambda_*}{\lambda_*-L}},\qquad
 \mu=Q_N\delta_{p_*}.}
$$

For the lower bound, $K_p(y)\sin y\le1$ by the arithmetic-geometric mean inequality, with equality precisely at $p=\cot(y/2)$. To verify feasibility, put $w=-W'/W$. This is the weighted mean of $r_j=h_j^2/(1+h_j^2\lambda)$ with weights proportional to $h_j/(1+h_j^2\lambda)$. Thus $w\le1/(H+\lambda)$ and
$$
 -w'=2\overline{r^2}-w^2\le 2w/(H+\lambda)-w^2.
$$
Here the bar uses the same normalized weights. At a maximizer
$$
 \frac1{\lambda-L}-\frac1{H-\lambda}=\frac1{2\lambda}+w .
$$
The right side is positive and strictly below $1/\lambda$ for $\lambda<H$. These two comparisons give $2LH/(L+H)<\lambda_*<(L+H)/2$, hence $1<p_*<P$. In fact the maximizer is unique. The derivative of the left side minus the right side is bounded above by
$-1/(\lambda-L)^2-1/(H-\lambda)^2+1/(2\lambda^2)+1/(H+\lambda)^2<0$.

For this fixed $p_*$ let $s=(H-Lp_*^2)/(p_*^2-1)>0$. Then $K_{p_*}=\sqrt{(L+s)(H+s)}/(\lambda+s)$. The function $F/K_{p_*}$ is stationary at $\lambda_*$ since $K_{p_*}\sin y$ reaches one there and $F\sin y$ is stationary. We show this is its global maximum. Set
$$
 a=\frac1{2(H-\lambda)},\qquad b=\frac{L}{2\lambda(\lambda-L)},\qquad c=\frac1{\lambda+s}.
$$
The logarithmic derivative of $F/K_{p_*}$ is $D=b+c-a-w$. At any zero $b+c=a+w$. Using $b'\le-2b^2$, $c'=-c^2$, $a'=2a^2$ and the bound for $-w'$ gives
$$
 D'\le-2b^2-c^2-2a^2+4aw-w^2
 \le\frac{-8a^2+8aw-5w^2}{3}<0.
$$
The second inequality uses $2b^2+c^2\ge2(b+c)^2/3$. Every zero therefore crosses downward, so the stationary point is the unique maximum. This proves $F\le Q_N K_{p_*}$ everywhere. Necessity of equality in the kernel bound at $y_*$ forces every optimal measure to use only $p_*$. Quantile placement and oversampling above can use the same repeated shift throughout.

### Two checks

* At $L=512$, $H=2048$, $h_j=1/64$, [integer and rational checks](check.py) give $0.26954980<Q_N<0.26954981$ and $0.17547965<A_N<0.17547966$. The restricted count is over $1.536$ times the unrestricted phase count.
* At $L=338$, $H=1196$, $h_j=1/52$, the stationary equation holds exactly at $\lambda_*=676$, $p_*^2=20/13$ and $Q_N=8/33$. Here $0.15727950<A_N<0.15727951$.

For example, a repeated denominator serves the lower-frequency band with one factorization but cannot remove the excess rank by moving the shift. Replacing the entire interval by a smaller loaded interval changes both constants.

## How conjugate shifts can remove the leading penalty

The restriction to the negative real axis matters. For every fixed $\eta>0$, there is a finite menu of conjugate complex pole pairs depending only on $\eta,L,H,h_-,h_+$ such that, for sufficiently large $N$, at most $N(A_N+\eta)$ pole slots from that menu suffice at any prescribed subexponential tolerance as above. Multiplicities can depend on the schedule. The interpolation space is real. This gives an independent upper construction attaining the unrestricted phase count to arbitrary leading accuracy. It does not bound the conditioning of the needed complex shifted solves.

For $0<r<1$ and $a=r e^{it}$, the disk factor $(z-a)/(1-\overline a z)$ has phase derivative equal to the Poisson kernel
$$
 D_r(y-t)=\frac{1-r^2}{1-2r\cos(y-t)+r^2}.
$$
Take disk zeros in conjugate pairs. The corresponding physical poles are conjugate values
$$
 \lambda(a)=L+(H-L)(2-a-a^{-1})/4,\qquad \lambda(\overline a).
$$
For $0<t<\pi$ both lie off the real axis. The product of the two disk factors is one at $z=1$ and is inverted by $z\mapsto1/z$. Thus the cosine of the total phase, with one additional factor $z$ for the free polynomial degree, is a real rational function of $\lambda(z)$. Indeed, for $k$ finite slots the common denominator of $(B+B^{-1})/2$ in the $\lambda$ variable is proportional to $\prod_a(\lambda-\lambda(a))$, by factoring each $\lambda(z)-\lambda(a)$ using its two zeros $a,a^{-1}$. The numerator has degree $k+1$, as seen from the simple growth at infinity supplied by the extra factor. The phase starts at zero and increases by $(k+1)\pi$ on $[0,\pi]$, since its derivative is even and every factor contributes $2\pi$ on the full circle. The $k+1$ roots therefore give the same interpolation construction.

Extend $F_N$ evenly to the full circle. The functions $F_N$ are equibounded and uniformly Lipschitz by the phase formulas and compactness, including at both endpoints. Give the circle the measure
$$
 d\nu_N(t)=\big(F_N(t)+\eta/2\big)\,\frac{dt}{2\pi}.
$$
Its mass is $A_N+\eta/2$. Choose a common radius $r<1$ sufficiently near one that
$$
 \sup_{N,y}\left|\int D_r(y-t)\,d\nu_N(t)-F_N(y)-\eta/2\right|\le\eta/8.
$$
Indeed the kernel has normalized integral one by the geometric series. In a short arc around $y$ use the common Lipschitz bound, and off the arc its maximum tends to zero with $1-r$. At this fixed radius the kernels are uniformly continuous. Split $(0,\pi)$ into finitely many equal cells and use their midpoints, reflecting to $(-\pi,0)$. Giving each point the mass of its cell changes the displayed convolution by at most another $\eta/8$ for a sufficiently fine mesh independent of $N$. Round $N$ times the masses upward to integers, retaining symmetry. The total number is at most $N(A_N+\eta/2)+O_\eta(1)$ and the phase derivative dominates $N(F_N+\eta/4)$ everywhere.

For this fixed finite menu the analytic strip and cubic bounds in the upper proof are uniform. Choose a sufficiently small fixed ellipse inside the strip so that its cubic losses are smaller than half the linear margin. The relative error is then $O_\eta(N\exp(-c_\eta N))$ on every prefix. Taking $\eta$ successively smaller with increasing thresholds for $N$ gives a sequence of degree at most $N A_N+o(N)$. Neither the number of distinct pole pairs as $\eta\to0$ nor the finite computational cost is controlled by this leading count. Approaching the spectral segment can make individual complex solves expensive. The one-shift real construction and this conjugate-pair construction consequently trade solve complexity against spatial dimension.
