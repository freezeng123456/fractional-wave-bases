# Several reusable real poles for midpoint waves

## Working brief

How many block substitutions are necessary when at most $d$ distinct positive real halfsteps can be factored? Assume exact arithmetic, zero start, bounded step ratios, fixed $d$ and poles chosen from the schedule before the spectrum and loads. The sharp leading dimension is the minimum total mass of $d$ Poisson kernels that dominate the relevant accumulated phase speed everywhere. An exact causal projection gives the upper bound. A single real impulse on a diagonal SPD spectrum gives the lower bound, even allowing separate rational spaces for displacement and velocity with a common denominator, and free source columns.

For vanishing tolerance the design reduces to a one-sided Stieltjes quadrature. Every optimum touches at both endpoints and $d-1$ interior frequencies. For two factors the unique optimum comes from a scalar bisection. Endpoint matching and the count $N$ alone can miss an interior deficit proportional to $N$.

This optimizes a spatial span. It does not control rounding, restrict the physical spectrum, or prove a timing crossover. The decisive implementation test would compare the causal projection with the common multiplier using the same distinct-factor budget and charge synthesis and field rounding. A small algebraic check accompanies this note.

## 1. A projection whose error separates

Use the notation of [SPACE](../../cycle79/skeptic/SPACE.md). To set units take a reference $h$ comparable to the actual halfsteps. Write $r_j=h_j/h$, $b_j=(r_j-1)/(r_j+1)$, $g_s(z)=(z-s)/(1-sz)$ and $G_j=g_{b_j}$. For a list of $M$ possibly repeated replacement ratios $a_i>0$, put
$$
 s_i=(a_i-1)/(a_i+1),\qquad C(z)=\prod_{i=1}^M g_{s_i}(z),\qquad
 \mathcal K_C=\left\{\frac{p(z)}{\prod_{i=1}^M(1-s_i z)}:\deg p<M\right\}.
$$
Use normalized angular measure and analytic square-summable series $H^2$. The space $\mathcal K_C$ is the orthogonal complement of $CH^2$ in $H^2$. Indeed one split at a time uses the reproducing kernel $e_s(z)=\sqrt{1-s^2}/(1-sz)$ and the functions vanishing at $s$, which are $g_sH^2$. Thus $e_{s_i}\prod_{k<i}g_{s_k}$ form an orthonormal basis.

As in SPACE, set $S$ to the zero-start downshift, $D=\operatorname{diag}(b_j)$, $W=\operatorname{diag}(2h_j)$ and
$$
 R=(I+DS)^{-1}(D+S),\qquad
 x(z)=(I-zR)^{-1}v,\quad v=(I+DS)^{-1}(I-D)y.
$$
Here $x_t=G_t x_{t-1}+K_t y_t$, $K_j=(1-b_j)/(1-b_jz)$, with the reference injection $Q=(I-hL)^{-1}B$ factored into the modal input $y$. $L$ is skew in energy. The step Cayley variable is $U=(I+hL)(I-hL)^{-1}$.

Let $P_C$ denote orthogonal projection onto $\mathcal K_C$. Multiplying the Taylor series of $x$ by $\overline C$ on the circle and keeping nonnegative powers gives $C(R)x$ because $C$ has real coefficients and $\rho(R)<1$. Thus
$$
 \boxed{x(z)-P_Cx(z)=C(z)C(R)x(z).}
$$
After synthesis the full history error is $C(U)C(R)x$ with the two factors acting in different coordinates. $C(U)$ is unitary. Causality and zero extension give the all-prefix relative bound $\|W^{1/2}C(R)W^{-1/2}\|_2$, sharp for arbitrary complex modal inputs since $x$ is freely prescribable. This statement does not require arbitrary independent excitation of the two modes of a physical oscillator for the upper bound. For rational data the inequality $C(R)^TWC(R)\preceq\varepsilon^2 W$ can be checked exactly. A binary64 norm estimate alone is insufficient.

Projection needs no roots or derivatives. At node $s$ emit the time coefficient $\sqrt{1-s^2}(I-sR)^{-1}v$ and replace $v$ by $g_s(R)v$. The scalar identity follows by subtracting the $e_s$ component from $(I-zR)^{-1}v$ and dividing by $g_s(z)$. Each node uses a bidiagonal solve with $I+DS-s(D+S)$, hence $O(MN)$ scalar work per full input history. In space, starting at $B_1=B$, emit $\sqrt{a_i}(I-ha_iL)^{-1}B_i$ and set $B_{i+1}=2(I-ha_iL)^{-1}B_i-B_i$. This uses one block substitution per term and at most $d$ distinct factors. Dense reconstruction and all rounding costs are additional.

## 2. The sharp profile

The phase speed of $g_{(a-1)/(a+1)}(e^{i\theta})$ is
$$
 p_a(\theta)=\frac{a}{\cos^2(\theta/2)+a^2\sin^2(\theta/2)},\qquad
 \int p_a\,\frac{d\theta}{2\pi}=1.
$$
Write $T_j=\sum_{i=j}^N2h_i$ and $T_{N+1}=0$. For $0\le e<1$ define
$$
 F_e(\theta)=\max_{j\le t:\ T_t>e^2 T_j}\sum_{i=j}^t p_{r_i}(\theta),\qquad
 D_d(F)=\min\left\{\sum_{l=1}^d w_l:\ w_l\ge0,\ a_l>0,\quad
 G=\sum_l w_l p_{a_l}\ge F\text{ on }[0,\pi]\right\}.
$$
$F_e$ can be evaluated at any one phase by a monotone scan. The minimum exists. A minimizing sequence has bounded weights, and ratios have subsequential limits in $[0,\infty]$. Escaping ratios contribute zero at every fixed interior phase and can be discarded. The remaining inequality extends by continuity to the endpoints. A change of reference transforms all densities by the same positive angular Jacobian, so the value is invariant.

For fixed $d$, bounded $\max h_i/\min h_i$, and fixed $0<\varepsilon<1$, the minimum guaranteed worst-case count satisfies
$$
 \boxed{M_*(\varepsilon,d)=D_d(F_\varepsilon)+o(N).}
$$
If $\varepsilon=\varepsilon_N\to0$ with $\log(N/\varepsilon)=o(N)$, replace $F_\varepsilon$ by $F_0=\sum_i p_{r_i}$ with the same $o(N)$ loss. The quantifier is a schedule-dependent inventory of real poles and integer multiplicities chosen before the SPD spectrum and forcing. Coefficients may be fully adaptive. The result holds for the common state space $Q\mathcal K_C$ and for the larger separate proper rational spaces in $\omega^2$ with common denominator $\prod_i(1+h^2a_i^2\omega^2)$, numerator degrees below $M$, and the source available free in both fields. The common space lies in the latter by taking even and odd parts in $i\omega$.

### Upper bound

For ratios in a fixed compact subinterval of $(0,\infty)$ and $u>0$ sufficiently small, uniformly in $\theta$,
$$
 \log|g_{(a-1)/(a+1)}(e^{u+i\theta})|=u p_a(\theta)+O(u^3).
$$
Reflection across the unit circle makes the log modulus odd in $u$. On a common annulus the third derivatives are bounded. For any transfer $f=K_j\prod_{i=j+1}^t G_i$, the projection error at $|\lambda|=1$ is
$$
 C(\lambda)\oint_{|z|=e^u}\frac{f(z)}{C(z)(z-\lambda)}\frac{dz}{2\pi i}.
$$
This is the nonnegative Fourier part of $f/C$ evaluated at $\lambda$ times $C(\lambda)$, via the Laurent series on the annulus. Suppose $\sum_i p_{a_i}\ge F_e+H$ pointwise and $M=O(N)$. For any qualifying interval, the error divided by $|K_j(\lambda)|$ is bounded by
$$
 \frac{C_1}{u}\exp[-u H+C_2(N+M)u^3].
$$
The constants depend only on the compact ratio bounds. Since $K_j(\lambda)y_j=x_j-G_j(\lambda)x_{j-1}$, summing these errors on any one output row costs at most twice the partial sum of state norms times this bound. The weighted prefix norm thus incurs at most $2N\sqrt{\max h_i/\min h_i}$ times the bound, also for any convex average of qualifying histories in each row. This handles cancellation.

For $e=0$ use the full history. Otherwise use the shortening rule of SPACE with $\delta=e^2$. Whenever $T_t>\delta T_1$ use the full history. On the other rows average histories started at zero at $s$ with weights given by the fraction of $[T_{t+1}/\delta,T_t/\delta]$ covered by $[T_{s+1},T_s]$. Positive weights require $s\le t$ and $T_t>\delta T_{s+1}$, so every nonempty transfer qualifies. The average error before projection is a convex combination of unitary images of $x_s$. The weighted column masses are at most $\delta\cdot2h_s$ by disjointness, giving relative error at most $e$ on every prefix. The shortened algorithm need not share the $O(MN)$ time cost above. Projecting each retained shortened history separately suffices for the dimension result.

For fixed $\varepsilon$ take $e=\varepsilon-1/N$ for large $N$ and allow projection error $\alpha=1/N$. For vanishing tolerance take $e=0$, $\alpha=\varepsilon$. Set $u=(\log(N/\alpha)/N)^{1/3}$ and $H=C_3N^{1/3}\log^{2/3}(N/\alpha)$ for a sufficiently large constant. Add $O(H)$ copies of any one bounded design pole and round all weights up. For bounded ratios every added kernel is bounded below uniformly. Changing $e^2$ by $\Delta$ changes $F_e$ in sup norm by $O(1+N|\Delta|)$, by trimming the right endpoint of each interval until it qualifies. Thus these changes cost $o(N)$.

For rigor when a sequence of optimal design ratios is not known to stay bounded, use compactness. The normalized profiles $F_e/N$ are uniformly bounded, uniformly positive for $e$ bounded away from 1, and uniformly Lipschitz. On any subsequence pass to a uniformly convergent further subsequence with limit $F$. For a positive continuous limit, $D_d(F_e/N)\to D_d(F)$ by the multiplicative sandwich $(1-o(1))F\le F_e/N\le(1+o(1))F$. Use a fixed bounded minimizing design for $F$ scaled by $N(1+o(1))$ to dominate $F_e$ on this subsequence. This proves the leading upper bound for the entire sequence.

### Lower bound, including freely placed real poles

Suppose the count saves a fixed positive fraction of $N$ compared with $D_d(F_\varepsilon)$. Pass to a subsequence as above and also take limits of normalized multiplicities and ratios, discarding escaping ratios. The limiting design must miss the limiting target by a positive amount at some **interior** $\theta_*\in(0,\pi)$, or it would be feasible by continuity. By the trimming bound one can fix $f>\lim\varepsilon$ sufficiently close to that limit so that a pair $j\le t$ with $T_t>f^2T_j$ has
$$
 \sum_{i=j}^t p_{r_i}(\theta_*)-\sum_i p_{a_i}(\theta_*)\ge cN
$$
for some $c>0$ along the subsequence. Escaping design poles and their phase derivatives are harmless on any fixed closed interior arc. The same gap up to $O(1)$ holds for $j+1{:}v$ for all $v\ge t$.

Use one real impulse at $j$, normalized by its nonzero modal injection $Q_0(z)K_j(z)$ with $Q_0=(1+z)/2$. The normalized target for $v\ge j$ is $f_v=\prod_{i=j+1}^v G_i$. Write $p$ for any admissible approximation divided by the same injection and by the modal source amplitude. We may take real field coefficients since the required physical solution is real and taking real parts is nonexpansive. The physical error equals the magnitude of the difference in $v_{\rm phys}+i\omega u_{\rm phys}$ and is symmetric under conjugation.

Crucially, $p/C$ has **no exterior poles**, is bounded at infinity, and its only possible unit-circle pole is of order at most two at $-1$ from the free columns. Indeed $i\omega=(z-1)/(h(z+1))$ and $1+h^2a_i^2\omega^2$ is proportional to $(z-s_i)(1-s_i z)/(z+1)^2$. The proper numerators after division by injection have degrees at most $2M$ over $\prod_i(z-s_i)(1-s_i z)$. Dividing by $C$ leaves denominator $\prod_i(z-s_i)^2$.

With $z=e^{i(\theta_*+x)}$ take probability density proportional to
$$
 w(x)=|1+z|^4\left|\sum_{l=0}^{L-1}e^{ilx}\right|^{12},\qquad L=\lceil N^{3/5}\rceil.
$$
Multiplication by $w$ removes the boundary pole. The positive Fourier exponents of $wp/C$ are at most $6(L-1)+2$, by exterior analyticity and growth at infinity. For $v\ge t$ let $k_v$ be a nearest integer to the phase derivative of $f_v/C$ at $\theta_*$. It exceeds that cutoff. Consequently $p/C$ is orthogonal to $e^{ik_v x}$ in the weighted measure. By Taylor expansion of the phase, $f_v/C$ after removal of its constant phase differs in argument from $k_v x$ by at most $|x|/2+O(Nx^2)$ on the fixed arc. The density has second and fourth moments $O(L^{-2})$ and $O(L^{-4})$ from the geometric sum bound $\min(L,\pi/|x|)$ and normalization of order $L^{11}$. The mass off the arc tends to zero. Taking the real part after demodulation gives correlation at least $1-O(L^{-2}+N^2L^{-4})=1-o(1)$ with the target. Thus every such row has error at least $1-o(1)$ in weighted norm.

A finite diagonal SPD example suffices. For each fixed inventory and $N$, use a sufficiently fine even midpoint grid on the circle. Quadratic forms of all errors converge to their continuous counterparts on the finite-dimensional span of targets and approximants because $w$ cancels boundary singularities even in squared norms. In a basis modulo zero functions this gives relative convergence uniformly in coefficients by positive definiteness of the limiting Gram matrix. Fold the weights of conjugate nodes together and choose the real load so that their squared injection energies are these paired masses. Frequencies $\tan(\theta/2)/h$ on the upper semicircle are positive finite. The true energy in each row after the impulse is one. The relative last-prefix error is at least $(1-o(1))\sqrt{T_t/T_j}>(1-o(1))f$, a contradiction.

For bounded design ratios one can retain a quantitative $O(N^{3/5})$ lower guard at fixed tolerance. The same localization holds uniformly for moving $\theta_*\in[0,\pi]$. The normalization is comparable to $L^{11}(|1+e^{i\theta_*}|+L^{-1})^4$ by integrating over $[-1/L,-1/(2L)]$, and the moment bounds follow by $|1+z|\le |1+e^{i\theta_*}|+|x|$. Choose $f-\varepsilon$ a sufficiently large multiple of $N^{-2/5}$ to cover the correlation loss. If a phase deficit exceeds a sufficiently large multiple of $N^{3/5}$ the same contradiction follows. Otherwise adding $O(N^{3/5})$ copies of an existing pole yields a feasible majorant, by the trimming bound. This estimate makes no claim of a uniform guard for escaping design poles.

## 3. Full-history optimum for any fixed number of factors

Take $F=F_0$. Use $x=\cot^2(\theta/2)$, $t_j=r_j^2$ and $\nu=\sum_j r_j\delta_{t_j}$. Dividing the majorization by $1+x$ converts it to
$$
 g(x)=\sum_{l=1}^d\frac{v_l}{x+\lambda_l}
 \ \ge\ f(x)=\int\frac{d\nu(t)}{x+t},\qquad
 \lambda_l=a_l^2,\quad v_l=w_l a_l,\quad
 \sum_l w_l=\frac1\pi\int_0^\infty g(x)x^{-1/2}dx .
$$
The integral identity follows by $x=\lambda_l u^2$. At infinity comparison and contact are understood for $(1+x)g$ and $(1+x)f$. If the input has at most $d$ distinct steps, copying them gives the exact minimum $N$. Otherwise the following characterization applies.

**All optimal designs occur in this family.** Choose $d-1$ distinct positive numbers $c_i$ and define
$$
 W_*(t)=t\prod_{i=1}^{d-1}(t+c_i)^2,\qquad d\mu=d\nu/W_*.
$$
Take the $d$-node Gaussian rule $(\lambda_l,\gamma_l)$ for $\mu$, exact through degree $2d-1$. Set $v_l=\gamma_l W_*(\lambda_l)$. These designs are feasible for all choices of the contacts. Minimize $\sum_l v_l/\sqrt{\lambda_l}$ over those $d-1$ positive parameters to obtain the exact continuous optimum. The new ratios lie strictly between the smallest and largest original ratios. Thus bounded-ratio full histories do have bounded optimal poles. For $d=1$ the answer is $\sqrt{(\sum_j r_j)(\sum_j1/r_j)}$.

Here is a proof, including global optimality of the reduction. Write $k$ for the number of distinct positively weighted nodes of a minimizing design. There are finitely many contacts unless the functions coincide, excluded by the number of distinct input atoms. Count the interior contacts twice and the endpoints once. The count must be at least $2k$. Indeed, set $u=1/(1+x)$, so the normalized approximant is $\sum_l v_l/(1+(\lambda_l-1)u)$. Varying all positive weights and distinct nodes gives every tangent function of the form
$$
 \frac{P(u)}{\prod_l(1+(\lambda_l-1)u)^2},\qquad \deg P\le2k-1.
$$
The $2k$ derivatives are linearly independent by partial fractions in $x$. If the contact count were smaller, take $P$ negative on the interval except for zeros at every contact, using simple endpoint and double interior factors. This decreases the mass to first order since mass integrates the normalized function against a positive measure. Add a sufficiently small positive multiple of the normalized approximant to the variation. It now increases strictly at every contact and still decreases mass. Compactness yields a feasible strict improvement for a small parameter step.

Conversely count contacts with actual multiplicities, using $u$ at infinity. If this count is $m$, the target measure and quadrature $\sum_l v_l\delta_{\lambda_l}$ agree on all functions $P(t)/W_*(t)$ of numerator degree below $m$, where temporarily $W_*$ is the product of $t+x$ over finite contacts with multiplicities. Indeed finite contacts give the partial fractions and order $b$ at infinity gives the polynomials through degree $b-1$ from the expansion there. For $m\ge2k+1$, taking $P(t)=\prod_l(t-\lambda_l)^2$ contradicts strict positivity of its target integral. Hence there are exactly $2k$ contacts with the minimal counted orders.

The nodes and modified weights $\gamma_l=v_l/W_*(\lambda_l)$ are therefore a Gaussian rule for $\mu=\nu/W_*$. For clarity, $Q(t)=\prod_l(t-\lambda_l)$ is monic orthogonal through degree $k-1$ by exactness. Such a monic polynomial exists uniquely by positive definiteness. It has $k$ distinct roots strictly inside the support interval, since otherwise multiplying by its fewer interior sign-changing factors gives a nonzero integral of one sign. Interpolation on those roots integrates through degree $2k-1$ by division by $Q$. The weights are positive by applying the rule to squares of cardinal polynomials.

Polynomial division of $W_*(t)/(x+t)$ and then $Q(t)^2/(x+t)$ gives the exact identity
$$
 f(x)-g(x)=
 \frac{W_*(-x)}{Q(-x)^2}
 \int\frac{Q(t)^2}{x+t}\,d\mu(t).
$$
If neither endpoint is active then every finite contact is double and this difference is positive away from the contacts, impossible. Therefore both endpoints are active by parity, with exactly $k-1$ double positive contacts. This also proves feasibility for the proposed family, even if contacts coalesce for purposes of an upper bound.

Finally $k<d$ would permit another strict improvement. Choose a new node $s>0$ different from all $\lambda_l$ and write $D_*(x)=\prod_l(x+\lambda_l)$. The function
$$
 H_s(x)=\frac{D_*(-s)^2}{W_*(s)}\,
 \frac{W_*(-x)}{(x+s)D_*(x)^2}
$$
has residue one at $-s$, vanishes at every contact after normalization and is strictly negative at all other positive $x$. Its other terms are simple and double partial fractions at the old nodes, so it is attainable as a first variation adding one new positive weight. As before add a sufficiently small positive multiple of $g$ to this variation to guarantee feasibility and retain the strict cost decrease. This proves $k=d$.

A useful stationarity test follows. Write $D_*(x)=\prod_l(x+\lambda_l)$ and $J(x)=\prod_{i=1}^{d-1}(x-c_i)$. At a minimum $J$ is the monic orthogonal polynomial through degree $d-2$ for the measure
$$
 \frac{x^{1/2}\,dx}{D_*(x)^2},\qquad 0<x<\infty .
$$
Indeed every tangent $xJ(x)P(x)/D_*(x)^2$ with $\deg P\le d-2$ vanishes at all normalized contacts. If its mass derivative were nonzero, one sign plus a small positive multiple of $g$ would improve the cost. This test supplies necessary conditions without asserting uniqueness for $d>2$.

## 4. Two distinct factors need only bisection

Assume at least three original ratios. For one contact $c>0$, compute
$$
 m_j=\int\frac{t^j}{t(t+c)^2}\,d\nu(t)\quad(0\le j\le3),\quad
 S=\frac{m_0m_3-m_1m_2}{m_0m_2-m_1^2},\qquad
 P=\frac{m_1m_3-m_2^2}{m_0m_2-m_1^2}.
$$
The Gauss nodes $\lambda_-<\lambda_+$ are the roots of $t^2-St+P$ by orthogonality. For $A=\sum_j r_j$ and $B=\sum_j1/r_j$,
$$
 g(x)=\frac{Ax+BP}{x^2+Sx+P},\qquad
 D_2(F_0)=\frac{A+B\sqrt P}{\sqrt{S+2\sqrt P}}
 \quad\text{at the unique solution of}\quad
 \boxed{c=\sqrt{P(c)}} .
$$
The first equality follows from both endpoint contacts. The cost follows by adding the two weights determined by $\sum_l w_l a_l=A$ and $\sum_l w_l/a_l=B$. The scalar equation follows from the stationarity test for $J=x-c$. Indeed the substitution $x=P/y$ gives
$$
 \int_0^\infty\frac{x^{3/2}}{(x^2+Sx+P)^2}dx
 =\sqrt P\int_0^\infty\frac{x^{1/2}}{(x^2+Sx+P)^2}dx .
$$

To see uniqueness and obtain a bracketing algorithm, let $b=(1,t)^T$ and set
$$
 A_0=\int bb^T d\mu,\qquad A_1=\int tbb^T d\mu,\qquad
 K=\int\frac{c}{t+c}bb^T d\mu,\qquad
 Z=A_0^{-1/2} A_1 A_0^{-1/2},\quad Y=A_0^{-1/2} K A_0^{-1/2}.
$$
$P=\det A_1/\det A_0$. Logarithmic differentiation using $d\mu=d\nu/[t(t+c)^2]$ gives
$$
 \frac{d\log\sqrt P}{d\log c}
 =\operatorname{tr}\big[(I+c Z^{-1})(Y-c(Z+cI)^{-1})\big].
$$
In the orthonormalized polynomial basis of degree below two in $L^2(\mu)$, $Z$ compresses multiplication by $t$ and $Y$ compresses $c/(t+c)$. Coupling of multiplication by $t$ to the orthogonal complement has rank at most one, since constants map into the same space. The block inverse formula for multiplication by $t+c$ therefore shows $Y-c(Z+cI)^{-1}$ is positive semidefinite of rank at most one. Also $Y<I$, so the difference is strictly smaller than $I-c(Z+cI)^{-1}=(I+cZ^{-1})^{-1}$ in the positive definite order. Congruence by $(I+c Z^{-1})^{1/2}$ proves the displayed trace lies in $[0,1)$. Hence $\sqrt P/c$ decreases strictly. It crosses one inside $[\min t_j,\max t_j]$ since both nodes lie in this interval's interior. Every optimum solves the equation and the solution is unique. Bisection needs only four scalar sums per iteration. For rational input data the comparison $P(c)>c^2$ can use exact arithmetic.

**A three-level falsification.** Repeat $(1/2,1,2)$ equally often. Per triplet $A=B=7/2$. Two reciprocal ratios with equal weights $3/2$ and $a+1/a=7/3$ match both endpoints using exactly three terms in the continuous design. But their total phase speed at $\theta=\pi/2$ is $18/7$, below $13/5$ by $1/35$. Thus both endpoint checks and the rank count pass while the interior gap grows as $N/105$. The optimum has contact $c=1$ by reciprocal symmetry and uniqueness. Its reciprocal ratios satisfy $a+1/a=\sqrt{70/13}$ and equal weights sum to $\sqrt{91/10}=3.0166206258\ldots$ per triplet. One factor costs $7/2$, three factors cost $3$.

## 5. How the overhead depends on the number of factors

For full histories $D_d(F_0)\ge N$ by integrating the phase speeds. Equality requires the exact density and thus at most $d$ distinct original ratios, by uniqueness of partial fractions.

For $\kappa=\max r_j/\min r_j$, grouping the log ratios into $d$ equal bins and designing one pole per bin gives
$$
 D_d(F_0)\le N\cosh\left(\frac{\log\kappa}{2d}\right).
$$
Indeed for numbers in $[l,u]$, each satisfies $r+lu/r\le l+u$, whence the one-pole cost per item is at most $(l+u)/(2\sqrt{lu})$. Conversely take $d+1$ equally populated levels spaced by $(\log\kappa)/d$ in log scale. One level $r$ is at least half this spacing from all $d$ design log ratios. At $x=r^2$, the ratio of the phase speed of any such design pole to that of the uncovered level is $2ar/(a^2+r^2)=\operatorname{sech}(\log(a/r))$. Therefore
$$
 D_d(F_0)\ge \frac{N}{d+1}\cosh\left(\frac{\log\kappa}{2d}\right)
$$
on this example. The worst overhead grows as $\Theta_d(\kappa^{1/(2d)})$ for fixed $d$ in the **continuous design problem**. The dimension asymptotic in Section 2 first holds at fixed contrast. No uniform remainder as $\kappa\to\infty$ is asserted.

For fixed contrast a faster bound uses the quadrature instead of bins. For $x>0$ the integral $\int [Q(t)/Q(-x)]^2d\mu/(x+t)$ in Section 3 is minimal among polynomials of degree at most $d$ taking value one at $-x$. Any difference is $(t+x)$ times a polynomial of degree below $d$, orthogonal to $Q$. Test with $(t-a)\prod_i(t-c_i)$ normalized at $-x$. This yields
$$
 0\le\frac{g-f}{f}\le
 \max_{t\in\operatorname{supp}\nu}
 \frac{(t-a)^2}{4at}\prod_i\left|\frac{t-c_i}{t+c_i}\right|^2 .
$$
Here $x/(x+a)^2\le1/(4a)$ and $|(x-c_i)/(x+c_i)|\le1$. Taking all contacts and $a$ equal to $\sqrt{(\min t_j)(\max t_j)}$ and integrating gives
$$
 0\le D_d(F_0)/N-1\le
 \frac{(\kappa-1)^2}{4\kappa}\left(\frac{\kappa-1}{\kappa+1}\right)^{2d-2}.
$$
This last bound concerns the continuous pole inventory. It does not remove the separate finite-$N$ projection guard, round integer multiplicities for free, or replace a finite-precision test.

## 6. A constructive two-factor design for fixed tolerances

For $F_e$ with shortened histories, define $f(x)=F_e(\theta)/(1+x)$ as above. This is the maximum of the qualifying interval Stieltjes sums. Let $A_0$ and $B_0$ be the largest qualifying sums of $r_j$ and $1/r_j$ respectively. A single pole of cost $M_1=\sqrt{A_0 B_0}$ is optimal among one-pole designs. Each interval is dominated by its own endpoint-matched design by Section 3, and $AB/(Bx+A)$ is increasing in both arguments. The two endpoint constraints force this cost for one pole.

For two poles a scalar search with a convex inner problem suffices, even when the active interval changes with phase. Fix $v=a_1a_2>0$ and minimize
$$
 \frac{(A+Bv)^2}{S+2v}
$$
over $A\ge A_0$, $B\ge B_0$, $S\ge2v$ subject to
$$
 Ax+Bv^2\ge f(x)(x^2+Sx+v^2),\qquad 0<x<\infty .
$$
The objective is quadratic over linear, and every constraint is affine in the three variables. This gives the exact **squared** minimum cost at that product, including designs with a zero weight. Indeed any realizable two-pole majorant has this numerator and denominator with $S=a_1^2+a_2^2$. Conversely a one-pole solution fits every $v$ by taking $S=A_0/B_0+B_0v^2/A_0$. At any point with objective at most $M_1^2\le AB$, necessarily
$$
 S\ge A/B+Bv^2/A.
$$
Hence $A/B$ lies between the positive roots of $t^2-St+v^2$. Taking the roots as squared ratios gives nonnegative weights by the endpoint equations, including the coincident-root limit. No nonconvex residue test remains. Attainment follows since the constraint at $x=1$ bounds $S$ linearly in $A+Bv$, whereas the objective cap bounds $(A+Bv)^2$ linearly in $S$. For rational candidates one can check each interval inequality after clearing its positive denominators by a univariate polynomial positivity test. Large numbers of such checks may be expensive.

A finite search interval and mesh for a prescribed relative loss follow directly. Write $u=\sin^2(\theta/2)$, let $m>0$ bound $F_e$ below, $M$ bound it above and $L$ be a Lipschitz bound in $u$. These exist explicitly by summing individual suprema and derivative bounds, and using any one qualifying interval for the lower bound. Pick $0<\xi<1$, $0<\delta<1/2$, $R_0>1$ such that
$$
 \delta(M+L)+M_1/(R_0\delta)\le\xi m.
$$
Discard from an optimal design all ratios outside $[1/R_0,R_0]$. Their total density on $[\delta,1-\delta]$ is at most $M_1/(R_0\delta)$. On either omitted end interval each retained kernel is at least $1-\delta$ times its value at the nearer endpoint of the interior interval, directly from its affine denominator. The retained sum therefore dominates $(1-\xi)F_e$ everywhere. Scale by $1/(1-\xi)$. Now sample $\log v$ throughout $[-2\log R_0,2\log R_0]$ to within $\tau$. Changing just one log ratio by at most $\tau$ changes its kernel by a factor in $[e^{-\tau},e^\tau]$, since $|\partial_{\log a}\log p_a|\le1$. Scaling weights by $e^\tau$ restores feasibility. If only one pole remains, it fits every product. The best sampled convex minimum in cost is thus within $e^\tau/(1-\xi)$ of optimum before inner numerical errors. The same truncation and a mesh for each individual log ratio give a slower constructive search for any fixed $d$ using linear optimization in the weights.

## 7. Finite projection guard and controls

For a finite sufficient scalar bound in Section 2 put $q=\max(|b_j|,|s_i|)$ over all actual and design poles, $\rho=e^u>1$, $q\rho<1$ and $H=\min_\theta(\sum_i p_{a_i}-F_e)$. The additional relative error from projection is bounded by
$$
 2N\sqrt{\kappa}\frac{\rho}{\rho-1}\frac{1+q}{1-q\rho}
 \exp\left[-uH+\frac{(N+M)u^3}{3}
 \frac{q\rho(1+q\rho)}{(1-q\rho)^3}\right].
$$
Indeed $\log|g_s(\rho e^{i\theta})|=u+2\sum_{k\ge1}s^k\sinh(ku)\cos(k\theta)/k$ by expanding each logarithm. Use $|\sinh y-y|\le y^3e^y/6$ for $y\ge0$ and sum $\sum k^2(q\rho)^k$. The prefactor follows from the Cauchy kernel, the transfer injection ratio and the weighted prefix sum. This bounds analytic approximation only. Numerical evaluation for a guarantee needs outward enclosures or a suitable exact test.

[check.py](check.py) uses exact rational comparisons for 48 bisections, sampled majorization checks and an off-circle projection identity. The symmetric three-level cost squared is exactly $91/10$. A separate eight-step asymmetric list brackets the contact within $3.2\times10^{-14}$ near $1.65981749187018$. A binary64 evaluation of the projection on $z=0.6+0.8i$ gave a maximum absolute defect below $4.3\times10^{-15}$ in [check.log](check.log). This last observation does not certify floating-point evaluation.
