# How many copies of one real pole does the wave history need?

## Working brief

For the zero-start midpoint wave of [cycle 77](../../cycle77/wave/WAVE.md), can one reusable real factor certify every weighted prefix? Assume arbitrary positive halfsteps, arbitrary source histories, skew dynamics in energy and exact arithmetic. Root interpolation has an exact spectral error matrix of size $N$ independent of the spatial dimension. An outer-circle bound is cheaper. The relevant degree is the larger sum of the step ratios or their reciprocals. Its minimum is the geometric mean of the two raw sums. A localized impulse proves near necessity on arbitrary SPD spectra, even if separate real displacement and velocity coefficients are selected adaptively.

At fixed tolerance, root interpolation can be suboptimal. On a uniform mesh an average of shorter histories attains the exact minimax relative error $\sqrt{1-M/N}$ for $M<N$ in the common state polynomial space. A weighted version gives a sharp leading-order degree for every bounded-ratio grid. This is an exact-arithmetic result. The scalar enclosure does not charge rounding the spatial orbit, transfer filters or synthesis. The next decisive check is whether the savings survive those charges and whether the target spectra actually reach the adverse phase arcs.

## Model

Write $W=\mathrm{diag}(\tau_j)$, $\tau_j=2h_j>0$ and $\|x\|_r^2=\sum_{t\le r}\tau_t\|x_t\|^2$ in energy coordinates. Set
$$
 U=(I+hL)(I-hL)^{-1},\qquad Q=(I-hL)^{-1}B,\qquad L^*=-L.
$$
The repeated-pole space consists of $p_t(U)Q$ with $\deg p_t<M$ (vector coefficients with multiple loads). Let
$$
 r_j=h_j/h,\quad b_j=(r_j-1)/(r_j+1),\quad
 G_j(z)=\frac{z-b_j}{1-b_jz},\quad K_j(z)=\frac{1-b_j}{1-b_jz},
 \quad G_{a:t}=\prod_{i=a}^tG_i.
$$
Empty products are one. In an eigenmode $\lambda$ of $U$ on the unit circle, with $y_j=\tau_j(Qc_j)_\lambda$, the exact recurrence is
$$
 x_t(\lambda)=G_t(\lambda)x_{t-1}(\lambda)+K_t(\lambda)y_t,\qquad x_0=0.
$$
All estimates are uniform in $\lambda$. In particular the modal input need not be reconstructed in a poorly conditioned source chart.

## 1. Exact interpolation error

Let $S$ shift time down by one with zero first row, $D=\mathrm{diag}(b_j)$ and
$$
 A(z)=I+DS-z(D+S),\qquad R=(I+DS)^{-1}(D+S).
$$
Then $A(z)x(z)=(I-D)y$. The divided difference factors as
$$
 \frac{x(z)-x(\lambda)}{z-\lambda}=H(z)x(\lambda),
 \qquad H(z)=(I-zR)^{-1}R.
$$
$R$ is lower triangular with diagonal $b_j$, so its spectral radius is below one. A roots-of-unity interpolant of degree below $M$ obeys
$$
 \boxed{\quad I_M x(\lambda)-x(\lambda)
 =(1-\lambda^M)\,R^M(I-R^M)^{-1} x(\lambda).\quad}
$$
Indeed the Lagrange weight at $\zeta^M=1$ is $(\lambda^M-1)\zeta/[M(\lambda-\zeta)]$. The mean of $\zeta H(\zeta)$ is the sum of $R^{kM}$ over $k\ge 1$. Everything is causal, so an all-prefix relative bound is
$$
 e_M=2\|W^{1/2}R^M(I-R^M)^{-1}W^{-1/2}\|_2.
$$
This is sharp for an unrestricted complex scalar mode and arbitrary inputs. Choose $\lambda^M=-1$ and prescribe an extremizing history through the recurrence. A real velocity force in one physical oscillator ties the two rotation modes together. The upper bound remains valid, but equality has not been shown under this restriction. Exact rational time steps and reference permit a rational test of $4E^TWE\preceq \varepsilon^2 W$ for $E=R^M(I-R^M)^{-1}$. Merely evaluating a matrix norm in floating point is not a proof.

A scalar bound avoids powers of a nonnormal matrix. For $1<\rho<1/\max|b_j|$, Cauchy interpolation gives
$$
 e_M\ \le\ \frac{2\rho}{\rho^M-1}\,
 \|W^{1/2} H_{\mathrm{abs}} W^{-1/2}\|_2,\qquad
 (H_{\mathrm{abs}})_{tj}=\max_{\pm}|H_{tj}(\pm\rho)|.
$$
The integral uses $H(z)/(z^M-1)$ and the divided difference removes the factor $1/(z-\lambda)$. For $j<t$,
$$
 H_{tj}(z)=
 \frac{(1-b_j b_{j+1})G_{j+2:t}(z)}
 {(1-b_j z)(1-b_{j+1}z)},\qquad H_{tt}=\frac{b_t}{1-b_t z}.
$$
With $z=\rho e^{i\theta}$ and $s=\cos\theta$, $\log|G_j|$ equals
$\tfrac12\log(1+(\rho^2-1)(1-b_j^2)/(1+\rho^2 b_j^2-2\rho b_j s))$.
This is convex in $s$, as are the reciprocal-denominator log moduli. Thus one common sign maximizes each entry. Summing separate factor maxima can lose the cancellation between short and long steps. For an $O(N)$ test replace the maximum by the sum of the two endpoint moduli and use the square root of the product of the scaled maximum absolute row and column sums. For either sign the off-diagonal entries are products of a starting coefficient and a chain of positive factors, so row and column sums use forward and backward recurrences.

There is an even simpler linear-work bound for arbitrary shortened histories. Write
$$
 \kappa=\max h_j/\min h_j,\quad \eta=\max_j\max(r_j,1/r_j),\quad
 q=\max|b_j|=\frac{\eta-1}{\eta+1},\quad
 D_{j:t}=\max\left(\sum_{a=j}^t r_a,\sum_{a=j}^t1/r_a\right).
$$
Use $D_{t+1:t}=0$. For $\rho=e^u$ and $0<u\eta\le1$, $q\rho<1$ and
$$
 \log |G_a(\pm\rho)|=2\,\mathrm{atanh}(\sigma_a^\pm\tanh(u/2))
 \le u\sigma_a^\pm+(u\eta)^3/9,\qquad
 \sigma_a^+=r_a,\quad\sigma_a^-=1/r_a .
$$
Expand $\mathrm{atanh}$ and bound its tail by $x^3/[3(1-x^2)]$ for $x\le1/2$. For a transfer from $j$ to $t$ with $D_{j:t}\le m$, the Cauchy interpolation error on $K_j(z)G_{j+1:t}(z)y_j$ is bounded by
$$
 C_M(m)(\|x_j\|+\|x_{j-1}\|),\qquad
 C_M(m)=\frac{2\rho}{(\rho-1)(\rho^M-1)}
 \frac{1+q}{1-q\rho}
 \exp(um+N(u\eta)^3/9).
$$
Here $K_j(\lambda)y_j=x_j-G_j(\lambda)x_{j-1}$ and
$|K_j(z)/K_j(\lambda)|\le(1+q)/(1-q\rho)$. Thus a convex average of shortened transfers with $D\le m$, each applied to the same forcing, incurs at most
$$
 \alpha=2N\sqrt\kappa\, C_M(m)
$$
in relative prefix norm. The sum of the input differences through $t$ is bounded by $2\sum_{j\le t}\|x_j\|$. The scaled lower triangular sum has norm at most $N\sqrt\kappa$. This proof covers source cancellation, all weighted prefixes and all spatial frequencies. The growth term may instead use the exact maximum of the two endpoint products over the full interval when selecting $m=D_{1:N}$.

For bounded $\eta$ and $\log(N/\alpha_*)=o(N)$, taking $u=\eta^{-1}(\log(N/\alpha_*)/N)^{1/3}$ gives $\alpha\le\alpha_*$ as soon as $M\ge m+C_\eta N^{1/3}\log^{2/3}(N/\alpha_*)$ with a sufficiently large constant. The practical test is the displayed finite bound or the exact matrix. In particular, choosing $m=D_{1:N}$ gives the full-history leading degree
$$
 D_{1:N}=\max\left(\frac{\sum h_j}{h},h\sum 1/h_j\right),
 \qquad \min_h D_{1:N}=\sqrt{\left(\sum h_j\right)\left(\sum 1/h_j\right)}.
$$
The minimizing $h$ is the square root of the ratio of the two sums. The leading count is at least $N$, with equality for constant steps. This is a one-factor substitution cost, distinct from the all-spaces rank lower bound of cycle 77.

## 2. Fixed-tolerance improvement by averaging shortened histories

Take $T_j=\sum_{a=j}^N\tau_a$, $T_{N+1}=0$. Define
$$
 \delta(m)=\max_{j\le t:D_{j:t}>m} T_t/T_j
$$
with empty maximum zero. This is computable in one monotone scan. It is the smallest fraction of tail energy that the following truncation rule can charge.

* If $D_{1:t}\le m$, retain the full history.
* Otherwise let $l_t$ be the smallest $s\in\{1,\dots,t\}$ with $D_{s+1:t}\le m$. Put $\delta=\delta(m)>0$. Then $D_{l_t:t}>m$ and $T_t/\delta\le T_{l_t}$. For each $s$ let $a_{ts}$ be the fraction of the interval $[T_{t+1}/\delta,T_t/\delta]$ covered by $[T_{s+1},T_s]$.
* Replace $x_t$ by the weighted average of the forced solutions starting at zero at time $s$ and using only inputs $s+1,\ldots,t$. Interpolate these shortened histories with the same $M$ roots. Empty histories are zero.

The weights sum to one, have support $l_t\le s\le t$, and satisfy $\sum_t\tau_t a_{ts}\le\delta\tau_s$ because the averaging intervals are disjoint. Before interpolation the error on a late row is $\sum_s a_{ts}G_{s+1:t}(U)x_s$. Each product is unitary. Jensen's inequality and the column masses therefore give at most $\delta\|x\|_r^2$ squared error on every prefix. Including interpolation, the relative error is bounded by
$$
 \boxed{\sqrt{\delta(m)}+\alpha.}
$$
Only $O(N)$ pairs have nonzero weight. For each root, a prefix product $P_t=G_{1:t}$ and the full filter values give the shortened value as $x_t-(P_t/P_s)x_s$. This costs $O(MN)$ scalar work with one source. A direct subtraction here can lose relative accuracy at a cancelling row. The proof applies to exact arithmetic and the prefix norm only.

For uniform steps and $h=h_j$, $G_j(z)=z$, $K_j=1$. A length-$M$ history has exact degree below $M$. Thus for $1\le M<N$ this rule attains $\sqrt{(N-M)/N}$ without aliasing. Conversely a first-step impulse with equal injected energy on an even midpoint grid of more than $2N$ phase points has exact response $z^{t-1}$ after dividing out the injection. For all $t>M$ it is orthogonal to every polynomial of degree below $M$. This proves the exact minimax claim in the common state polynomial space with no free source vector. For plain root interpolation on this example the two distinct Fourier modes at $t>M$ give twice the squared error. A fixed tolerance genuinely changes the optimal count even as $N\to\infty$.

## 3. A lower bound from the local phase speed

The adverse examples below use a real diagonal SPD stiffness, one real velocity load and one impulse. The load and frequencies may depend on the schedule, $h$ and $M$. The output coefficients may depend on the entire problem and the input. No linearity of the algorithm is assumed.

For any integer $L_0\ge2$ put
$$
 K=6(L_0-1)+2,\qquad g=\eta+K+1.
$$
Choose any pair $j\le t$ with $D_{j:t}>M+g$. Select $\theta_*=0$ or $\pi$ for the maximizing sum in $D_{j:t}$. Let $\sigma_a$ be $r_a$ or $1/r_a$ respectively. On the phase circle $z=e^{i(\theta_*+x)}$, $-\pi\le x<\pi$, use the nonnegative polynomial density
$$
 w(x)=|1+z|^4\left|\sum_{a=0}^{L_0-1}e^{iax}\right|^{12}
$$
normalized to mass one. Only the factor $|1+z|^4$ is needed to include an unshifted free source in each physical field. If neither field has a free source this factor may be omitted. For a finite example use any sufficiently fine even midpoint grid with $J>M+K+\eta N+2$ points and discrete normalization. The strict size inequality prevents aliasing in the orthogonality test below. The midpoint grid omits both $1$ and $-1$ and is conjugate symmetric. Integrals with respect to the normalized discrete or continuous density are written $\mathbb E$.

Each upper-half phase $\theta$ corresponds to a positive finite frequency $\omega=\tan(\theta/2)/h$. In the physical wave mode write the complex coordinate $v+i\omega u$. Its injection for $\tau_j c_j=1$ is $b(\omega)Q_0(z)K_j(z)$ with $Q_0=(1+z)/2$. Choose real load magnitudes so the squared injection energies equal the paired masses $w(\theta-\theta_*)+w(-\theta-\theta_*)$ after discrete normalization. This is possible even near $-1$ because $Q_0K_j$ never vanishes on the grid. The exact modal response divided by the injection for times $v\ge j$ is $f_v=G_{j+1:v}(z)$, of unit modulus. Its unnormalized physical energy summed over modes is one at every such time. For complex outputs use both coordinates $v_{\rm phys}\pm i\omega u_{\rm phys}$ and their mean squared magnitude to recover the energy. Thus paired phases remain valid even with complex coefficients.

For a common state polynomial the approximation divided by injection is $p_v/K_j$, of degree at most $M$. More generally permit *separate* displacement and velocity in the rational span with denominator $(1+h^2\omega^2)^M$ and numerator degree below $M$ in $\omega^2$, plus the load itself in either field. Indeed
$$
 i\omega=\frac{z-1}{h(z+1)},\qquad 1+h^2\omega^2=\frac{4z}{(z+1)^2}.
$$
After dividing $v_{\rm phys}+i\omega u_{\rm phys}$ by $bQ_0K_j$, the proper terms have Laurent exponents in $[-M,M]$. Free source terms have poles of order at most two at $-1$, cancelled by $|1+z|^4=(1+z)^4/z^2$. Consequently the product of $w$ and every admissible normalized approximation $p$ has Laurent exponents in $[-M-K,M+K]$ for $M\ge1$. This statement is about these spans. Extra independent spatial vectors, additional poles or general spatial nonlinear reconstruction are outside it.

For $v\ge t$ let $k_v$ be a nearest integer to $\nu_v=\sum_{a=j+1}^v\sigma_a$. Then $k_v>M+K$, since omitting step $j$ loses at most $\eta$. Hence
$$
 \mathbb E[e^{-ik_v x}p(z)]=0.
$$
In contrast, $f_v$ is nearly this Fourier mode on the chosen arc. Up to its constant value at $\theta_*$, each factor has phase $2\arctan(\sigma_a\tan(x/2))$. For $|x|\le1$ the derivative is
$$
 \frac{\sigma_a}{1+(\sigma_a^2-1)\sin^2(x/2)}.
$$
It differs from $\sigma_a$ by at most $\eta^3 x^2/2$. Integrating gives a phase error from $k_v x$ of at most $|x|/2+N\eta^3|x|^3/6$. Define
$$
 \Delta=\mathbb E\left[
 \begin{cases}
 \min(2,\tfrac12(|x|/2+N\eta^3|x|^3/6)^2),& |x|\le1,\\
 2,& |x|>1.
 \end{cases}\right]
$$
The real part of the demodulated exact response after removal of its constant phase is at least $1-\Delta$ in expectation. Cauchy–Schwarz thus gives $\|f_v-p\|_{L^2(w)}\ge(1-\Delta)_+$ at every $v\ge t$. Summing these errors and normalizing by the full exact energy $T_j$ proves
$$
 \boxed{\qquad
 \text{worst relative error}\ \ge\ (1-\Delta)_+ \sqrt{\delta(M+g)}.
 \qquad}
$$
Use the pair achieving the maximum defining $\delta$ and its corresponding endpoint when computing $\Delta$. A zero maximum requires no example. This argument uses only the last prefix.

For a simple asymptotic estimate take $L_0=\lceil\eta N^{3/7}\rceil+1$. On the continuous circle,
$\mathbb E|x|^a=O(L_0^{-a})$ for $a=2,6$ at either endpoint. The geometric sum has size at most $\min(L_0,\pi/|x|)$ and size at least a constant times $L_0$ on $[1/(2L_0),1/L_0]$. On this small interval $|1+z|^4$ is comparable to $1$ or $|x|^4$, and the respective global upper bounds hold throughout the circle. Splitting the integrals at $1/L_0$ proves the estimates since $12>6+4+1$. A sufficiently fine finite grid attains the same bounds by convergence. It follows that $\Delta=O(L_0^{-2}+N^2\eta^6 L_0^{-6})=O(N^{-4/7})$ and $g=O(\eta N^{3/7})$. The constants are independent of $h$.

## 4. Optimizing the reference for the requested tolerance

For $0<\varepsilon<1$, define
$$
 A_\varepsilon=\max_{j\le t:T_t>\varepsilon^2 T_j}\sum_{a=j}^t h_a,\qquad
 B_\varepsilon=\max_{j\le t:T_t>\varepsilon^2 T_j}\sum_{a=j}^t 1/h_a,\qquad
 D_\varepsilon(h)=\max(A_\varepsilon/h,hB_\varepsilon).
$$
The admissible sets are nonempty and each maximum is available in linear work by a monotone scan. By definition $\delta(m)\le\varepsilon^2$ iff $m\ge D_\varepsilon(h)$. For $0<e<f<1$ one has
$$
 0\le D_e(h)-D_f(h)\le\eta(1+\kappa N(f^2-e^2)).
$$
To see this, decrease the right endpoint of the maximizing interval until $T_t>f^2T_j$. Every removed step increases the tail by at least $\min\tau$, and the loss in either width per step is at most $\eta$.

For fixed $\varepsilon\in(0,1)$ and bounded $\kappa$, the lower bound forces
$$
 M\ \ge\ D_\varepsilon(h)-O_{\varepsilon,\kappa}(\eta N^{3/7}).
$$
Use $f=\varepsilon/(1-\Delta)$ with a common upper bound on $\Delta$ for both endpoints. For the upper bound choose $\alpha_*=\min(1/N,\varepsilon/2)$ and $m=D_{\varepsilon-\alpha_*}(h)$. With bounded $\eta$, the algorithm needs at most
$$
 D_\varepsilon(h)+O_{\kappa,\eta}\big(N^{1/3}\log^{2/3}(N/\varepsilon)\big)
$$
terms, rounding the count up. Because $D_\varepsilon(h)\ge c_{\varepsilon,\kappa} N\eta$ (use a fixed positive fraction of the earliest steps), the relative lower loss vanishes uniformly in $h$. The minimizing reference $h_\varepsilon=\sqrt{A_\varepsilon/B_\varepsilon}$ lies between the smallest and largest halfstep. Indeed each interval has a ratio of the two sums between the squares of those extrema. Therefore, for a reference chosen from the schedule before the spectrum and forcing are revealed,
$$
 \boxed{\displaystyle\min_h M_{\rm worst}(\varepsilon,h)
 =\sqrt{A_\varepsilon B_\varepsilon}+o(N).}
$$
The upper bound uses a common polynomial, so it also fits the separate real rational spaces. To verify this inclusion, the real even and odd parts in $i\omega$ of $Q_0(z)p(z)$ have denominator $(1+h^2\omega^2)^M$ and numerator degrees below $M$ in $\omega^2$ after factoring $i\omega$ from the odd part. The lower bound allows free source columns in both fields. Taking the inner minimization over $h$ separately after observing each load or spectrum is a different quantifier and is not covered.

When $\varepsilon^2<\tau_N/T_1$, all intervals qualify and $D_\varepsilon=D_{1:N}$. For smaller tolerances the full-history interpolation already suffices at leading order, provided the logarithmic guard is $o(N)$. For example, balanced repeated pairs $h_j\in\{1,4\}$ give $h=2$ and $D_{1:N}=1.25N$, independent of the ordering. The cheap endpoint formula is then sharper than taking the product of the separate factor maxima, which gives leading width $2N$.

## Limits and useful falsification tests

1. The scalar aliasing matrix can have severe transient growth despite $\max|b_j|\ll1$. Uniform steps give spectral radius zero and still require $M$ close to $N$. Compare the integral bound, the exact finite matrix and the observed interpolation error on a unit-circle mode with $\lambda^M=-1$.
2. Match an ordering and its reversal at the same $h$. The leading full width agrees, but the fixed-tolerance $D_\varepsilon$ and finite norms can differ. The worst-case spectrum for a large negative endpoint phase can require extreme Courant numbers and very large unscaled load components. A narrow physical band or fixed load may need far fewer modes.
3. For a cancellation control, pick a complex modal history supported only at the first step and realize it through the recurrence. Uniform-step interpolation with $M<N$ can leak this state into a later row. A test using only independent random forces is weak against this failure.
4. The full repeated-pole factor can be more expensive than multiple factors when $\kappa$ is large. The result bounds a spatial span and its aliasing error. It does not certify field rounding, claim useful parallel speedup, or establish a timing crossover.

## 5. A sharper obstruction for plain roots-of-unity interpolation

The fixed-tolerance improvement above actually changes the algorithm. For the original full-history roots-of-unity rule, assume bounded $\kappa$ and $\eta$. For any fixed $0<\varepsilon<\min(1,2/\kappa)$, its worst-case all-prefix specification forces
$$
 M\ge D_{1:N}-O_{\kappa,\eta,\varepsilon}(N^{1/3}).
$$
If the positive endpoint maximizes the width, this holds for every fixed $0<\varepsilon<1$. A single real velocity load on a single oscillator suffices in the regime $M=\Omega(N)$. The proof below uses an approximate travelling pulse for the **temporal** matrix. It requires neither a spatial high-rank example nor independent forcing of the two rotation modes.

### Uniform power bound

Write $P_t=G_{1:t}$, $P_0=1$, $d_j=P_{j-1}/(1-b_jz)$. On the circle, for $t\ge j$,
$$
 (A(z)^{-1})_{tj}=\frac{G_{j+1:t}(z)}{1-b_j z}
 =z^{-1}P_t(z)\overline{d_j(z)}.
$$
For $t<j$ the last expression has only negative Fourier exponents. Indeed $d_j/P_t$ is analytic in the disk. Hence the coefficient $C_k$ of $z^k$ in $A(z)^{-1}$, for $k\ge0$, has entries
$$
 (C_k)_{tj}=\int_{|z|=1} z^{-k-1}P_t(z)\overline{d_j(z)}\,d\mu(z)
$$
with normalized angular measure. The Gram matrix of the $P_t$ has entries bounded by $q^{|t-s|}$ by analytic averaging of the remaining product. Its norm is at most $\eta=(1+q)/(1-q)$. The $d_j$ are orthogonal with squared norms $1/(1-b_j^2)$. For $j<l$, $d_l\overline{d_j}$ has a factor $z$ times a disk-analytic function after cancelling $G_j$. By Cauchy–Schwarz,
$$
 \|R^k\|_2=\|C_k(I+DS)\|_2
 \le \sqrt{\eta}\,(1-q^2)^{-1/2}(1+q)=\eta .
$$
For $k\ge3\eta N$, the outer-circle bound on $A^{-1}$ at $u=1/(2\eta)$ also gives
$\|R^k\|_2\le C_\eta N \exp[-u(k-2\eta N)]$.
Consequently if $M\ge cN$, $E=\sum_{l\ge1}R^{lM}$ has uniformly bounded norm and truncating after a fixed $J>3\eta/c$ terms incurs exponentially small error. The weighted norm changes constants by at most $\sqrt\kappa$.

### A short pulse at an endpoint

Choose $a=+1$ or $-1$ for the maximizing endpoint, $\sigma_t=(1+ab_t)/(1-ab_t)$ and $C_t=\sum_{i\le t}\sigma_i$, with $C_0=0$. Then $C_N=D_{1:N}$. Fix a nonzero smooth real function $f$ supported inside $(1,2)$. For $k\ge0$ define
$$
 v^k_t=a^{t+k} f((C_t-k)/p),\qquad v^k_0=0.
$$
For large $p$ and $C_N\ge 2p$, $\|v^0\|_2$ is comparable to $\sqrt p$ because the coordinate increments are between $1/\eta$ and $\eta$. The residual of one temporal shift is
$$
 (I+DS)v^{k+1}-(D+S)v^k.
$$
In row $t$, after cancelling $a^{t+k+1}$, put $b=ab_t$, $\sigma=(1+b)/(1-b)$, $s=C_t-k$ and $F(s)=f(s/p)$. The residual equals
$$
 F(s-1)+b F(s-\sigma-1)-bF(s)-F(s-\sigma).
$$
Its coefficients on constants, linear and quadratic polynomials vanish exactly. Taylor's formula bounds its size by $C_{\eta,f}/p^3$ on at most $O_\eta(p)$ rows. As $\|(I+DS)^{-1}\|\le1/(1-q)$, the power bound and telescoping imply
$$
 \|R^k v^0-v^k\|_2/\|v^0\|_2 \le C_{\eta,f}\, k/p^3 .
$$
Suppose $cN\le M\le C_N-2p$, with $p=C N^{1/3}$. For large $N$ the translated pulses $v^{lM}$ have disjoint supports. The first translated pulse is wholly contained in the history. Its weighted squared norm relative to that of $v^0$ is at least
$$
 (1-o(1))\frac{\min_t(\tau_t/\sigma_t)}{\max_t(\tau_t/\sigma_t)}.
$$
Indeed summing with weights $\sigma_t$ is a Riemann approximation to $p\int f^2$ on both pulses. The quotient equals one at the positive endpoint and is at least $1/\kappa^2$ at the negative endpoint. Summing the errors up to $J$ yields
$$
 \frac{\|E v^0\|_N}{\|v^0\|_N}\ \ge\
 \begin{cases} 1,&a=+1,\\ 1/\kappa,&a=-1\end{cases}
 -O_{\eta,\kappa,c,f}(C^{-3})-o(1).
$$
Here the ratio notation uses the original weighted history norm on both sides.

### Realizing the pulse with a real input

Factor out the common nonzero $Q_0(\lambda)$ of a unit physical velocity load. Use the real scalar forcing
$$
 \tau_j c_j=(v^0_j-a v^0_{j-1})/K_j(a).
$$
At the ideal endpoint the normalized history equals $v^0$ exactly because $G_j(a)=a$. The forcing is supported on the first $O_\eta(p)$ rows with bounded $\ell^1$ norm by the total variation of $f$. Choose $\lambda$ strictly in the upper half-circle with $\lambda^M=-1$ and angular distance at most $2\pi/M$ from $a$. Even when $a=-1$ is a root, the adjacent root works for large $M$. This corresponds to a finite positive physical frequency. On the forcing interval each transfer product changes by $O_\eta(p/M)$ since the angular derivatives of the factors are bounded and the $G_j$ are unimodular. After this interval the exact endpoint history is zero, while the perturbed tail preserves its last magnitude. Thus the normalized history differs from $v^0$ by at most $O_{\eta,\kappa}(\sqrt{Np}/M)$ in relative weighted norm. This tends to zero and the bound on $\|E\|$ transfers it to the interpolated error.

The exact identity in Section 1 multiplies the last lower bound by $|1-\lambda^M|=2$. Choose $C$ sufficiently large for the target $\varepsilon$. This excludes $cN\le M\le D_{1:N}-2C N^{1/3}$. Section 4 already requires $M\ge cN$ for a sufficiently small fixed $c>0$ for an all-spectrum guarantee. The two arguments prove the claimed bound. The apparent alias is produced by a real force that nearly cancels its own excitation. An impulse-only timing test would miss this stronger obstruction.

## Small arithmetic controls

A direct binary64 check used halfsteps $(1,2,1.5,4,1.5,1,4,2,3,1,2,1)$, references $1,2,3$, degrees $3,6,11,13$ and $\lambda=\exp(0.14i)$. In that nested order the inputs were consecutive 12-vectors of standard normals from NumPy's default generator seeded with 20261213. The largest absolute Euclidean discrepancy between direct scalar Lagrange interpolation error and the temporal matrix identity was $1.31\times10^{-14}$ rounded up. The uniform 12-step, $M=9$ averaging matrix had scaled norm $0.5$ at $\delta=1/4$.

For a cancellation check use 96 pairs $(1,4)$, $M=201$, $p=0.45(D_{1:N}-M)$, and $f(s)=\sin^4(\pi(s-1))$ on $[1,2]$, zero elsewhere. Use Section 5's real forcing and modal phases $\pi/M$ and $\pi-2\pi/M$ at references $1.7$ and $2.35$, respectively. Direct roots-of-unity interpolation gave relative full-history errors $1.472$ and $1.044$ to three decimals. These values are observations only. No rounding guarantee is inferred from them.
