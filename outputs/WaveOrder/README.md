# How many spatial vectors do varying-order waves require?

For a fixed positive spectral band and bounded positive halfsteps, the worst-case leading dimension is the integral of the **pointwise maximum** phase speed. Different orders can set this speed in different parts of the band. A common denominator restricted to negative real poles pays a strictly larger leading cost. Conjugate pairs can close that gap in exact arithmetic. The penalty depends strongly on the spectral band and step distribution.

## Model and theorem

Use the zero-start midpoint discretization of $u'=v,\ v'=-A^\alpha u+B c$ over $N$ steps of lengths $2h_j$. For each query fix one $\alpha\in[0,1]$ and any real or complex forcing history. Require relative error at most $\varepsilon$ on each prefix in the norm
$$
 \|(u,v)\|_k^2=\sum_{j\le k}2h_j(\|A^{\alpha/2}u_j\|^2+\|v_j\|^2).
$$
The same spatial subspace must contain all approximate states of both fields for every query. Take the worst case over finite real SPD matrices with spectrum in $[L,H]$, $1<L<H<\infty$, and $p$ sources. The space may depend on the matrix, sources and family. Coefficients may depend on all data. Fix $0<h_-\le h_j\le h_+$ independently of $N$. Use natural logarithms and set
$$
 x=\tfrac12\log\lambda,\qquad \Phi(x)=\sum_j2\arctan(h_j e^{\alpha x}),\qquad
 V=\frac1\pi\int_{\log(L)/2}^{\log(H)/2}\max_{\rm queries}
 \sum_j\alpha\,\operatorname{sech}(\log h_j+\alpha x)\,dx.
$$
With all orders and a known schedule, as $N\to\infty,\ \varepsilon_N\to0$ the minimum worst-case rank obeys
$$
 r_N=\Theta\big(p(N+\log(1/\varepsilon_N))\big),\qquad
 \boxed{r_N/(pV)\to1\quad\Longleftrightarrow\quad \log(1/\varepsilon_N)=o(N).}
$$
No assumption on the conditioning of the source matrix is needed for this exact-arithmetic statement. Finite rank at a fixed tolerance, fixed matrix dimension, a fixed final time with shrinking steps, and a basis allowed to change with the query are separate problems. In particular $V$ alone is not a finite-tolerance acceptance rule.

### How the two bounds meet

1. [Velocity lower bound](../../work/cycle83/rank/RANK.md). One integrated first-step impulse gives $v_j+i\omega u_j=e^{i\Phi_j}/(1+i h_1\omega)$ with $\omega=e^{\alpha x}$. Apply the real bilinear form
$$
 [v,w]=\tfrac{h_1}2(v_1 w_1+v_N w_N)+
 \tfrac14\sum_{j=2}^N h_j(v_j+v_{j-1})(w_j+w_{j-1}).
$$
   A discrete Wronskian gives orthogonal time rows at the phase nodes $\Phi(y)=\ell\pi$. The ratio $[v(x),v(y)]/[v(y),v(y)]$ equals $(-1)^\ell\alpha\sin\Phi(x)/[\Phi'(y)\sinh(\alpha(x-y))]$ by continuity at the diagonal. Use $q$ equal shells in $x$, choosing a maximizing query at each midpoint. The phase count misses at most $O(q+N/q^2)$ nodes by convexity after adding $Nx^2/2$ to the speed. The squared cross-shell leakage is $O(q\log(2N))$. Applying the matched linear tests to the approximate velocity matrix gives
$$
 r_N/p\ \ge\ V-O(N/q^2+q\log(2N)+qN\varepsilon_N^2).
$$
   Optimize $q$ at order $(\log(2N)/N+\varepsilon_N^2)^{-1/3}$. Independent copies of the diagonal witness and an arbitrary invertible mixing of source columns enforce the factor $p$. A [rational test](../../work/cycle83/rank/check.log) already forces six directions per source with four nonuniform steps on a very broad spectrum at $\varepsilon=1/15$.

2. [Warped Fourier upper bound](../../work/cycle83/fourier/UPPER.md). Smooth the maximum speed with a positive rational kernel, integrate the resulting majorant and sample uniformly in this new coordinate. A Gaussian window and a contour whose height decreases near the two spectral endpoints give
$$
 r_N/p\ \le\ V+O\big(N^{1/3}\log^{2/3}(N/\varepsilon_N)\big)
$$
   when $\log(1/\varepsilon_N)=o(N)$. The same real cardinal columns serve both physical fields. The proof first controls each integrated impulse. Applying the unitary step identity to the **combined modal force** gives a relative bound on every prefix, including exact zero histories. The construction uses $O(N)$ spatial actions and $O(nN\log(N/\varepsilon_N)\log(2N))$ additional accumulation work per load for $n$ spatial unknowns, apart from building the scalar grid. The constants are large. In the [development example](../../work/cycle83/fourier/fast.log) with 128 steps the construction took 15,334 actions. The [cancellation test](../../work/cycle83/fourier/check.log) shows why a direct binary64 evaluation can fail.

3. [Accuracy obstruction](../../work/cycle83/rank/ACCURACY.md). At $\varepsilon_N\le e^{-cN}$, extrapolation from a common Chebyshev grid transfers any candidate table to a slightly wider interval without increasing its rank. There the lower bound exceeds $pV$ by at least $\gamma(c)pN$. At still higher precision, the nearest pair of poles of the first-step velocity as a function of $\alpha x$ supplies enough nonvanishing Taylor coefficients to force rank $\Omega(p\log(1/\varepsilon_N))$. A geometric spatial grid gives a Vandermonde conditioning estimate. Ordinary polynomial interpolation supplies the matching order upper bound.

An [independent review](../../work/cycle83/critic/EFFECTIVE.md) extends the sharp leading result to compact joint families of orders and schedules. Replace $N$ in the accuracy criterion by $N\max\alpha$ when this effective length tends to infinity. The key estimate propagates the difference between the complex continuation and the target history. The forcing of that difference contains a factor $\alpha$, important for small orders. The all-accuracy logarithmic lower bound above uses all orders.

## Cost of insisting on negative real poles

For one source consider only outputs $R(A)b$ with numerator degree at most $k$ and a common denominator with $k$ nonpositive real poles, allowing polynomial slots. The poles may be chosen after seeing $A,b$. Set $\lambda=L+(H-L)\sin^2(y/2)$, $P=\sqrt{H/L}$, $F(y)=N^{-1}\max_\alpha\partial_y\Phi$, and
$$
 K_s(y)=\frac{s}{\cos^2(y/2)+s^2\sin^2(y/2)},\qquad
 Q=\min_{\mu\ge0}\left\{\mu([1,P])\ \bigg|\ \int_1^P K_s(y)\,d\mu(s)\ge F(y)\quad (0\le y\le\pi)\right\}.
$$
Here $s=\sqrt{(H+d)/(L+d)}$ represents the pole $-d$. In the subexponential regime the minimum worst-case degree is $NQ+o(N)$, with one free source column. The [proof](../../work/cycle83/poles/POLES.md) uses a finite diagonal sequence. Choose $C>\sup_N Q$ first, then sample the full angle circle at more than $\max(4CP,P)N$ uniformly spaced points with fixed slack. The Blaschke product of the chosen poles turns each rational output into a disk-analytic function. On any interval of missing phase speed a localized test detects a negative frequency in a late impulse response. The exterior analytic bound excludes hidden high-frequency sampling aliases uniformly over pole choices. Quantiles of a covering measure and rational cosine interpolation give the matching upper bound.

Every allowed kernel decreases with $y$, while $F$ vanishes at zero and is positive inside. Thus $Q>V/N$, with an explicit gap in the proof. If $h_{\max}\sqrt H\le1$, a **single repeated shift** uniquely attains the optimum. Its scale is $\cot(y_*/2)$ at the maximizer of $F(y)\sin y$. Conjugate disk zeros instead give translated Poisson kernels. For each fixed excess $\eta>0$ a finite menu of conjugate pairs achieves degree at most $V+\eta N$ for sufficiently large $N$. Their individual substitution costs and floating-point errors still matter.

### Numerical enclosures of the leading constants

| Spectral interval | Halfsteps | $V/N$ | $Q$ | Real-pole excess |
|---|---|---|---|---|
| $[512,2048]$ | $1/64$ | 0.17547965… | 0.26954980… | 53.61% |
| $[338,1196]$ | $1/52$ | 0.15727950… | $8/33$ | 54.14% |
| $[17,2^{28}]$ | 96 logarithmically spaced from .0006 to .03 | [1.178012,1.178028] | [1.223331,1.223416] | 3.84–3.86% |
| $[17,2^{28}]$ | $1/64$ | [1.611421,1.611439] | [1.692891,1.693142] | 5.05–5.08% |

The constants describe repeating these step distributions as $N$ grows. The first two use [exact rational checks](../../work/cycle83/poles/check.log). The broad interval differs from C82's extended interpolation interval. [The code](leading83.py) proposes primal and dual witnesses by a sampled linear program. With $z=\log\tan(y/2)$ its kernel becomes $\operatorname{sech}(z+\log s)$ after multiplying by $\sin y$. The order maximization becomes a running maximum of $u\,\operatorname{mean}_j\operatorname{sech}(\log h_j+u)$ over $1\le u\le x$, divided by $x$. The [independent Arb verification](../../work/cycle83/polecritic/REVIEW.md) bounds the continuous order, angle, integral and pole constraints using logarithmic curvature and explicit tails. It verifies [all four witnesses](results/leading.jsonl) on finer grids without trusting the LP, BLAS or the fast numerical guard. Its [log](../../work/cycle83/polecritic/replay.log) binds this conclusion to the corrected file. A small earlier discrepancy in a rounded witness cost is preserved in [the original results](results/initial/). A new schedule requires another verification.

## Related work and boundary of the claim

[Zhou and coauthors' ParaDiag survey](https://arxiv.org/abs/2005.09158) motivates resolving wave histories through independent spatial problems. [Danczul, Hofreither and Schöberl](https://arxiv.org/abs/2103.13068) give a uniform rational Krylov framework and computable indicators for fractional diffusion. [Druskin et al.](https://arxiv.org/abs/1711.00942) exploit phase information for wave compression. Rational Gauss–Chebyshev rules with [complex prescribed poles](https://www.sciencedirect.com/science/article/abs/pii/S0965997808001932) and [Hardy-space lower bounds for finite Blaschke products](https://arxiv.org/abs/2603.16295) provide close mathematical context. The question here is worst-case spatial rank across fractional orders, simultaneous forcing histories and relative energy prefixes, including adaptive common real denominators. The targeted search does not establish priority.

The [checked fractional wave solver](../FracWave/TRANSFER.md) remains the finite numerical baseline. Counts of recurring basis vectors alone give neither a certified solver nor evidence of parallel speedup.
