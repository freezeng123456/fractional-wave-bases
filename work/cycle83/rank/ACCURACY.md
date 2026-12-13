# How accuracy changes the common rank

Use the [same real midpoint contract and notation](RANK.md). In particular $0<a<b$, $h_j\in[h_-,h_+]$ with fixed positive bounds, and the supremum defining $r_N$ allows any finite real SPD spectrum. Both obstructions below use only one source. All constants can depend on this fixed compact domain.

## At any exponential rate the leading phase count can be too small

Assume $\min_{x\in[a,b]}F(x)\ge c_0 N$ with $c_0>0$, as happens whenever the family contains order one. For every $c>0$ there is a $\gamma>0$ such that
$$
 \varepsilon_N\le e^{-cN}\quad\Longrightarrow\quad r_N\ge V+\gamma N
$$
for all sufficiently large $N$. This statement is uniform over the schedules. Only the final prefix for a first impulse is needed.

Write $m_0=(a+b)/2$, $L=b-a$ and $z=2(x-m_0)/L$. Fix a Bernstein ellipse parameter $e^\rho>1$ small enough that $|\Im x|\le\pi/6$ throughout, i.e. $(L/2)\sinh\rho\le\pi/6$. Each normalized impulse velocity is analytic there, as the half sum of the two continuations
$$
 \frac1{1\mp i h_1 \omega}\prod_{k=2}^j\frac{1\pm i h_k\omega}{1\mp i h_k\omega},\qquad
 \omega=e^{\alpha x}.
$$
Indeed $|\arg\omega|\le\pi/6$, so the first factor has modulus at most $\sqrt2$ and each succeeding ratio at most $\sqrt3$ by squaring. Thus $|v_j|\le2^N$.

Choose $M>\max(1,2\log(2)/\rho)$ and $0<\tau<\min(\rho/2,c/(2M))$ with $\delta=(L/2)(\cosh\tau-1)<a$. Take $K=\lceil MN\rceil$ spatial modes at the roots of $T_K(z)$. Put $I_+=[a-\delta,b+\delta]$. On $I_+$ choose the $m=O(N)$ matched spatial nodes of the [lower bound](RANK.md), with $q$ of order $(N/\log(2N))^{1/3}$. Extrapolate **all** approximate impulse tables in $z$ to those nodes by **the same** $m\times K$ Chebyshev interpolation matrix. This multiplication preserves the common spatial rank upper bound. The enlarged interval is only a device for testing those outputs.

For an exact velocity component the extrapolation error on $I_+$ is $O(2^N e^{-K(\rho-\tau)})$. Indeed coefficients of degree $j$ are bounded by $2^{N+1}e^{-j\rho}$ by the Laurent formula. Root-grid interpolation aliases each $T_j$ to a signed lower degree or zero, and both terms have size at most $e^{j\tau}$ on $I_+$. Sum the tail from $K$ onward. For each query the original velocity error has unweighted Frobenius norm at most $\sqrt{h_+/h_-}\,\varepsilon_N\sqrt{KN}$. Each interpolated error coefficient vector thus has norm at most $2\sqrt{h_+/h_-}\,\varepsilon_N\sqrt N$ by the cosine formula. The total Frobenius error on $I_+$ per query is bounded by
$$
 O\left(\sqrt{mN}\,2^N e^{-K(\rho-\tau)}
 + K\sqrt{mN}\,\varepsilon_N e^{K\tau}\right).
$$
It is exponentially small, uniformly in the query. Since the exact normalized energy for each mode on $I_+$ is bounded below by a positive constant at each step, these velocity errors meet the hypotheses of the matched-test argument there. That argument uses no displacement accuracy. Consequently
$$
 r_N\ge\frac1\pi\int_{I_+} F(x)\,dx-o(N)
 \ge V+2\delta e^{-\delta} c_0N/\pi-o(N)
$$
using log-Lipschitz continuity. This proves necessity of $\log(1/\varepsilon_N)=o(N)$ for universal equality with $V+o(N)$ when $\varepsilon_N\to0$.

## A logarithmic floor from the first step alone

If all orders $\alpha\in[0,1]$ are supported for even one fixed schedule, then there is a constant $C>0$ independent of $N$ such that for every integer $m\ge2$,
$$
 \varepsilon\le e^{-Cm}\quad\Longrightarrow\quad r_N\ge m.
$$
Here use the first prefix. Thus $r_N/N\to\infty$ for $\log(1/\varepsilon_N)/N\to\infty$. The proof needs only $O(m)$ orders and $m$ modes. With the last prefix alone one can replace $\varepsilon$ by $\sqrt{Nh_+/h_-}\,\varepsilon$ throughout.

**Many usable Taylor coefficients.** The normalized first velocity is $G_h(\alpha x)=1/(1+h^2 e^{2\alpha x})$, $h=h_1$. Write $G_h(z)=\sum a_k z^k$ near zero. Put $w=-\log h$, $p=w+i\pi/2=r e^{i\theta}$ and $R=\sqrt{w^2+\pi^2}$. The only poles inside $|z|=R$ are $p,\bar p$, both with residue $-1/2$. The residue formula gives
$$
 a_k=r^{-k-1}\cos((k+1)\theta)+O(R^{-k}).
$$
The constant is uniform since the circles over the compact $h$ range avoid all poles. Also $\sup_h r/R<1$ and $s=\min_h\sin\theta>0$. Among two consecutive cosines in this formula one has modulus at least $s/2$ by the sine subtraction identity. For a fixed sufficiently large $k_0$, each pair $k_0+2j,k_0+2j+1$ thus has an index $k$ with $|a_k|\ge(s/4)r^{-k-1}$. Use one such index from each of the first $m$ pairs in increasing order $k_1,\ldots,k_m$.

**A well-controlled coefficient matrix.** Let $D=\log(b/a)$ and $x_i=a\exp(D(i-1)/(m-1))$, $1\le i\le m$. The matrix of selected coefficients in the variable $\alpha$ is
$$
 A_{ij}=a_{k_j}x_i^{k_j}=z_j^{i-1}a_{k_j}a^{k_j},
 \qquad z_j=\exp(Dk_j/(m-1)).
$$
The column factors have modulus at least $e^{-C_0m}$ for some fixed $C_0$. The nodes $z_j$ are bounded by $Z=\exp(D(k_0+3))$ and separated by at least $D/(m-1)$. The $j$th row of the inverse Vandermonde consists of the coefficients of the Lagrange polynomial for $z_j$. Its absolute sum is bounded by
$$
 \frac{(1+Z)^{m-1}(m-1)^{m-1}}{D^{m-1}(j-1)!(m-j)!}
 \le\left(\frac{2e(1+Z)}{D}\right)^{m-1}.
$$
Hence $\|A^{-1}\|_\infty\le e^{C_1m}$ in the induced row-sum norm.

**Extracting the coefficients stably enough for the lower bound.** Choose fixed $0<d<1$ with $4db<1$. For $|\alpha|\le4d$ the response $G_h(\alpha x_i)$ is analytic and uniformly bounded by some $M_0$. Interpolate each spatial row at $K$ equally spaced real orders in $[0,d]$, including both endpoints. On $|\alpha|=d$ the exact interpolation error is bounded by $(4M_0/3)(2/3)^K$ from the Cauchy interpolation formula on $|\alpha|=4d$, since every node factor is at most $2d$ in the numerator and at least $3d$ on that contour. The sum of the absolute Lagrange weights on $|\alpha|=d$ is at most
$$
 \sum_{j=0}^{K-1}\frac{(2(K-1))^{K-1}}{j!(K-1-j)!}
 \le (4e)^{K-1}.
$$
Each sample error is at most $\varepsilon\sqrt m$ by the first-prefix contract. Interpolating the approximate columns and extracting the indicated coefficients by Cauchy's formula produces a matrix $\widehat A$ in the common spatial space, with each entry error bounded by
$$
 d^{-(k_0+2m)}\left[\frac{4M_0}{3}(2/3)^K
 +\varepsilon\sqrt m\,(4e)^{K-1}\right].
$$
Take $K=\lceil C_2m\rceil$ with $C_2$ sufficiently large, then $C$ sufficiently large in $\varepsilon\le e^{-Cm}$. Each term including the prefactor is at most $e^{-(C_1+2)m}$. Thus $\|A^{-1}\|_\infty\|\widehat A-A\|_\infty<1$, and the approximate matrix must have rank $m$. Complex contour evaluations only bound real interpolation coefficients. They do not require complex queries.

**Arbitrarily ill-conditioned blocks.** Use the [replicated load construction](RANK.md) with $p$ directions. Orthogonal projection into the common velocity space minimizes error and depends linearly on the effective source parameter $u$. The sample error in each spatial position is now a $p\times p$ operator of norm at most $\varepsilon\sqrt m$. The same interpolation and Cauchy bounds hold in this operator norm. The exact coefficient matrix becomes $A\otimes I_p$ up to permutation. In the norm $\max_i\|u_i\|_2$ on $m$ blocks, its inverse norm is at most $\|A^{-1}\|_\infty$, and the error norm is at most $m$ times the individual operator error. Hence the same threshold forces rank $pm$, independently of $p$ and the source conditioning.

These are exact-arithmetic rank obstructions. The tests deliberately amplify errors exponentially. They provide no floating-point solver or favorable constants for practical tolerances.

## Matching order for arbitrary accuracies

A simple upper bound closes the order of growth outside the [sharp subexponential regime](../fourier/UPPER.md). Use the physical spectral interval and $\rho$ above. Each integrated unit impulse at any step has velocity and displacement bounded in the ellipse by $C_\rho 2^N$, where
$$
 C_\rho=\max\{1,\exp((L/2)\cosh\rho-m_0)\}.
$$
The same product formula starts at the impulse step, with the difference of the two continuations divided by $2i\omega$ for displacement. Interpolating in $z$ at $K$ Chebyshev roots bounds each physical impulse error on the real interval by $E=4 C_\rho 2^N e^{-K\rho}/(1-e^{-\rho})$. This uses the previous aliasing estimate at $\tau=0$. Both fields lie in one space spanned by $K$ Lagrange functions of $\tfrac12\log A$ applied to each source.

For each physical eigenmode let $X_j$ denote the true energy norm of the pair and $y_j$ the combined integrated forcing at that step. The unitary homogeneous propagation gives $|y_j|\le\sqrt{1+h_+^2 e^{2b}}(X_j+X_{j-1})$. The interpolated error in energy at step $n$ is at most $E\sqrt{1+e^{2b}}\sum_{j\le n}|y_j|$. The unweighted summation norm is at most $N$, the adjacent sum norm at most two, and passage to weighted norms costs at most $\sqrt{h_+/h_-}$. Squaring and summing across physical modes gives relative error at most $C_f NE$ on every prefix and for every combination of loads, where $C_f=2\sqrt{(h_+/h_-)(1+e^{2b})(1+h_+^2e^{2b})}$. Thus take
$$
 K=\left\lceil\frac{N\log2+\log(4C_f C_\rho N/(\varepsilon(1-e^{-\rho})))}\rho\right\rceil .
$$
This is an existence bound for rank. Evaluating the spatial matrix functions has a separate cost. Together with the first-step and phase obstructions this gives **worst-case common dimension $\Theta(p(N+\log(1/\varepsilon_N)))$** for $p$ loads, all orders, fixed compact bounds and $\varepsilon_N\to0$.
