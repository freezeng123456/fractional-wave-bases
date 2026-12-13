# A nonuniform-step velocity rank bound

## Brief

For midpoint waves, how much common spatial rank is forced by varying fractional orders or schedules? Assume a fixed compact spectral interval, positive bounded half steps and arbitrary finite real SPD spectra. A first impulse suffices. A discrete Wronskian gives exact real orthogonality after a bounded filter of the velocities. On $q$ equal log-spectral shells, the rank is at least the integrated maximum phase derivative divided by $\pi$, less $O(N/q^2+q\log(2N)+qN\varepsilon^2)$ for $1\le q\le N$. This proves the leading lower bound at every $\varepsilon_N\to0$. Four nonuniform steps already force six directions at tolerance $1/15$ on a deliberately broad spectrum, verified with rationals. The lower bound concerns spatial rank in exact arithmetic. At every exponential accuracy rate the leading rank can be strictly larger. For all orders there is also a logarithmic floor from the first time step. The next test is whether a common basis reaches this count for arbitrary histories with controlled synthesis error.

## Contract

Use the [earlier midpoint equations](../../cycle82/skeptic/RANK.md) with $x=\frac12\log\lambda\in[a,b]$, $L=b-a>0$, $\omega=e^{\alpha x}$, $t=\omega^2$. Let $\mathcal P_N$ be any compact set of pairs $(\alpha,(h_j)_{1:N})$ with $0\le\alpha\le1$, $0<h_-\le h_j\le h_+$. In particular it can contain all orders for one arbitrary nonuniform schedule. Write
$$
 P(x)=\sum_j 2\arctan(h_j e^{\alpha x}),\quad
 F(x)=\max_{\mathcal P_N} P'(x),\quad V=\frac1\pi\int_a^b F(x)\,dx.
$$
Let $r_N$ be the supremum over finite SPD spectra and single sources of the minimum dimension of a fixed spatial velocity subspace satisfying the relative time-weighted full-energy contract for this family at tolerance $\varepsilon$. It suffices to require the last prefix for the first impulse, with arbitrary displacement outputs. The subspace can depend on the spectrum, source and query family. Coefficients can be nonlinear and see the whole history. No claim applies to bases enriched per query.

## One phase node gives an exact velocity test

Take a diagonal matrix, unit entries in the source, and divide the fields from the first impulse by $2h_1$. For each query $v_j+i\sqrt t\,u_j=\exp(iP_j)/(1+ih_1\sqrt t)$, where $P_j$ is the phase through step $j$. Put $D(t)=1+h_1^2 t$, $A(t)=\sum_j h_j/(1+h_j^2t)$. For two time vectors define
$$
 [g,k]=\frac{h_1}2(g_1 k_1+g_N k_N)
 +\sum_{j=2}^N h_j \frac{g_j+g_{j-1}}2\frac{k_j+k_{j-1}}2 .
$$
The two endpoint weights both use the first half step. This is a positive inner product. By convexity,
$[g,g]\le \beta^2\sum_j h_j g_j^2$ with $\beta^2=\max_j(h_j+h_{j+1})/(2h_j)$ and $h_{N+1}=h_1$.

Fix a positive node $s=e^{2\alpha y}$ with $P(y)=\ell\pi$ and $\sigma=(-1)^\ell$, $\alpha>0$. Then
$$
 [v(t),v(s)]=\frac{\sigma\sqrt t\sin P(x)}{2D(s)(t-s)},\qquad
 d(s)=[v(s),v(s)]=\frac{A(s)}{2D(s)}.
$$
Indeed set $p_j(t)=t u_j(t)$, $w_j=(v_j+v_{j-1})/2$, and $W_j=p_j(t)v_j(s)-v_j(t)p_j(s)$. The homogeneous midpoint equations give
$W_j-W_{j-1}=2h_j(t-s)w_j(t)w_j(s)$ for $j\ge2$ by the exact product rule for differences. Initially $W_1=h_1(t-s)v_1(t)v_1(s)$. At the endpoint $p_N(t)+h_1 t v_N(t)=\sqrt t\sin P(x)$ and $v_N(s)=\sigma/D(s)$. Hence $2(t-s)[v(t),v(s)]=W_N+h_1(t-s)v_N(t)v_N(s)=\sqrt t\sin P(x)v_N(s)$. The diagonal follows by continuity since $dP/dt=A(t)/\sqrt t$.

Thus the matched rows divided by $\sqrt{d(s)}$ are orthonormal in this inner product. Their normalized evaluation kernel is
$$
 K(x,y)=\frac{[v(t),v(s)]}{d(s)}
 =\frac{\sigma\alpha\sin P(x)}{P'(y)\sinh(\alpha(x-y))},\qquad K(y,y)=1 .
$$
It vanishes on every other phase node of that query. Since $P'=\sum_j\alpha\operatorname{sech}(\log h_j+\alpha x)$, $|(\log P')'|\le\alpha$. Therefore
$$
 |K(x,y)|\le\min\left(2,\frac1{P'(y)|x-y|}\right)
$$
by $|\sin P(x)|\le|P(x)-P(y)|\le P'(y)(e^{\alpha|x-y|}-1)/\alpha$.

## Finite rank certificate

Choose disjoint intervals and one query per interval. Take all its interior phase nodes, allowing one owner for a shared endpoint. Sort the $m$ nodes as $x_i$ and set $\lambda_i=e^{2x_i}$. Each column $k$ of $C$ evaluates $K(x_i,x_k)$ **using the query of node $k$ on both arguments**. For interval $s$ put $T_s=\sum h_j$, $H_s=\sum_{i=1}^m 1/D_s(e^{2\alpha_s x_i})$ and let $d_{s,*}$ be the smallest matched diagonal there. Skip empty intervals. Define
$$
 E=\|C-I_m\|_F,\qquad
 B^2=\sum_s\beta_s^2 T_s H_s/d_{s,*}.
$$
Then
$$
 \boxed{r_N\ge m-(E+\varepsilon B)^2.}
$$
Indeed, within each query right-multiply approximate velocity rows by the matched linear tests. The resulting concatenated matrix $\widehat C$ has rank at most the spatial rank. Per query, the velocity error squared summed with weights $h_j$ is at most $\varepsilon^2 T_s H_s$ by the full exact energy. Bessel's inequality and the filter bound give $\|\widehat C-C\|_F\le\varepsilon B$. Restrict $I_m-\widehat C$ to the right kernel for the result. The stronger test $\sum_{j>r_N}\sigma_j(C)^2\le\varepsilon^2 B^2$ also follows by best rank approximation, singular values in decreasing order.

## No trimming, even when the number of queries grows

Take $q$ equal shells of width $\delta=L/q$ and choose a maximizing query at each midpoint. Use half-open shells, including $a$ and excluding $b$. If every order is zero, $V=0$ is trivial. Otherwise all chosen orders are positive.
For each $f=P'$ one has $|f'|\le N/2$, $|f''|\le N$ by differentiation. Both $g=f+Nx^2/2$ and $G=F+Nx^2/2$ are convex. The center tangent of the active $g$ supports $G$ there. Its integrated gap to $G$ on $[l,r]$ is at most $\delta^2(G'_-(r)-G'_+(l))/8$, by bounding each half with the one-sided endpoint slope. Summing and counting phase nodes,
$$
 V-q-\frac{N(1+L)\delta^2}{8\pi}\le m\le V+q .
$$

Here is one explicit leakage bound. Let $M=\max F>0$, $\mu=\min F$. The log-Lipschitz property gives $M/\mu\le e^L$, and the assigned derivative at a node is at least $e^{-\delta}\mu$. For a pair of sorted indices separated by $k\ge2$, the interval of length $d$ between them intersects at most $2+d/\delta$ shells. Summing phase counts gives $k+1\le Md/\pi+2+d/\delta$. Thus a cross-shell entry is bounded by $J/(k-1)$, where
$$
 J=\frac{e^\delta}{\mu}(M/\pi+1/\delta).
$$
For each $k$ there are at most $2k(q-1)$ ordered cross-shell pairs, by counting each boundary they straddle. Hence
$$
 E^2\le 2(q-1)\left[4+J^2\sum_{k=2}^{m-1}\frac{k}{(k-1)^2}\right].
$$
The bound needs no minimum intershell gap. Also $B^2\le(1+h_+/h_-)D_*^2 qm$ for $D_*=1+h_+^2\exp(2\max(b,0))$, using $d_{s,*}\ge T_s/(2D_*^2)$.

If $q\le M$, $J$ is uniformly bounded in $N,q$ and $m=O(N)$. If $q>M$, the trivial rank lower bound zero loses at most $V\le Lq/\pi$. Combining gives, uniformly for $1\le q\le N$,
$$
 r_N\ge V-O\left(N/q^2+q\log(2N)+qN\varepsilon^2\right).
$$
Taking $q$ of order $(\log(2N)/N+\varepsilon_N^2)^{-1/3}$ proves $r_N\ge V-o(N)$ for every $\varepsilon_N\to0$. This includes joint suprema over schedules and orders.

## Multiple loads, including nearly dependent columns

For $p$ sources take $A=I_p\otimes\operatorname{diag}(\lambda_i)$ and load matrix $(I_p\otimes\mathbf 1_m)T$ for any invertible $p\times p$ matrix $T$, arbitrarily ill conditioned. Use directions $T^{-1}e_j$, normalizing and undoing their scalar amplitudes if needed. The target becomes $I_p\otimes C$ and both squared Frobenius budgets multiply by $p$. Thus $r_N\ge p[m-(E+\varepsilon B)^2]$ for the corresponding worst-case common dimension. The same scaling applies to the extrapolation argument below.

For the six-direction check below each query has only one matched column. If every direction is supported, orthogonal projection of the true velocity into the proposed common space has no larger velocity error than any admissible output, so we may take approximations linear in the inputs. The residual in each matched column block, acting on $u$ with physical source $(I_p\otimes\mathbf 1_m)u$, has operator norm bounded by that query's contribution to $\varepsilon B$ before summing squares. Horizontal concatenation costs the square root of the sum of squared bounds by Cauchy–Schwarz. Hence $\|\widehat C-I_p\otimes C\|_2\le\varepsilon B$ and $\|I_p\otimes(C-I_m)\|_2\le E$. The exact test $E+\varepsilon B<1$ forces rank $6p$ uniformly in $p$.

## A necessary tolerance restriction for sharpness

[The general proof](ACCURACY.md) treats arbitrary schedules, with a separate logarithmic rank floor from first-step data. The following short polynomial example gives explicit constants.

For a universal equality $r_N=V+o(N)$, the restriction $\log(1/\varepsilon_N)=o(N)$ is necessary. Fix $h_j=1$, all orders, $\lambda\in[5/3,7]$ and any $c>0$. Since $b=(\log 7)/2<1$, $\alpha\operatorname{sech}(\alpha x)$ is increasing in $\alpha$ here. Thus $\alpha=1$ realizes the whole envelope. For this query write
$$
 y=\cos\theta=(1-\lambda)/(1+\lambda)\in[-3/4,-1/4],\qquad
 v_j(y)=(T_{j-1}(y)+T_j(y))/2 .
$$
Consequently $V=N(\arccos(-3/4)-\arccos(-1/4))/\pi$.

Take $N+1$ real modes such that $z=4y+2$ runs through the roots of $T_{N+1}$. If $\varepsilon_N\le e^{-cN}$, fix any $0<\delta<1/4$ with $\rho=\operatorname{arcosh}(1+4\delta)<c$. Extrapolate the exact and approximate velocity tables in $z$ by degree-$N$ Chebyshev interpolation to the nodes
$$
 y=\cos(\ell\pi/N)\in[-3/4-\delta,-1/4+\delta].
$$
These are test functionals on the original rows. They require no additional physical spectrum or accuracy outside the initial interval. The exact extrapolation reproduces $v_j$ by its degree, and the approximate extrapolation cannot increase rank. The original error has Frobenius norm at most $\varepsilon_N\sqrt{N(N+1)}$, so each vector Chebyshev coefficient error has norm at most $2\varepsilon_N\sqrt N$ by the cosine formula and Cauchy–Schwarz. At the extrapolated nodes $|T_j(z)|\le e^{N\rho}$. The resulting Frobenius error over at most $N$ rows is at most $2N(N+1)\varepsilon_N e^{N\rho}=o(1)$.

At these phase nodes the exact rows are orthogonal by the half-integer cosine identity, with norms $\sqrt{N(1+y)/4}\ge\sqrt{N(1/4-\delta)/4}$. Thus for large $N$ the extrapolated table must have full row rank. The phase interval grows by at least $2\delta$ since $|(\arccos y)'|\ge1$. Therefore
$$
 \boxed{r_N\ge V+2\delta N/\pi-1.}
$$
The argument applies on any subsequence with that accuracy. It uses a fixed short interval and the first impulse alone.

## Exact check and scope

Run `work/venv/bin/python -B work/cycle83/rank/check.py` from the workspace root. [The checker](check.py) independently propagates the original real midpoint equations with rational arithmetic. [Results](check.log) include 120 kernel checks and two tests of $N=4$ with half steps $(1/128,1/192,1/128,1/192)$ or $(1/192,1/128,1/128,1/192)$. With $i\in\{1,2,3,4,6,12\}$ take $\lambda_i=2^{12i}$ and $\alpha_i=1/i$. The matched squared frequencies are $2^{12}$. Exact comparisons give $E^2<4/25$, $B^2<81$, hence rank at least six at tolerance $1/15$. The large spectral span is deliberate. This is a theorem check, with no held data or runtime inference.

The additions relative to the earlier uniform argument are the bounded real endpoint filter, the quantitative cross-shell count, the integrated maximum over arbitrary query sets, and the exponential-accuracy obstruction. The Wronskian and convex tangent inequalities are elementary. Literature priority is unassessed.
