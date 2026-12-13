# ParaDiag controls for the variable-step wave

## Working brief

Can a fixed number of periodic iterations meet [the cycle 77 relative prefix contract](../../cycle77/wave/WAVE.md)? A tiny first load and a unit last load rule this out. A causal approximation can use exactly the same shifted factors. Apply the terminal error multiplier separately to every node, implemented by scalar filters and a stored table for fixed source columns. Three substitutions per frequency passed a common exact residual check at Courant numbers 178 and 2851 on four small histories. Two substitutions missed the tolerance on the stiff alternating history. A conjugate pair of imaginary feedback parameters eliminates a genuine defective-eigenvalue mechanism, at the cost of more factors.

Use the three-substitution method as a checked comparator. The prefix result in exact arithmetic is uniform. The floating-point check covers one submitted history and charges a sparse pass. The next decisive test is a matched-accuracy, memory-limited crossover including table construction, per-query checking and fallback. These are small transfer diagnostics. No speed or priority claim.

## Baselines and obstruction

[Gander and Wu, equation 1.2](https://unige.ch/~gander/Preprints/manuscript_nm.pdf#page=1) give the periodic iteration. See also the [ParaDiag overview with Zhou](https://arxiv.org/abs/2005.09158), [Wu, Zhou and Zhou on convergence](https://arxiv.org/abs/2102.04646), and [Kressner, Massei and Zhu on interpolation](https://doi.org/10.1007/s00211-023-01372-w). The local Wave2D controls use equal steps, terminal-only updates and conjugate symmetry. Keep those optimizations and the actual nonuniform midpoint equations. A single time FFT at a mean step would change the comparison. The residue adaptations below are local implementations.

Let $J=[0,I;-A,0]$ in block notation, $E=[0;B]$, $g_j(z)=(1+h_j z)/(1-h_j z)$, $Q_j=\prod_{l\le j}g_l$, $Q=Q_N$. Start $F_0=0$ and compute the vector of scalar responses
$$
F_j(z)=g_j(z)F_{j-1}(z)+2h_jc_j/(1-h_j z).
$$
Write $X_j(z)=E F_j(z)$. Evaluating this vector rational function at $J$ means applying each scalar filter to its column of $E$, then summing. The exact physical answer is $x_j=X_j(J)$. Each $Q_j(J)$ is unitary in nodal energy for SPD $A$.

With $0<\alpha<1$, $R=(1-\alpha Q)^{-1}$ and $H=1-R$, initialize the terminal guess $b=0$. Each stationary sweep enforces $x_0^{new}=\alpha(x_N^{new}-b)$. It computes
$$
X_j(z)+\alpha Q_j(z)R(z)(X_N(z)-b).
$$
Use only $j=N$ until the last sweep. After $k$ sweeps the error is $-Q_j(J)Q(J)^{-1}H(J)^k x_N$. Thus **every node** has energy error at least $(\alpha/(1+\alpha))^k\|x_N\|$. For $N\ge2$ a last impulse violates the zero prefix, and an arbitrarily small nonzero first impulse defeats simply zeroing leading zero rows. This obstruction concerns fixed positive feedback and a fixed number of ordinary sweeps.

## Causal comparator

Return $(I-H(J)^k)x_j$ instead. This agrees with the stationary terminal state. Every nodal and weighted prefix error is at most $(|\alpha|/(1-|\alpha|))^k$ times the exact norm for arbitrary combinations of loads. For a nonreal wrap the code averages the two conjugate answers for real data. At $k=1$, $\alpha=i\gamma$ this gives $(I+\gamma^2 Q(J)^2)^{-1}x_j$, with relative bound $\gamma^2/(1-\gamma^2)$.

The poles $\mu$ solve $Q(\mu)=1/\alpha$. Compute the cyclic generalized eigenvalues of $(I-S,\operatorname{diag}(h)(I+S))$ with $S$ the lower shift and $S_{1N}=\alpha$, then polish. In both formulas the original step poles cancel. The ordinary formula has constant term $(-1)^{j+1}\alpha b/(1-\alpha(-1)^N)$ at infinity and coefficient $\alpha Q_j(\mu)(X_N(\mu)-b)/(\log Q)'(\mu)$ on $(\mu-z)^{-1}$. The causal expression is proper because $1-H^k$ vanishes at the old poles and $X_j$ vanishes at infinity.

For the causal expression expand $1-H(\mu-t)^k=\sum_{p=1}^k a_p t^{-p}+O(1)$ and $F_j(\mu-t)=\sum_r f_{jr}t^r$. Precompute
$$
T_{\mu r}=\sum_{p=1}^{k-r} a_{p+r}(\mu I-J)^{-p} E,\qquad
\widehat x_j=\sum_\mu\sum_{r=0}^{k-1}T_{\mu r} f_{jr}.
$$
The constant coefficient follows the original scalar recurrence. For $r>0$ use $f_{jr}=g_j(\mu)f_{j-1,r}-h_j(f_{j,r-1}+f_{j-1,r-1})/(1-h_j\mu)$. Applying $(\mu I-J)^{-1}$ to $(u,v)$ returns $(w,\mu w-u)$ with $(A+\mu^2 I)w=v+\mu u$.

[The prototype](pd79.py) uses a dense $O(N^3)$ time pencil. For $L$ retained frequencies, $n$ unknowns and $b$ columns the causal setup uses $L$ independent complex factorizations and $kL$ block substitutions. It can discard each factor immediately. A query uses $O(kLNb)$ scalar work plus one real dense product costing $O(nkLNb)$, with a $4nkLb$-double table and extra workspace. Ordinary sweeps retain all factors and use $kL$ single-vector substitutions per query. At $N=32$, $L=17$ for the real wraps and 32 for the imaginary pair. The Python frequency loop runs serially.

## A defective pencil and a safe escape

Choose $r=(-t,-2t,s)$ for $0<t<1/2$, with $1/s-s=1/t-t+1/(2t)-2t$, $0<s<1$. Then $h_j=(1-r_j)/(1+r_j)$ are distinct and $\alpha=2t^2s$. At $\mu=1$ the reciprocal product $1/Q$ equals $\alpha$ and its derivative vanishes. The root is double since $(\log Q)''(1)=\sum 4h_j^3/(1-h_j^2)^2>0$. The cyclic recurrence fixes the eigenvector up to scale. This can happen even for step ratios approaching one as $t\downarrow0$.

Every root has positive real part by the product modulus. At a nonreal root the terms $2h_j/(1-h_j^2\mu^2)$ in $(\log Q)'$ have imaginary parts of one strict sign. Hence a nonreal wrap always has simple roots. For real wraps a multiple root must be real in $[1/h_{max},1/h_{min}]$, so $|\alpha|\le ((h_{max}-h_{min})/(h_{max}+h_{min}))^N$. The code gates on this sufficient exclusion test. Numerical root checks do not certify the fields.

## Exact check of rounded answers

[check79.py](check79.py) computes both original residuals $r_u,r_v$ on represented real binary64 data using integer dyadic arithmetic. It assumes SPD and does not certify the input operator. A step creates at most $d_j=(\|r_u\|^2/h_j^2+\|r_v\|^2)^{1/2}$ energy error because $(I-h_j J)^{-1}$ scales each energy mode by $(1+h_j^2\lambda)^{-1/2}$. Accumulate the weighted prefix norm $D$ of $\sum_{l\le j} d_l$ and the returned prefix energy norm $L$. Integer square roots round upper and lower respectively. Use $D/(L-D)$ if $L>D$, zero if $D=0$, and refuse otherwise. This charges all rounding through the submitted fields.

Run from the workspace root with [the existing tridiagonal fixture and 90-digit reference](../waveguide/guide.py).

~~~sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 work/venv/bin/python -B work/cycle79/paradiag/check79.py
~~~

[Recorded diagnostic](check.log) at $10^{-6}$ on 32 steps and 24 spatial nodes. Both three-step variants use $\alpha=2^{-10}$, the two-step variant uses $2^{-13}$, the imaginary pair uses $i2^{-13}$. The three-step stationary method refused the tiny-first and last-only histories at both contrasts. At Courant 2851 the worst causal three-step check was below $2.40\times10^{-7}$ despite an exact multiplier bound below $9.35\times10^{-10}$. The two-step check reached $1.176\times10^{-6}$ on the alternating history. The imaginary pair passed narrowly at $9.48\times10^{-7}$ or less. A pass applies only to that submitted history. The independent references are rounded to binary64 before empirical differences.
