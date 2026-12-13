# Independent weighted-prefix review

This review concerns [wave79.py](../../../outputs/WaveRank/wave79.py), SHA-256 prefix `91c85ab3`. I found no violation for a single fixed nonzero spatial column on the stated numerical contract. The earlier version accepted a masked array and confused a nonuniform schedule with a uniform schedule. The [two-step control](masked.py) is now refused at ingress. The review assumes ordinary immutable arrays, the supplied SPD and row bounds, unchanged IEEE arithmetic and conventional binary64 products and sums, including fused multiply-add. The spatial orbit limits the selected reference to $h\le2^{-5}$ even though a halfstep may be larger.

## Why the endpoint calculation works

For a scalar mode let $x_t=F_t(\lambda)$, $y_j=2h_jc_j$, $T_j=\sum_{t=j}^r h_t$ and $a_j=h_j/h$. All weights below use halfsteps, cancelling the factor two. Removing the phases by $x_j=(-1)^jG_{1:j}(\lambda)z_j$ gives
$$
 |y_j|^2=[s+(1-s)a_j^2]|z_j+z_{j-1}|^2,
 \qquad s=(1+\Re\lambda)/2.
$$
The weighted input uses weights $h_j$ on $|y_j|^2$. The continuous angular mean of the weighted squared transfer uses $T_j/a_j$, by orthogonality in [FILTER.md](../filter/FILTER.md). Thus both Rayleigh quotients are convex combinations of two weighted adjacent-sum quotients. Their weights at the endpoints are exactly the four rows in `gains`. Extending $z$ by zeros and replacing the tails with full tails only adds nonnegative terms. The full denominators are unchanged. For the physical system sum the scalar estimates with modal weights $|Q_\lambda|^2$. This last step relies on a single fixed load. Multiple nonorthogonal columns need a separate source norm bound.

The coefficient norm for Taylor projection is at most the continuous transfer norm. For roots use Section 1 of [SPACE.md](../skeptic/SPACE.md) at each phase, then integrate and take the square root. This costs $1+b$ for alias bound $b$. The code also charges this factor on Taylor, safely. The alternative discrete estimate in the original code follows by root Parseval of $H$, with residues $R^q(I-R^M)^{-1}$ for $1\le q\le M$, and the Section 5 power bound. The endpoint proof is independent of that estimate.

The Section 1 contour recurrence correctly charges both endpoint squares on each off-diagonal and uses the exact worst denominator on each diagonal. The Section 5 power bound follows from the Gram bound on $P_t$ and orthogonality of $d_j$. The pulse defect cancels through quadratic order. Its lower bound allows freely chosen oscillator frequencies approaching an endpoint. It does not by itself give a lower bound for a fixed integer SPD stencil with a bounded spectrum.

For each row of weights let $D$ be the unit lower bidiagonal matrix with subdiagonal one and $W=\operatorname{diag}(h_j)$. The final positive quotient in the code bounds the spectral radius of $W^{-1}D^*\operatorname{diag}(w)D$ by diagonal scaling using the computed positive vector. This matrix is similar to the symmetric scaled Gramian. The first six iterations can use any positive result. Only the last pass matters for certification. At most 255 positive additions form the tail and fewer than 40 more operations form each final quotient and root, even counting a squared ratio twice. All terms are normal. The exact row sums lie between $1/16$ and $2^{14}$ by the step ratio and length limits. The padding $1+10^{-7}$ covers the rounding path.

## Assembly and controls

The synthesis charge follows by expanding the exact basis times coefficient error, then adding the orbit perturbation and assembly error applied to the returned coefficients. A product has at most the tile width plus the number of tiles plus two roundings to the output. The Frobenius norm reduction has at most $8192\cdot512$ entries, so the same padding covers it. This assumes ordinary dot-product accumulation. A nonzero prefix has input norm at least $2^{-117}$, injection norm at least $2^{-16}$ and input gain at most 12 by the simpler impulse estimate. Its exact energy norm therefore exceeds $2^{-137}$. The $2^{-160}$ relative floor amply covers assembly underflow, even allocating $2^{50}$ times $2^{-1022}$ before division by that lower bound. Zero prefixes stay exactly zero.

[check.py](check.py) compares both methods to a 448-bit Arb complex physical oscillator recurrence without using the reference pole. Each method passed 21 fits, 102 histories and 6,867 weighted prefixes. Three-tap real cancellation attained the largest observed error divided by bound, below 0.007448 for roots and 0.019306 for Taylor. See [replay](check_v2.jsonl) and [rejection control](masked_v2.log).

[gains.py](gains.py) checks the four endpoint matrices by interval backward elimination at 256 bits. Across 1,214 cases all 198,728 pivots were strictly positive. Separate binary64 singular values at 7,146 phases also passed. Computed gains divided by the numerical endpoint optima were at most 1.01816 for inputs and 1.01437 for coefficients in this sample. See [log](gains.log). The tests used constructed controls only.
