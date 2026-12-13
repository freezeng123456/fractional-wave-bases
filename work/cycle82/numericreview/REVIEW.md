# Independent floating-point review of fractional wave synthesis

The reviewed revisions and results are in [check.log](check.log). I found no unsupported acceptance under the stated arithmetic and input assumptions. The original code unnecessarily rejected a valid order near zero because the Arb enclosure for the frequency could straddle one. The revised code returns the pair $(1,0)$ only when the entire ball proves absolute error at most $2^{-96}$, sufficient since the true frequency is at least one. The revised envelope also explicitly checks the lower surrogate for every node against its Arb ball.

This review assumes the [source chart and dot-product contract](../../../outputs/WaveBlock/CERTIFICATE.md), [basis radii and orthogonality identity](../basis/BASIS.md), [temporal error](../temporal/TEMPORAL.md) and [exact interpolation certificate](../fraction/CONTOUR.md). The caller supplies $17I\preceq A$ for the integer CSR. Positive diagonal and symmetry alone do not prove it. Keep the plan, arrays and arithmetic environment intact. Arb operations must enclose the actual real values. Assume one precision context at a time. The classical binary64 product and sum assumption covers all NumPy and BLAS reductions, including setup and final queries. It excludes mixed precision and bilinear algorithms that recombine different rows or columns. The API alone does not validate the linked backend.

## Cardinal assembly

All signs in the final phase bracket use Arb. The approximate seeds and Newton steps have no standing in the proof. The phase is strictly increasing. For $q=1$ the quadrature weight in the basis identity is $2/((1+t^2)\Phi'(t))$, with the extra polynomial factor included in $\Phi$. With $f_i=(p_i+1)/\sqrt{2p_i}$ and $g_i=(p_i-1)/\sqrt{2p_i}$, a weighted datum contributes $d_i=(f_i C_i+g_i C_{i-1})/D$ for $i>0$ and $d_0=1/D$. Its cosine coefficients are $f_i d_i+g_{i+1}d_{i+1}$ with $f_0=1$, $g_{K}=0$. This is the loop in [sites82](../../../outputs/FracWave/sites82.py). The split check encloses every true coefficient $L_* = L+L_\ell+\delta$ with $|\delta|<2^{-96}$.

For each output entry, the row and column quantizers use fixed binary exponents in $[-121,0]$. The rounded integers have magnitude at most $2^{21}$. Every partial sum in the leading product $XY$ has an integer mantissa bounded by $513\cdot2^{42}<2^{52}$. Thus the leading product is exact in any classical reduction order. For a nonzero rounded integer, the original value lies between one half and twice the quantized value in magnitude and has matching sign. Sterbenz gives exact $R=C-X$ and $L-Y$. The zero case is immediate.

Let $S=\mathrm{fl}((L-Y)+L_\ell)$, $u=2^{-53}$ and let $c,r$ be column norms of $C,R$. The residual consists of the two products $RY+CS$, their sum and a perturbation in $S$ bounded by $u|S|/(1-u)$ up to the underflow floor. Ignoring underflow temporarily, the norm of that error in column $j$ is bounded by
$$
  (\gamma_{K+1}+u/(1-u))\,[r^T|Y|+c^T|S|]_j
  +2^{-96}\sum_i c_i,\qquad \gamma_m=mu/(1-mu).
$$
The last addition costs at most $u/(1-u)$ times the **returned** column norm. Add $\mathrm{radius}^T (|L|+|L_\ell|+2^{-96})$ for the error in $C$ before interpolation. This decomposition uses the stored $C$ in the rounding terms.

For $K\le513$, $(K+8)u$ exceeds the first coefficient above. Column norms use nonnegative squared sums over at most 8192 entries, followed by square root. A floor of $2^{-300}$ covers absolute underflow in these norms. The remaining sums have at most $K$ terms. Setup magnitudes of $C,L,X,Y$ are at most $2^{20}$ and the split low word has the ordinary binary64 conversion scale. Even $2^{90}2^{-1022}$ covers aggregated linear underflow errors here, allowing a factor $2^{20}$ per product input, three products, $K$ terms and $\sqrt n$ aggregation. The $2^{-260}$ charge is larger. A relative factor $1+10^{-7}$ covers fewer than $2^{15}$ ordinary roundings along any positive evaluation path, including the last-addition denominator.

## Transfer to the combined response

With $y_{ja}=2h_j c'_{ja}$ for the *exact*, normalized chart input, the velocity equation gives
$$
 y_{ja}=z_a^T\{v_j-v_{j-1}+h_j A^\alpha(u_j+u_{j-1})\}.
$$
The dual norm on either time level is at most $\rho_{ja}=\sqrt{m+h_j^2 m(b/m)^\alpha}$, where $m=z_a^Tz_a$ and $b=z_a^TAz_a$. This follows from spectral Jensen for $x^\alpha$. Each trial satisfying $V^Tz_a=e_a$ is valid independently. Taking the minimum separately for each time, order bin and channel remains valid. The endpoint order giving the larger bound is the right endpoint since $b/m\ge17$.

For node $x_i$, define $S_{iat}=\sum_{j\le t}|y_{ja}|/\sqrt{1+h_j^2 x_i^\alpha}$. Exact modal energy amplitude is at most $S_{iat}$. One chart rounding and the temporal estimate give an error at most $(u+4u(1+u))S_{iat}$. For true cardinal field $F_*$ and stored field $F$, use the decomposition $(F-F_*)d+F(\widehat d-d)$ before the final synthesis arithmetic. A physical column of norm $q$ contributes at most $q\max(1,H/x_i)^{\alpha/2}$ times the modal energy amplitude. The same comparison applies to componentwise absolute values in the synthesis error by the spectral upper bound. The mode's total numerical charge is therefore bounded by
$$
 \left[\mathrm{err}_{ia}+
 \left(5u+4u^2+\gamma_{\mathrm{path}}(1+5u+4u^2)\right)\|F_{ia}\|_2\right]
 \max(1,H/x_i)^{\alpha/2}S_{iat}.
$$
The implementation's padded $(5.1+\mathrm{path})u$ suffices even at the largest path, 1029. The reconstruction blocks cover all $2K$ terms. For width eight the extra balanced-tree depth is $\lceil\log_2\lceil2K/8\rceil\rceil$. The real and imaginary parts receive identical estimates separately and combine in direct sum. The exact analytic error is added once for the combined history.

In [transfer82](../../../outputs/FracWave/transfer82.py), the checked lower site surrogate and the left bin endpoint give a lower denominator. The upper ratio uses the right endpoint. Integer dual moments are exact before conversion. With at most six square roots and 64 multiplications, expanding even 64 copies of the root calculation costs fewer than 512 relative error factors. Products, ratios, minima, channel sums and the final gain below have fewer than $2^{14}$ such factors per path. All these nonnegative stages have ample relative slack in the individual $1+10^{-7}$ guards. In particular no signed cancellation is assumed in the dual or gain estimates.

Write $P$ for adjacent sums, $J$ for prefix sums and $W=\mathrm{diag}(h)$. Let $M=J\mathrm{diag}(\theta)P$ with $\theta$ the sum of the charges over channels and nodes after inserting $\rho$ and the wave denominator. The last step of gain applies $W^{-1} M^T W M$ to a positive proposal $z$. This nonnegative matrix is similar to a symmetric positive semidefinite matrix. Diagonal scaling by $z$ bounds its largest eigenvalue by the largest row ratio. The previous five iterations only propose $z$. The full gain bounds all prefixes by extending the input state magnitudes by zeros. Multiplying $W$ by two changes no ratio.

The main gain's $\theta$ lies between $2^{-282}$ and $2^{168}$ by the explicit moment checks, $2^{-260}$ error floor, radius cap, $H\le 2^{28}$ and $x_i\le2^{29}$. With checked $2^{-250}\le z\le 2^{100}$, the last positive products and sums are normal. Even replacing the error floor with the $2^{-300}$ norm floor times $u$ in the assembly diagnostic keeps products above $2^{-1022}$. For the returned fields the first nonzero normalized prefix has energy norm above $2^{-425}$ as in C81. Each real entry incurs fewer than $2^{15}$ linear underflow charges before rescaling, then at most $2^{201}2^{-1022}$ in normalized units from power-of-two rescaling. Multiplication by the aggregation factor below $2^{25}$ and division by $2^{-425}$ cost less than $2^{-370}$ relatively. The code's $2^{-310}$ guard suffices. Exact zero prefixes stay zero. The scale and the stored norm cap also preclude output overflow.

## Adversarial controls

Run [check.py](check.py) and [tiny.py](tiny.py) with the workspace interpreter from this directory. The first script places the contour build in a private temporary directory. No held data are used.

* An independent Arb inversion of the sampled cosine matrix checked 12 split coefficient columns including near-unit and repeated scales. For signed inputs over extreme exponent ranges, actual synthesis error reached at most 0.648 of its charge. A separate 513-term test verified all 132 leading products exactly.
* The dense weighted prefix matrices passed 21 exact rational positive definiteness checks against the implemented gain. Independent spectral measures and site balls gave 2,560 order-interval inequalities for 64 bins.
* The two-mode matrix has eigenvalues 17 and $2^{28}-1$. Its source columns have determinant one despite entries about $2^{51}$. A selected input cancels products of order $2^{102}$ to one before binary scaling. Independent sum-and-difference elimination of the physical midpoint equations with Arb passed all 147 prefix inequalities for zero, real and complex histories. The largest relative error was below $7.277\times10^{-14}$ against $3.382\times10^{-7}$, demonstrating conservatism on this example. These are correctness diagnostics only.
* [tiny.log](tiny.log) checks the new tiny-order branch on 198 sites at each of four orders through $2^{-1024}$. The earlier [initial log](initial.log) predates the branch. [incorrect_control.log](incorrect_control.log) records a reversed summation indicator in the first version of the independent test. The corrected direct matrix uses $M_{ji}=\theta_i\mathbf1_{i\le j}+\theta_{i+1}\mathbf1_{i<j}$.

~~~sh
export TMPDIR="$PWD" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
../../venv/bin/python -B check.py
../../venv/bin/python -B tiny.py
~~~
