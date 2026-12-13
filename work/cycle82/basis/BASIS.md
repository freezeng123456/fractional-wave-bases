# A real cosine table for fractional midpoint histories

## Working brief

Can repeated negative poles support interpolation for every order without unstable coordinate solves? Assume integer symmetric SPD stiffness and a supplied spectral interval. A real cosine table needs one solve and one optional correction per pole. Exact interpolation uses an orthogonal transform. A compensated check bounds the error of every stored spatial column, including at either spectral endpoint. On sixteen stiff coupled sites the maximum 197-term column error fell from $1.41\,10^{-8}$ without refinement to $3.10\,10^{-17}$ with one split correction. The corresponding upper bounds were $1.77\,10^{-7}$ and $7.28\,10^{-17}$. On a 4096-site path the checks cost more than the substitutions. The open test is whether the time transform, synthesis and query denominator admit an economical end-to-end guarantee. These are development checks only.

## Exact synthesis

Write $N=(A-aI)/(b-a)$, $W=I-N$, $t=\sqrt{(\lambda-a)/(b-\lambda)}$.
Use positive phase scales $p_i$, ideally $p_i=\sqrt{(b+s_i)/(a+s_i)}$ for poles $-s_i$. The actual stored binary64 $p_i$ define the exact target. Put
$$
 F_i=\frac{e^{i\Phi_{i-1}}}{1-ip_it},\qquad
 \Phi_i=\sum_{j\le i}2\arctan(p_jt),\qquad C_i=\cos\Phi_i.
$$
For auxiliary $q>0$, let $\theta=2\arctan(qt)$. Use $M+1$ sites solving $\Phi_M+\theta=(j+1/2)\pi$, $0\le j\le M$. The basis is
$$
 \psi_0=1,\qquad \psi_i=\sqrt{2p_i/q}\,\Re[(1+iqt)F_i]
 =\frac{(p_i+q)C_i+(p_i-q)C_{i-1}}{\sqrt{2p_iq}}.
$$
For $q=1$ the sites are precisely those of the rational Chebyshev construction with one extra pole at infinity. All $C_i$ are even rational functions of $t$ with denominator $\prod_{j\le i}(1+p_j^2t^2)$. Thus they lie in the space of ratios with denominator $\prod_{j=1}^M[(b-\lambda)+p_j^2(\lambda-a)]$ and numerator degree at most $M$. The nonsingular transform below proves spanning, including repeated scales.

For two arguments $t,s$ write $\Delta$ for difference, $\Sigma$ for sum. The identity
$$
 2i(t-s)\sum_i p_i F_i(t)\overline{F_i(s)}=e^{i\Delta\Phi_M}-1
$$
telescopes term by term. Applying it also at $-s$ gives
$$
 \sum_{i=0}^M\psi_i(t)\psi_i(s)=\frac12\left[
 \frac{\sin(\Delta\Phi_M+\Delta\theta/2)}{\sin(\Delta\theta/2)}
 +\frac{\sin(\Sigma\Phi_M+\Sigma\theta/2)}{\sin(\Sigma\theta/2)}\right].
$$
Off diagonal at the sites the two terms cancel. On the diagonal the limiting kernel is
$$
 D_j=1+\sum_i (p_i/q)\,(1+q^2t_j^2)/(1+p_i^2t_j^2).
$$
Consequently the rows $\psi_i(t_j)/\sqrt{D_j}$ are exactly orthonormal. Transform data $f_j$ to coefficients $d_i=\sum_j \psi_i(t_j) f_j / D_j$, then use the displayed two-term conversion from $\psi$ to $C$. There is no Cauchy or triangular solve. These are exact identities. Direct floating-point evaluation of the sites, transform and time histories requires its own error control.

## Spatial recurrence and sharp residual transfer

Call `basis82.prepare()` once to compile, then `plan=basis82.fit(A,B,p,a=17,b=2**29,refine=True)`. Output `plan.C[:,i]` approximates $C_i(A)B$ in Euclidean norm to absolute error at most `plan.radius[i]`. The first column is exactly $B$. No scaling by $q$ is included in the table. For coefficients $z$ the spatial error is at most $\sum_i |z_i|\,\mathrm{radius}_i$ before product rounding. In a fractional energy norm the displacement part can also be bounded by this quantity times $\lambda_{\max}^{\alpha/2}$. The time and coefficient errors are separate.

Initialize $C=B,U=0$. In each step form
$$
 S=W+p^2N,\qquad x=S^{-1}(pC+U),\qquad C'=C-2pNx,\quad U'=-U+2Wx.
$$
On each spectral component the vector $(C,tU)$ rotates by $2\arctan(pt)$. Hence $U_i=\sin(\Phi_i)/t$ for unit input, with endpoint limits. For $p>1$, $S=(A+(z-a)I)/z$ with $z=(b-a)/(p^2-1)$. Equal consecutive scales use one LU. At $p=1$ the system is the identity. A proposed solve with residual $r=pC+U-Sx$ injects an error whose energy amplitude is exactly
$$
 2\sqrt{N/S}\,|r|\le (2/p)|r|
$$
on each mode. The last inequality is sharp at $b$. The sign of $r$ is immaterial. Independently perturbed updates $e_C,e_U$ enter a later cosine column with gains bounded respectively by one and
$$
 t\left|\sin\sum_{k\text{ later}}2\arctan(p_kt)\right|
 \le\sum_{k\text{ later}}\frac{2p_kt^2}{1+p_k^2t^2}
 \le\sum_{k\text{ later}}2/p_k.
$$
The endpoint limits prove both bounds even for $a$ or $b$ in the spectrum. In particular no $\sqrt{(A-aI)/(bI-A)}$ is formed. If $b$ exceeds the spectral upper bound, the latter gain can optionally be capped by $t_{\max}$.

The hidden setup state uses two binary64 parts per coordinate. Only its high cosine part is stored in the final table. The arrays `inject`, `roundC`, `roundU` bound the norms of these local defects per step. The array `cast` charges exposing the high part once per output. Thus the code accumulates
$$
 R_i=\mathrm{cast}_i + \sum_{j=1}^i(\mathrm{inject}_j+\mathrm{roundC}_j)
      +\sum_{k=1}^i\frac2{p_k}\sum_{j<k}\mathrm{roundU}_j .
$$
A correction is computed from the negative equation defect left by the initial solve. It remains a separate vector through the second sparse pass and both state updates. In particular a rounded sum of the solution and correction never enters the checked sparse product.

## Floating-point enclosure

The caller supplies an ordinary symmetric integer CSR with at most five entries per row, order $1$ through $8192$, absolute row sums at most $2^{28}$ and certified spectrum in $[a,b]$. The CSR is canonicalized by [march79](../../cycle79/march/march79.py). The endpoints are integers $0\le a\le17$, $2^{28}\le b\le2^{29}$. Use one real binary64 column with entries bounded by $2^{40}$, and $1\le M\le512$, $1\le p_i\le8192$. Inputs and state must remain intact, including across calls to the linear algebra library. All substitutions and factorizations are untrusted numerical proposals. The arithmetic assumes nearest-even IEEE binary64, gradual underflow, correctly rounded square root and FMA, nontrapping exceptions, no reassociation or unintended contractions and ordinary valid distinct array storage.

The [C kernel](basis82.c) checks each component sum of absolute high and low parts for $x,C,U$ against $2^{150}$. Write $X,C_*,U_*$ for the exact maxima of those sums over the column. The low part of $x$ is the correction, or zero on the first pass. All valid arithmetic before norm accumulation has magnitudes below $2^{190}$ and all squared sums below $2^{400}$. Put $e=2^{-53}$ and $w=2^{-1022}$. Bound a rounding by $e$ times the exact magnitude plus $w$.

Each compensated accumulator contains at most 12 high summands with total absolute exact term sum $F$, each a scalar or product of two or three inputs. The high additions use TwoSum, which splits the sum exactly. Products use the FMA tail. For a triple $xyz$ also add $\mathrm{fl}(\mathrm{fma}(x,y,-\mathrm{fl}(xy))z)$ to the low part. The product-tail discrepancies are bounded by $4e^2$ times the absolute term plus $8(1+|z|)w$, with $z=0$ for doubles. High partial sums are bounded by $2F+2^{-800}$. The sum of the absolute TwoSum tails is at most $36e F+2^{-790}$, and the absolute product tails add at most $4eF+2^{-790}$. At most 36 rounded low additions therefore contribute under $1500e^2 F+2^{-760}$. A conservative total error bound on the exact sum of the two stored parts is $2048e^2 F+2^{-750}$. Final renormalization uses one further exact TwoSum.

Set $\tau=b-a$, exactly representable. For the compensated sparse product $Y=(A-aI)x$ we have $F/\tau\le1.001X$. The division forms $d_h=\mathrm{fl}(Y_h/\tau)$ and
$$
 d_l=\mathrm{fl}\big(\mathrm{fl}(\mathrm{fma}(-d_h,\tau,Y_h)+Y_l)/\tau\big).
$$
Here the unrounded division remainder is bounded by $2e F+2^{-740}$ and $|Y_l|\le41eF+2^{-740}$. The three roundings for $d_l$ add at most $160e^2F/\tau+2^{-720}$. Consequently $d_h+d_l$ differs from $Nx$ by at most $2400e^2X+2^{-710}$ per component and $|d_h|+|d_l|\le1.002 X+2^{-710}$.

The three subsequent compensated accumulations for $r,C',U'$ have absolute term sums at most
$$
 U_*+p C_*+3.01p^2 X,\qquad C_*+2.01pX,\qquad U_*+4.01X
$$
up to $2^{-675}$ each. The residual uses two triple products with the supplied $p$ twice. Allowing for the error in $d$ and the accumulator bounds, the exact sums of their two parts have componentwise errors at most $2^{16}e^2$ times respectively
$$
 U_*+pC_*+p^2 X,\quad C_*+pX,\quad U_*+X
$$
plus $2^{-650}$. The terminal residual high-plus-low rounding adds at most $2e$ times its stored magnitude plus $2w$. State renormalizations are exact. The discarded low cosine norm gives the separate cast charge.

The scalar guards use the rounded maxima and $2^{16}e^2\sqrt n$ for these component errors. FMA squared-norm accumulation, square root and guard arithmetic take fewer than $n+64$ roundings along each path, with underflow contributing at most $2^{-490}$ after square root. The code adds $2^{-400}$ and inflates each local bound by $1+2^{-26}$, covering the maximum estimates, terminal roundings and guard arithmetic. The final nonnegative summation for $R_i$ takes fewer than $4M+64$ operations along each path and gets the same additional padding. Unsupported or nonfinite inputs and failed checks raise exceptions. A large finite radius must still be passed to the query acceptance test.

## Development checks

Run from this directory with `../../venv/bin/python -B check82.py`. The [log](check82.log) compares each column on eight stiff two-site blocks with independent 90-digit modal arithmetic. It includes exact endpoints, adjacent scales at one and the maximum supported scale. All radii covered the observed errors. Numerical orthogonality defects from simple binary64 phase summation were about $1.8\,10^{-12}$, which is not a rigorous transform bound. A single [cost probe](cost82.log) on a 4096-site path needed about 53 ms, including 28 ms of numerical checks, 14 ms of substitutions and 8 ms of factorization. This one observation gives no timing guarantee.
