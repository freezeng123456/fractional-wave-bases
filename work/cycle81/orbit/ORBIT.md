# Checked grouped wave columns

## Working brief

Can a real-pole wave basis be certified through severe changes of halfstep? For symmetric positive definite integer stencils, carry a compensated unforced state whose exact update preserves energy. Each solve residual bounds both the emitted column and the next state. Step changes add a local quotient error without multiplying previous errors. One- and two-load checks cover 5,847 columns by independent rational and 90-digit full-state solves. Alternating 512 poles across a ratio of 64 at Courant bound 500 needs 510 corrections. A localized stiff load at the same Courant bound needs none. Shared factors and batched solves reduce median setup for two near-dependent development loads from 28.05 to 19.55 ms. A small bound for each column alone does not guarantee a small relative error after source cancellation. The decisive next test must combine the spatial errors with temporal coefficient, reconstruction and source-conditioning bounds and charge any fallback at every prefix.

## Contract

~~~python
import orbit81
orbit81.prepare()
one = orbit81.fit(A,b,poles,l=1,upper=2**28,budget=7.5e-10)
left,right = orbit81.fit_pair(A,B,poles,l=1,upper=2**28,budget=7.5e-10)
~~~

Each result has Fortran-contiguous binary64 fields $u,v$ of shape $(n,M)$, absolute energy upper errors `err` of length $M$ and a first-column norm interval $[\mathrm{low},\mathrm{high}]$. In the two-load call use $B$ of shape $(n,2)$. The two results share **one combined** `stats` dictionary. Count it once. No independence of the loads is assumed.

For each input column $b$, set $L(u,v)=(v,-Au)$, $Q_h=(I-hL)^{-1}$, $J_h=2Q_h-I$, $Z_0=(0,b)$. For $j=1,\ldots,M$, the guaranteed targets are
$$
 Z_j=Q_{p_j}J_{p_{j-1}}\cdots J_{p_1}Z_0,\qquad
 \left\|(u_{:j},v_{:j})-Z_j\right\|_E\le\mathrm{err}_j,\qquad
 \mathrm{low}\le\|Z_1\|_E\le\mathrm{high}.
$$
Here $\|(x,y)\|_E^2=x^TAx+y^Ty$. The first product is empty. Since all operators commute, $Z_j=Q_{p_j}(I+p_{j-1}L)Z_{j-1}$ for $j>1$.

Assume valid immutable binary64 CSR with signed 32-bit offsets and indices, $A=A^T\succeq lI$, $1\le l\le D_0=\mathrm{upper}\le 2^{28}$, $1\le n\le8192$, at most five stored integer entries per row and absolute row sums $\le D_0$. The code checks row restrictions and assumes symmetry and the spectral floor. Use unmasked binary64 columns $\|b\|\in[2^{-40},2^{12}]$ of shape $(n,)$ or $(n,1)$ for the single-load call. The computed squared-norm guard $[2^{-81},2^{25}]$ has slack at the endpoints. Supply $1\le M\le512$ binary64 halfsteps $2^{-14}\le p_j\le2^{-3}$ with $\max p_j/\min p_j\le64$. Group repeated values consecutively in any group order. Computed squared norms above $2^{64}$ on any trial, correction or carried high or low field cause refusal.

Use the [C79 arithmetic assumptions](../../cycle79/orbit/ORBIT.md) including nearest-even binary64 operations, gradually underflowing arithmetic, correctly rounded square root and FMA, no reassociation, no excess precision and nontrapping exceptions. The [wrapper](orbit81.py) relies on SuperLU for valid return shapes and storage only. Rounded assembly, factorization and right-hand side construction need no accuracy hypotheses.

## Energy argument

At each pole $h=p_j$ write the carried state as $(hP,V)$. Initially $P=0,V=b$. Let $H=I+h^2A$. For the exact solution $t$ of $Ht=P+V$,
$$
 Q_h(hP,V)=(ht,t-P),\qquad
 J_h(hP,V)=(h(2t-P),2(t-P)-V).
$$
The [kernel](orbit81.c) uses a trial $x$ and an optional correction $z$, keeping $x+z$ unevaluated. With $r_*=P+V-H(x+z)$, its pre-rounding emitted energy error relative to the exact emission from this stored state is exactly $\sqrt{r_*^TH^{-1}r_*}\le\|r_*\|$. The pre-rounding carried error is twice this. $J_h$ preserves energy and $Q_h$ contracts it, by skew-adjointness of $L$ in the energy inner product. At the next pole $k$ only the representation changes, with the new scaled displacement $(h/k)(2t-P)$. No previously accumulated error gets a pole ratio.

Let $d$ bound $\|r_*\|$, $d_o$ bound output rounding in energy, and $E$ bound both next-state component errors due to arithmetic, measuring the scaled displacement in *current* pole units after conversion. With $C=0$ initially, the two updates in order are
$$
 \mathrm{err}_j\ \gets\ C+d+d_o,\qquad
 C\ \gets\ C+2d+(1+h\sqrt{D_0})E .
$$
The code includes absolute and relative padding given below. No output rounding enters the next state.

## Floating-point enclosure

Write $P=P_h+P_l$, $V=V_h+V_l$ for the carried high and low vectors, $e=2^{-53}$, $w=2^{-1022}$, $D=1+h^2D_0$,
$$
 T=\|P_h\|+\|V_h\|+D\|x\|,\qquad
 R=\|z\|+\|P_l\|+\|V_l\|.
$$
All unmarked norms are Euclidean. The following bounds omit additive underflow terms until the final padding discussion.

### Residual

The first pass forms $r\approx P+V-Hx$ and uses
$$
 F=8e\|r\|+16384e^2T+32e(\|P_l\|+\|V_l\|),\qquad
 d=\|r\|+F.
$$
With a correction, the second pass computes $q\approx r-Hz$ independently and uses
$$
 d=\|q\|+32e(\|r\|+D\|z\|)+F.
$$

The sparse dot, squared-pole product and final three high additions are the [C79 compensated residual](../../cycle79/orbit/ORBIT.md#enclosing-the-defects). For $C_i=(|A||x|)_i$, the high and low sparse dot parts have magnitudes $\le2C_i,64eC_i$, with combined error $\le512e^2 C_i$. Splitting $h^2$ exactly by FMA and applying the product gives error $\le2048e^2 h^2 C_i$. Its low magnitude is $\le128e h^2 C_i$. These bounds use the five-entry row cap. The high addition tails have sum of magnitudes at most $16e$ times the absolute term sum $|P_h|+|V_h|+|x|+h^2 C_i$ in row $i$. The only change from C79 is that the low input is the rounded sum of $P_l,V_l$. Rounding this sum and combining the three tails with the low input and product costs at most $2048e^2$ times the same absolute term sum plus $16e(|P_l|+|V_l|)$. One final high-low addition costs at most $2e|r_i|$. Taking norms and using $\||A|\|_2\le D_0$ gives $F$. For $q$ the five sparse FMAs, rounded square, subtraction and outer FMA cost at most $16e(\|r\|+D\|z\|)$.

### State and quotient

TwoSum splits a high addition exactly. To form the pair for $Y=x+z-P$, use TwoSum on $x,-P_h$, then add $z,-P_l$ to its tail by two ordinary additions before renormalizing by TwoSum. The same sequence with doubled $x,z$ forms the pair for $P'=2(x+z)-P$. With $\gamma_2=2e/(1-2e)<3e$, these two component errors are bounded respectively by $3e(eT+R)$ and $6e(eT+R)$. The renormalized high and low norms of $Y$ are $\le2(T+R),2e(T+R)$, those of $P'$ are $\le4(T+R),4e(T+R)$. Applying the doubled sequence to the stored $Y$ pair and subtracting $V$ costs at most
$$
 3e\left(e(2\|Y_h\|+\|V_h\|)+2\|Y_l\|+\|V_l\|\right)
$$
in addition to twice the $Y$ error.

When $k\ne h$, write $\rho=h/k$, $a=\mathrm{fl}(h/k)$ and $b'=\mathrm{fl}(\mathrm{fma}(-a,k,h)/k)$. Then $|\rho-a|\le e\rho$ and $|\rho-a-b'|\le4e^2\rho$. For the renormalized pair $f,g$ of $P'$, the code computes a high product $af$ and accumulates its FMA residual with $b'f$ and $ag$ by two further FMAs. A last TwoSum renormalizes. The omitted $(\rho-a)g$ contributes at most $e\rho\|g\|$. The rounded product residual and $b'f$ each have magnitude $\le2e\rho|f|$. Applying the rounding model to the three FMAs, including the omitted term and quotient error, bounds the total conversion error by
$$
 \rho(32e^2\|f\|+16e\|g\|).
$$
Multiplication by $k$ cancels the ratio in physical units. All three errors, for $Y$, the new velocity and the new displacement measured in current pole units, are thus each bounded by
$$
 E=2048e^2T+64eR.
$$

### Output and scalar guards

The reported velocity is $Y_h$, so its rounding error is at most $\|Y_l\|+E$. For displacement the code evaluates $u=\mathrm{fma}(h,x,\mathrm{fl}(hz))$ and $o=\mathrm{fl}(\mathrm{fma}(h,x,-u)+\mathrm{fl}(hz))$. Since $|hx-u|\le2eh|x|+2h|z|$, rounding this residual and the low product costs at most $16eh(eT+\|z\|)$. Use
$$
 d_o=\sqrt{D_0}\big(\|o\|+16eh(eT+\|z\|)\big)+\|Y_l\|+E .
$$

For the first uncorrected trial let $g=\|Q_h(0,b)\|_E=\sqrt{b^TH^{-1}b}$. Then $|g^2-b^Tx|\le g d$. For an enclosure $[\alpha,\beta]$ of $b^Tx$, lower and upper bounds are
$$
 \max\left(\|b\|/\sqrt D,\sqrt{\max(0,\alpha)}-d\right),\quad
 \min\left(\|b\|,\sqrt{\max(0,\beta)}+d\right).
$$
This is evaluated before the first correction. As in [C79](../../cycle79/orbit/ORBIT.md#injection-norm-and-guards), let $\eta=2^{-35}$. Center the dot interval on its FMA reduction and take radius $\eta(|\widehat{b^Tx}|+\widehat{\|b\|}\widehat{\|x\|})+2^{-400}$. The dot reduction costs $\le2^{-39}\|b\|\|x\|+2nw$, which leaves slack for rounding the endpoints and roots. The squared perturbation from rounding the endpoint and root is at most $16e$ times the sum of the absolute dot and radius plus $32w$. Inflate the first $d$ and the upper result by $1+\eta$, shrink the lower result by $1-\eta$.

All sum-of-square reductions use FMA and $n\le8192$. Each norm has relative allowance $2^{-39}$ and absolute allowance $2^{-490}$. Positive expressions in the spatial errors involve at most $M+128$ further scalar roundings along each term path including the rounded $h^2$ in $D$. Inflating each emitted bound by $1+\eta$ covers both these and the norm allowance. The code adds $2^{-400}$ to $F$, $E$, the local carried increment and the emitted bound before inflation. These floors cover the omitted absolute roundoff terms. In detail, each row uses under 256 operations on data in the stated range. In the residual a local $w$ allowance can be amplified by at most $2^{30}$ from a stencil multiply and coefficient products, and the state operations amplify by at most $2^{16}$ including division by $k$. Thus $2^{50}\sqrt n\,w$ suffices for local omitted vector errors. The physical factors and squared-norm allowances fit separately since $D<2^{23}$, $\sqrt{D_0}\le2^{14}$, $M\le512$ and even $2^{60}2^{-490}<2^{-400}$. Nonfinite or oversized accepted-path intermediates cause refusal. Neither a successful factorization nor a completed refinement implies the requested tolerance.

## Using the errors

For $g_t=\|Q_t(0,b)\|_E$ the spectral theorem gives
$$
 \min(1,p_1/t)\,\mathrm{low}\ \le\ g_t\ \le\
 \max(1,p_1/t)\,\mathrm{high}.
$$
For any interval $[a,b_*]$ of requested halfsteps, the following conservative scale covers every $t$ in it,
$$
 \frac{\sqrt{\sum_i(p_i/t)\mathrm{err}_i^2}}{g_t}
 \ \le\
 \frac{\sqrt{\sum_i p_i\mathrm{err}_i^2}}{\mathrm{low}}\,
 \max\big(1/\sqrt a,\sqrt{b_*}/p_1\big).
$$
Include outward rounding in a final certificate. In a combined two-load direction $(c_1,c_2)$ the absolute column error is at most $|c_1|\mathrm{err}_{1i}+|c_2|\mathrm{err}_{2i}$. Bounding the corresponding relative error also requires a valid lower bound on the **combined** injection. Near dependence can destroy any estimate that uses only the individual norms.

An optional sharper transfer for smooth loads also costs no solves. Suppose $N\ge\|b\|$ and let $\mu=\mathrm{low}^2/N^2$. With the normalized squared load coefficients as spectral weights, put $z=(1+p_1^2\lambda)^{-1}$ and $\alpha=(t/p_1)^2$. Then $g_t^2/\|b\|^2$ is the expectation of $f(z)=z/(\alpha+(1-\alpha)z)$ and $\mathbb E z=g_{p_1}^2/\|b\|^2$. For $t\ge p_1$ the function is increasing and convex, so Jensen's inequality gives
$$
 g_t^2\ \ge\ \frac{\mathrm{low}^2}{1+(\alpha-1)(1-\mu)} .
$$
For $t\le p_1$ retain $g_t\ge\mathrm{low}$. The worst upper bound on $1/(t g_t^2)$ still occurs at an endpoint of the requested interval. Its numerator after factoring out $1/\mathrm{low}^2$ is the maximum of two convex functions, $1/t$ and $\mu/t+(1-\mu)t/p_1^2$. This optional improvement is separate from the implemented correction heuristic.

The default correction policy estimates the displayed scale on the pole interval with every error replaced by the same bound. For $\sigma=\sqrt{\sum p_i}\max(1/\sqrt{\min p_i},\sqrt{\max p_i}/p_1)$, correct once when $C+2d>j\,\mathrm{budget}\,\mathrm{low}/(M\sigma)$. The policy does not include all output rounding. Always test the actual returned errors. Budget zero forces correction, positive infinity disables it.

## Cost and development controls

One SuperLU factor per group uses symmetric mode, zero diagonal pivot threshold and MMD_AT_PLUS_A ordering. The matrix $I+h^2 A$ is rebuilt from an immutable coefficient array. Each load takes $M$ initial substitutions plus at most $M$ additional ones. Two-load calls batch both initial substitutions and any simultaneous refinements. `nsolve` counts substituted right-hand sides, `solve_calls` counts calls. Process CPU nanoseconds for factorization including assembly and release, solves including corrections, and certificate plus other overhead sum to the reported total. Correction time is included in solve time.

For $s=1,2$ loads, retained field and bound arrays use $s(16nM+8M)$ bytes. The peak payload estimate adds the largest factor estimate $12\,\mathrm{nnz}_{LU}+40n+16$ following [march79](../../cycle79/march/march79.py), a CSC template with coefficient and diagonal arrays, six work vectors per load, four more per load for aligned inputs and solver returns, and $18s$ scalar doubles. This estimate excludes caller data, conversion or assembly temporaries, Python and library overhead, solver workspace and allocator retention. Both returns from the pair call retain views into the shared arrays.

Run from the workspace root.

~~~sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work/venv/bin/python -B work/cycle81/orbit/check81.py
work/venv/bin/python -B work/cycle81/orbit/check_pair81.py
~~~

The [single](check_shared.log) and [pair](check_pair.log) controls compare against independent full-state elimination with exact rational small examples and 90-digit signed paths. All 5,847 column inequalities and corresponding first norm intervals pass. The exact small unit test has a ratio rounding to one in the log. It is checked by comparing exact squared fractions. Corrupting both substitutions on a further four-column test gives a scaled bound above one and still encloses all four errors.

The table gives the diagnostic scale above times 120, rounded up, on the pole interval. A signed thirteen-site path uses at most four groups except the alternating test with 512 distinct poles. The first four rows have $2p_{\max}\sqrt{D_0}=500$. The last uses the largest permitted pole with the same path and actual Courant bound 2896.32 (log label `low-4096` refers to the contract ceiling).

| Load | $M$ | Plain | Selective | Extra solves | All corrected |
|---|---:|---:|---:|---:|---:|
| Lowest mode | 128 | 6.48e-5 | 2.08e-8 | 125 | 3.76e-9 |
| Mixed, reversed groups | 128 | 7.02e-5 | 3.80e-8 | 117 | 5.20e-9 |
| Local stiff contrast | 128 | 1.68e-8 | 1.68e-8 | 0 | 2.30e-12 |
| Alternating, ratio 64 | 512 | 1.46e-3 | 4.71e-8 | 510 | 3.03e-8 |
| Lowest mode, largest pole | 512 | 1.47e-2 | 5.19e-8 | 512 | 5.19e-8 |

Two loads differing by one binary64 spacing at a single coordinate select eight and six corrections out of nine, respectively. On a two-site smooth and stiff pair at Courant bound 500 the two choices are 125 and zero out of 128, in either load order.

A $32\times32$ anisotropic grid with four grouped poles and $M=128$ gives the following median-run process CPU milliseconds. The single controls have five repeats. The two-load comparison uses seven interleaved repeats with nearly dependent loads, and both strategies incur 221 extra right-hand sides. No query timings are included here.

| Setup | Factor | Solve | Check and other | Total | Estimated peak bytes |
|---|---:|---:|---:|---:|---:|
| Single plain | 4.046 | 4.502 | 3.381 | 11.929 | 2,609,540 |
| Single selective | 3.794 | 8.067 | 3.555 | 15.416 | 2,609,540 |
| Single all corrected | 3.450 | 8.323 | 3.647 | 15.420 | 2,609,540 |
| Two separate selective | 6.108 | 15.178 | 6.762 | 28.048 | 4,707,716 |
| Pair selective | 3.086 | 10.353 | 6.108 | 19.547 | 4,789,780 |

Selective correction saves little on the single mixed input because 110 of 128 steps need refinement. Sharing the factors and batched substitutions reduces the two-load setup by about 30% on this development example. The timing excludes compilation, the fresh-data protocol and any end-to-end break-even claim.

