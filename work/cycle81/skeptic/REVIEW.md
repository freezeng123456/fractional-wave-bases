# Independent check of the two-source wave certificate

## Verdict and domain

I found no missing pole scale in the proposed certificate. Its all-prefix conclusion is conditional on the actual floating-point path, the exact source chart and the matrix assumptions. In particular the basis, poles, schedules, chart and bound must remain intact throughout the plan's lifetime. The setup assumes symmetry and a valid lower spectral bound for the supplied integer CSR operator. The setup and queries need the arithmetic conditions in [CELLS](../cells/CELLS.md), [ORBIT](../orbit/ORBIT.md) and the [C80 Fourier review](../../cycle80/fftcheck/REVIEW.md). This review adds the composition and implementation checks. It does not replace those proofs.

## Exact normalization

Use $Q_p=(I-pL)^{-1}$ and $J_p=2Q_p-I$. For any reference $r>0$ and $s=(p-r)/(p+r)$, $U=J_r$ gives
$$
 Q_p=(1-s)(I-sU)^{-1}Q_r,\qquad J_p=(U-sI)(I-sU)^{-1}.
$$
On a scalar channel let $v=(I+DS)^{-1}(I-D)y$ and $R=(I+DS)^{-1}(D+S)$ as in [MULTIPOLE §1](../../cycle80/multipole/MULTIPOLE.md). The physical cell output satisfies $d=(1+s)(I-sR)^{-1}v$ since its recurrence is $d_j+q_jd_{j-1}=(1-q_j)y_j$ with $q_j=(h_j-p)/(h_j+p)$. Replacing $y$ by the next cell input replaces $v$ by $g_s(R)v$. The two factors give $1-s^2$, accounting for both normalizations of the orthonormal rational basis. Thus the physical synthesis uses precisely
$$
 Z_{ia}=Q_{p_i}J_{p_{i-1}}\cdots J_{p_1}(0,V_a),\qquad
 X_j^*=\sum_{a,i}Z_{ia}d_{ija}.
$$
The exact residual is obtained by applying $C(R)$ in time and $C(U)$ in space to the **combined** solution. The C80 projection bound is charged once, even when the two channels cancel. Reversing the complete pole list leaves $C$ unchanged. This argument needs the same represented poles for the cells and both spatial orbits.

## Dual gain and synthesis errors

For any $z_{ja}$ with $V^Tz_{ja}=e_a$, the velocity equation gives
$$
 y_{ja}=z_{ja}^T[v_j-v_{j-1}+h_jA(u_j+u_{j-1})].
$$
On each state the row functional has dual energy norm $\rho_{ja}=(z_{ja}^T(I+h_j^2A)z_{ja})^{1/2}$. One may choose different duals at every channel and time. Let $P$ be the lower bidiagonal matrix with both diagonals equal to one, $\tau=2h$, $T_j=\sum_{t\ge j}\tau_t$, and $W=\operatorname{diag}(\tau)$. For $w_{ja}=(T_j/h_j)\rho_{ja}^2$ set
$$
 G_a^2\ge\lambda_{\max}\left(W^{-1/2}P^T\operatorname{diag}(w_{:a})P W^{-1/2}\right).
$$
Zero-extending the prefix magnitudes and retaining the full $T_j$ can only increase the numerator. Summing the cell boundary inequalities and interchanging sums bounds $\|d_a\|_p$ by $G_a\|X\|$ and $\|\widehat d_a-d_a\|_p$ by $\delta G_a\|X\|$ on every prefix. Here $\|d_a\|_p^2=\sum_{t\le m}\tau_t\sum_i|d_{ita}|^2/p_i$, $\delta$ is the CELLS defect including one chart conversion and $\|X\|$ is the norm of the combined true history.

[dual81.py](../../../outputs/WaveBlock/dual81.py) obtains $z$ from $Y(V^TY)^{-1}$ with integer trial columns $Y$. It is enough that the two-column moment is nonsingular. Since the quantized entries are bounded by $2^{22}$ and the absolute stencil row sums by $2^{28}$, every product and partial sum of $AY$ is an exactly representable integer. The remaining moments and determinants are Python integers. The nonnegative matrix $K=W^{-1}P^T\operatorname{diag}(w)P$ is similar to the displayed symmetric matrix. Any positive vector $s$ gives $G_a^2=\max_j(Ks)_j/s_j$ as an upper bound by diagonal scaling and row sums. In the seven iterations only the last application must be accurate. The earlier six merely propose $s$. The last update uses the two terms $w_j(s_j+s_{j-1})$ and $w_{j+1}(s_j+s_{j+1})$ with zero boundary entries. Individual dual moments have one correctly rounded rational conversion. The largest denominator arises from an integer determinant of two dot products of at most 8192 terms each. At exponents at most 140 each integer moment before inversion has magnitude below $2^{175}$ and $|\det|<2^{351}$. The final dual norm squares lie in $[2^{-13},2^{720}]$ since $z^TV_a=1$, $\|V_a\|\le\sqrt{8192}$, $A\succeq I$, and the denominator is a positive integer. The upper endpoint follows by bounding each trial product by $2^{22}$ times $2^{50}$, summing at most 8192 terms and allowing two adjugate factors and the $2^{280}$ rescaling. The min operation preserves a common relative guard. With $2^{-500}\le s$ and the code's upper guard on the output, positive operations for the final row ratios and square root, including summing $T$, have depth below 300. A $1+10^{-7}$ padding is ample under ordinary binary64 operations.

Define $E_a^2=\sum_i p_i\mathrm{err}_{ia}^2$, $L_a^2\ge\sum_i p_i\|Z_{ia}\|_E^2$ and $F_a^2\ge\sum_i p_i(H\|\widehat u_{ia}\|^2+\|\widehat v_{ia}\|^2)$ with $H\ge\|A\|_2$. The Cauchy–Schwarz product of the column norms weighted by $p_i$ and coefficient norm weighted by $1/p_i$ cancels the weights. Commutation and unitarity yield $\|Z_{ia}\|_E^2=V_a^T(I+p_i^2A)^{-1}V_a$. Each term is bounded by both $\|V_a\|^2/(1+p_i^2l)$ and $\mathrm{high}_a^2\max(1,p_1^2/p_i^2)$. The decomposition
$$
 \widehat Z\widehat d-Zd=(\widehat Z-Z)\widehat d+Z(\widehat d-d)
$$
therefore costs $\sum_aG_a[(1+\delta)E_a+\delta L_a]$. The reconstruction error from ordinary dot products is bounded componentwise by $\gamma$ times the absolute term sum plus an underflow floor. Taking absolute values before applying the stiffness matrix requires the upper bound $H$ in $F_a$. The reconstruction charge is $\gamma (1+\delta)\sum_aG_a F_a$ plus the floor. Independent real and imaginary parts satisfy the same bound and combine in direct sum without a factor of two.

For a chunk width $b$ and $2M$ terms, any binary tree of ordinary products and sums or FMAs in each chunk with each term used once gives a path of length at most $b$. Accumulating chunks adds at most $\lceil 2M/b\rceil-1$. In the final eight-term implementation with $2M>8$, binary splitting of $k=\lceil 2M/8\rceil$ consecutive chunks into $\lfloor k/2\rfloor$ and $\lceil k/2\rceil$ groups gives at most $\lceil\log_2 k\rceil$ further additions. The slices are disjoint and cover the last incomplete chunk. The code's extra two operations and padding cover $\gamma_k=ku/(1-ku)$ with $u=2^{-53}$. This assumes binary64 classical matrix products with unit multipliers. The NumPy interface alone does not ensure these arithmetic properties for arbitrary backends. Mixed precision, a nonclassical bilinear algorithm or flushing subnormals would need separate treatment. The setup reductions in $E,L,F$ have nonnegative terms and depth below $2^{14}$ with at most 8192 sites and 512 poles. Even an additive underflow allowance $2^{70}2^{-1022}$ in a squared sum is below the square of the code's $2^{-300}$ floor.

## Source cancellation

In the initial [chart](../../../outputs/WaveBlock/chart81.py), exact integer reduction yields $B=VD$ with $V$ the scaled lattice basis and $D$ the integer chart. The reduced pair obeys $|a^Tb|\le\|a\|^2/2$ with $\|a\|\le\|b\|$. Thus after column scaling the absolute cosine remains at most $1/2$ and $\sigma_{\min}(V)\ge1/(2\sqrt 2)$ since each column norm is at least $1/2$. Each admitted real or imaginary input is exactly an integer times $2^{-152}$. The chart product uses Python integers until one division by a common power of two. With the initial shift cap of 334, each nonzero normalized scalar is at least $2^{-334}$ in magnitude. No term is dropped. For the earliest active time $j$, $\|X_j\|_E\ge\sigma_{\min}(V)\|y_j\|/\sqrt{1+h_j^2H}$. The weighted norm on every nonzero normalized prefix consequently exceeds $2^{-367}$. Leading zero prefixes produce exact zeros. This argument needs correct nearest-even rounding for Python integer division.

For at most 1024 ordinary terms the synthesis underflow floor is below $2^{15}2^{-1022}$ per real output. The common rescaling is by an exact power of two, originally between $2^{-151}$ and $2^{182}$ for nonzero inputs, and contributes at most $2^{151}2^{-1022}$ per entry in normalized units. Summing across real and imaginary fields, $n\le8192$, $\sum\tau\le64$ and $H\le2^{28}$ costs a factor below $2^{25}$. The $2^{-450}$ relative guard covers these effects. A global drop threshold would need a different argument. The out-of-domain history $(2^{-710},1)$ loses its entire first prefix under a $2^{-700}$ drop rule.

## Updated dyadic shears

The revised source map starts with the same reduced columns, in a possibly swapped order $P,Q$ with source coordinates $g,r$. The proposed rotation is the sequence $F=P+\alpha Q$ then $G=Q+\beta F$ with dyadic $\alpha,\beta$. It has the exact inverse
$$
 Pg+Qr=F[(1+\alpha\beta)g-\beta r]+G[r-\alpha g].
$$
Each column is normalized by a power of two and the integer coordinates multiplied by the inverse powers. An exact round trip is checked in Python integers. The code checks exact binary64 representability of both scaled integer columns and the same absolute cosine bound as before. Thus the lower singular value bound still holds. No eigenvector accuracy assumption enters the proof.

The integer chart now has a common denominator $2^f$, $0\le f\le50$, and nonzero normalized coefficients bounded below by $2^{-392}$. Before common scaling the exact prefix lower bound becomes $2^{-425}$ in normalized units, by replacing $2^{-334}$ in the previous calculation. Physical scaling is in $[2^{-201},2^{240}]$, hence the rescaling contribution in normalized units is at most $2^{201}2^{-1022}$ per output. The aggregate relative floor is less than $2^{-370}$ and covered by the revised $2^{-320}$ charge. Checked orbital trials and carried fields have ample upper exponent range for the final multiplication.

## Optional sharper gain

For one fixed dual $z$, put $w_j=T_j/h_j$, $a=z^Tz$ and $b=z^TAz$. Before applying any triangle inequality the unconstrained map from weighted states to $\sqrt{w_j}y_j$ has a tridiagonal row Gram. Its diagonal is $w_j(a+h_j^2b)(1/\tau_j+\mathbf1_{j>1}/\tau_{j-1})$. Its off-diagonal is $\sqrt{w_jw_{j+1}}(h_jh_{j+1}b-a)/\tau_j$. Absolute values of these off-diagonals preserve the eigenvalues by diagonal sign changes. This can recover cancellation of neighboring functionals when $h_j h_{j+1} b$ is close to $a$. The exact tiny controls show a 1.33–1.75 ratio of the original simple row-sum squared upper bound to this alternative. That comparison concerns the simple row sums, not the implemented seven-step gain.

## Reproduction and initial evidence

From the workspace root, set `VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1` and run `work/venv/bin/python -B work/cycle81/skeptic/exact.py` and `work/venv/bin/python -B work/cycle81/skeptic/full.py`. The [exact algebra checks](exact.py) exercise every source direction by exact positive semidefinite comparisons, all prefixes of three tiny systems, four extreme real/complex chart controls and 24 separate gain inequalities. See [check.log](check.log). The [assembled tests](full.py) use exact rational full-state midpoint solves with the original integer source table, including $B=((b,b-1),(b+1,b))$ for $b=2^{51}$. The requested direction $(b-1,-b)$ maps to $(0,-1)$ despite products near $2^{102}$.

The [initial log](full.log) shows 31 invalid-data refusals, 162 verified prefixes in the accepted cases and four severe in-domain refusals. These include $A=I+(2^{27}-1)L_{\mathrm{path}}$ at two sites with $N=256$ and $h=1/8$. Its bound is $7.71\,10^{-5}$. An independent [source change](rotate.py) with columns $(V_1\pm V_2)/2$ and corresponding chart rows $D_1\pm D_2$ isolates the smooth and stiff modes. The [development comparison](rotate.log) lowers the same bound to $3.62\,10^{-7}$ while all 256 exact-prefix checks pass. No held data entered any of these tests.

## Final integration

The [updated source checks](lift.py) passed on 800 deterministic two-site pairs. Of those, 640 used shears and 160 retained the original chart. Four additional strongly anisotropic directions gave 768 exact accepted prefix comparisons in [lift.log](lift.log). The [shear log](shear.log) recovered three of the four initial refusals. One schedule with a single $1/512$ halfstep followed by 255 halfsteps of $1/8$ still refused at $1.10\,10^{-6}$. The [final tree test](tree.log) reduced its bound to $4.314\,10^{-7}$ with rationally compared maximum relative error below $8.902\,10^{-13}$. All 898 prefix comparisons in this final test passed. All 31 invalid-data tests refused. The final solver checks and canonicalizes CSR data before selecting a shear. Its plan arrays are read-only by default.

The [controls test](control.py) covers cached and streamed direct marches, the unchecked basis with residual acceptance, and both ParaDiag controls. The chart's split real and imaginary blocks are transposed into the Fortran layout expected by the checker. Both fields are checked before rescaling. Their real and imaginary bounds combine by taking the maximum. All 360 requested prefixes passed exact rational checks on mild and severe two-site paths in [control.log](control.log). Run the three current scripts with the same Python environment as above.

For the tested control revision, use measured total setup, query and release times, explicit retained numeric payload and process peak RSS. Several inherited statistic fields are placeholders, including the ParaDiag factor time and control peak bytes. Use the acceptance flag to count failures. The solver's query work estimate includes the coefficient array, complex scratch, and a conservative estimate for tree buffers. It excludes Python objects, boolean finiteness-test arrays, library workspace and allocator overhead. Trace hashes in the logs distinguish tested revisions. No wall-clock comparison is inferred from the tiny exact controls.
