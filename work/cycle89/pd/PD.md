# C89 causal ParaDiag control

[Python plan](control89.py) · [Mode solves](ldl89.c) · [Development check](smoke.py) · [Final development log](final_smoke.log)

The plan accepts the scaled order-one matrix, two int64 source columns and a real two-column history. It applies the [C81 dyadic chart](../../../outputs/WaveBlock/chart81.py), generates both fields and calls the [C81 physical residual check](../../cycle81/direct/DIRECT.md). A failure of both primary and compensated checks raises an exception. Only a passing query has a prefix certificate. Assumptions, including the initial zero state and rounding of source coefficients, follow C81. The order-one campaign has at most 256 halfsteps. No estimate of spectral accuracy is relied upon for acceptance.

## Uniform grid

Put $J=\left(\begin{smallmatrix}0&I\\-A&0\end{smallmatrix}\right)$, $D=(0,B)^T$ in block notation, $G=(I-hJ)^{-1}(I+hJ)$ and $F=2h(I-hJ)^{-1}D$. The impulse matrix at lag $j$ is $G^jF$. With wrap $\alpha=2^{-13}$, $\rho=\alpha^{1/N}$ and $q=\rho e^{-2\pi i k/N}$, let $S=(I-qG)^{-1}$. Set
$$
 a=(1+q)^{-1},\quad \mu=(1-q)a/h,\quad d=1/h-\mu,\quad X=(\mu I-J)^{-1}.
$$
Then $SF=2aXD$ and $S=a(I+dX)$. Each independent block uses three solves with the same shifted matrix $A+\mu^2 I$ on two right-hand sides. Real data require only $\lfloor N/2\rfloor+1$ such blocks.

The inverse DFTs of $SF,S^2F,S^3F$, divided by $\rho^j$, add up the lag terms $\alpha^r G^{j+rN}F$ for $r\ge0$ with weights $1,m+1,(m+1)(m+2)/2$, respectively, where $m=j+rN$. Combine the three sums with coefficients
$$
 \frac{1}{2N^2}\left((j+N+1)(j+2N+1),-(2j+3N+3),2\right).
$$
The resulting weight is $(1-r)(2-r)/2$, which cancels the first two wraps. The total impulse operator is $G^j[I+\alpha^3G^{3N}(I-\alpha G^N)^{-3}]F$. Since $G$ preserves energy, the exact-arithmetic relative error in every nonzero prefix norm is bounded by $(\alpha/(1-\alpha))^3$. This follows by factoring the common commuting error operator out of every row. The same statement does not cover floating-point error, so the candidate is checked independently.

Cache a length-$2N$ FFT of the resulting causal impulse. At query time split immediately before a forcing amplitude larger than 128 times the first nonzero amplitude in its current segment. Convolve each segment by zero-padded FFT starting at its own activation time. Earlier prefixes receive exactly zero from later segments. Within a segment the physical residual check guards FFT contamination. Separate delayed jumps are charged as additional transforms.

## Moderate nonuniform grid

Use the third-order [C80 causal Laurent construction](../../../outputs/WaveShift/pd80.py). For the root proposal take $g=\sqrt{h_{\min}h_{\max}}$, $b_j=(g-h_j)/(g+h_j)$, $q=e^z$ and $\mu=\tanh(z/2)/g$. Each Cayley factor is $(q+b_j)/(1+b_jq)$. Fit the unit-circle phase by Newton using the continuous argument $N\phi-2\sum_j\arg(1+b_j e^{i\phi})$. Then damp in the real direction with the phase derivative and polish by Newton in $z$. Failed quality gates, a step ratio above five or $N<32$ select the C80 dense generalized eigenproblem. A failed root computation can refuse a setup. The design cost is included.

The three resolvent powers are contracted against the Laurent coefficients at setup. At query time each frequency carries an independent causal recurrence through the two forcing columns. A tiled real matrix product then recovers both physical fields. Changing the grid always requires a new plan.

## Work accounting

One real SuperLU seed supplies a symmetric minimum-degree permutation. The C helper precomputes the exact symbolic lower pattern and the indices for a right-looking symmetric $LDL^T$ update. Each worker refactors values independently at its assigned complex shifts, reusing one factor for three double-RHS solves. There is no pivoting claim. The seed factor, symbolic phase, all mode solves, transfer maps, source transformation, field construction, rescaling and checks are timed. The supplied executor partitions frequencies during mode solves and partitions spatial slabs or time rows during field recovery. BLAS and each FFT call use one thread. The primary residual pass is serial.

The plan and result dictionaries give elapsed nanoseconds under `wall_ns` and process CPU nanoseconds under `total_ns`. Array byte counts are estimates excluding allocator, native library workspace, interpreter state and temporary expression overhead. Process peak RSS must be measured by the launcher. [Development log](final_smoke.log) uses the already public C87 spatial operator at 456 sites, two workers, $N=64,256$, constant $h=1/64$ and a geometric grid running to $1/256$. All twelve histories passed the primary check. The largest bound was $6.51\cdot10^{-8}$ rounded up. The initial [development log](smoke.log) predates the phase-based root proposal. Neither is held-out timing evidence.
