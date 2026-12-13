# Checked direct march for a pair of wave sources

## Working brief

Can a strong direct baseline combine two source columns before each solve, charge conversion rounding and certify every weighted prefix by the same check used on candidate histories? With integer SPD stencils and the reduced binary64 chart, one solve per active step suffices on 24 exact-reference controls. A severe path needs a second residual check, which drops the bound from $6.34\cdot10^{-6}$ to $4.19\cdot10^{-8}$ without repeating the march. A submitted unreduced pair with near-total cancellation correctly causes refusal. Cached factors cost substantially more space than streamed ones. The next comparison should charge both caches and streaming, including chart preparation, complex components, failed attempts, release and peak memory, against a frozen shared-basis plan on fresh grids. A pass covers only the submitted history.

## Interface and hypotheses

~~~python
import direct81
direct81.prepare()
plan = direct81.fit(A,B,h,l,upper,cache=True)
result = plan.evaluate(c)
if result.stats["accepted"]:
    u,v = result.u,result.v
bound = direct81.check(plan,c,u_candidate,v_candidate)
release_ns = plan.close()
~~~

The [wrapper](direct81.py) inherits [the direct march contract](../../cycle79/march/MARCH.md#contract-and-api) for $A$, the time grid, arithmetic and fields. Require an SPD matrix in real CSR with $1\le n\le8192$, at most five stored integer entries per row, absolute row sums $\le2^{28}$, positive finite ordered spectral bounds and $1\le N\le256$. The wrapper checks stencil restrictions and symmetry. The caller guarantees positive definiteness. The check does not use either spectral endpoint. Assume binary64 nearest-even arithmetic, gradual underflow, correctly rounded FMA and square root, nontrapping exceptions, no reassociation and no excess precision. Keep each plan intact.

The two-column load $B$ and normalized history $c$ have shapes $(n,2)$ and $(N,2)$ with magnitudes $\le1$. Use unmasked real binary64 data. The halfsteps satisfy $2^{-20}\le h_j\le16$ and submitted displacement and velocity fields have shape $(n,N)$ with magnitudes $\le2^{160}$. A coefficient $c_{jr}$ can be one correctly rounded conversion of the intended normalized $\tilde c_{jr}$. Require that zeros be exact and $|\tilde c_{jr}-c_{jr}|\le 2e|c_{jr}|$ with $e=2^{-53}$. This follows for the [integer chart](../../../outputs/WaveBlock/chart81.py) since its nonzero normalized dyadics are at least $2^{-392}$. Pass the first two rows of the mapped matrix transposed, then the corresponding imaginary rows if present. The fields returned are Fortran-contiguous and unscaled. The reported bound includes a $10^{-30}$ allowance on nonzero histories for the chart's final power-of-two rescaling. Use the maximum bound over real and imaginary components since squared energies add.

Numerical failure yields a bound above $10^{-6}$ or infinity. A failed candidate is diagnostic only. Structural errors raise exceptions. Use a streaming plan for a stand-alone residual check with no factorization. Leading zero histories require exactly zero fields. For an all-zero history this gives bound zero.

## Candidate construction

Form $f_j=B c_j$ in the same loop as the previous step's state update. With $t=h_j$ and previous state $(u_0,v_0)$, solve once for the midpoint displacement $p$,
$$
 (A+t^{-2}I)p=(u_0+t v_0)t^{-2}+f_j,\qquad
 u=2p-u_0,\qquad v=2(p-u_0)/t-v_0 .
$$
This combines both loads before substitution. Cached mode factors once per distinct halfstep at setup. Streaming mode factors once per consecutive group of active equal halfsteps and releases it immediately after the group. Both use symmetric-mode SuperLU with zero diagonal pivot threshold and MMD_AT_PLUS_A. The [generation kernel](direct81.c) skips leading zero forcing. The stored coefficients used here are proposals for the exact normalized ones.

Every submitted candidate gets the inexpensive residual check. On refusal try the compensated and projected check. If both fail, the direct baseline repeats the march with one compensated residual correction per substitution. It rechecks the returned fields independently. The standalone checker has no solver dependency. Neither certificate assumes accurate factorization or generation.

## Guarantee for each submitted history

Let $x,y$ denote submitted displacement and velocity, with subscript $0$ for the preceding step and initially zero. Put $H=I+t^2A$ and define the exact defects for the intended normalized data
$$
 a=x-x_0-t(y+y_0),\qquad
 d=y-y_0+tA(x+x_0)-2t B\tilde c_j.
$$
By the [energy argument](../../cycle80/apply/APPLY.md#a-tighter-local-energy-enclosure), the squared local error injected by this defect is $a^T A H^{-1}a+d^T H^{-1}d$. Given upper bounds $\delta_j$ on its square root, energy orthogonality of homogeneous steps gives
$$
 D_r^2=\sum_{j\le r}h_j\Big(\sum_{k\le j}\delta_k\Big)^2,\qquad
 L_r^2=\sum_{j\le r}h_j(x_j^TAx_j+y_j^Ty_j).
$$
Thus $\rho=\max_{r}D_r/L_r$ over active prefixes yields a relative error bound $\rho/(1-\rho)$ against the exact history when $\rho<1$. The physical factor two cancels. A zero denominator after activation or a ratio reaching one causes refusal.

### First check

The exact local injected error is at most $\sqrt{\|a\|^2/t^2+\|d\|^2}$. The primary check encloses this expression. Denote by $X,Y,P$ the norms of $x,y,|A||x|$, by $F_s$ the norm of $B_{:s}$, and by $Z=\sum_s |c_{js}|F_s$. For $\gamma_k=ke/(1-ke)$, the computed defects satisfy
$$
 \|a-\hat a\|/t\le\gamma_2((X+X_0)/t+Y+Y_0)+2^{-930},
$$
$$
 \|d-\hat d\|\le\gamma_7 t(P+P_0)+\gamma_4(Y+Y_0+2tZ)+4et Z+2^{-930}.
$$
Indeed, five row FMAs, adding two successive products and one final FMA place seven roundings on each stiffness term. A velocity difference and two force FMAs followed by the stiffness FMA place four on the velocity. Each force contribution uses one rounded $(-2t)c_{js}$, followed by at most three FMAs. The last $4et Z$ pays for the one conversion of each normalized coefficient, even when the two terms cancel. With bars for computed norms the implementation uses
$$
 \sqrt{\widehat{\| \hat a\|^2}/t^2+\widehat{\|\hat d\|^2}}
 +e\left(3(\bar X+\bar X_0)/t+8(\bar Y+\bar Y_0)
          +8t(\bar P+\bar P_0)+16t\bar Z\right)+2^{-380}.
$$
The constants dominate $\gamma_2$, $\gamma_2+\gamma_4$, $\gamma_7$, $2\gamma_4+4e$ respectively. Norm reductions use at most 8192 FMAs and a square root, with relative and absolute allowances $2^{-38},2^{-500}$. The second source adds a positive term of depth at most four. Since $|c_{js}|\le1$ both forcing norm floors together cost less than $2^{-540}$ after weighting. The row underflow and scalar remainders remain within [the primary checker's proof](../../cycle79/march/MARCH.md#why-the-rounded-check-is-conservative). Its energy lower bound, $1+2^{-36}$ local inflation covered by the prefix padding, and two factors of $1+2^{-34}$ for the ratio and final division are unchanged.

### Second check

The [compensated check](sharper81.c) applies the rigorous trial inequality
$$
 d^TH^{-1}d\le\|d-tAq\|^2+q^TAq .
$$
For any $q$ the difference is $\|q-tH^{-1}d\|_{AH}^2$. Up to eight steepest-descent steps propose a trial. A separate sparse product verifies it, and the smaller of this and the unprojected estimates is used. The trial may fail without compromising the upper bound. The scaled displacement contribution always uses $\|a/t\|$.

As in [the single-source proof](../../cycle80/apply/APPLY.md#floating-point-proof-for-the-second-check), accumulate signed terms with TwoSum and product residuals. Let $m$ be the maximum componentwise $|x_i|+|x_{0i}|$, $k$ the analogous velocity maximum, $P_*=2^{28}$ and $b_*=\max_{i,s}|B_{is}|$. Bound absolute term sums for the scaled displacement and velocity defects by
$$
 S=k+m/t+t\left(P_*m+2b_*\sum_s|c_{js}|\right).
$$
The extra force term gives at most 14 high terms and 43 low additions. High partial sums are bounded by twice their absolute term sum plus $2^{-920}$. The recovered tails have total absolute size below $80e$ times that sum plus $2^{-900}$. Thus $\gamma_{43}$ on the low accumulation plus product-tail rounding and the omitted second-order terms cost less than $2^{16}e^2$ times the absolute term sum plus $2^{-880}$ before the final combination. The larger constants here cover both force products. Combining, dividing by $t$ if required and taking joint norms with $\sqrt{2n}\le128$ gives the implemented allowance
$$
 16e\sqrt{\|\hat a/t\|^2+\|\hat d\|^2}
 +2^{25}e^2S+8et\bar Z+2^{-380}.
$$
The term $8et\bar Z$ dominates conversion error $4etZ$ including the norm allowances. It enters additively by the triangle inequality even for a projected trial. All stiffness and quadratic-form computations, the additive floors $2^{-700}$ in the quadratic forms, the $2^{-37}$ dot guard and the two $1+2^{-27}$ ratio pads remain as in the single-source proof. The checking loops require nearest-even arithmetic and gradual underflow. Any submitted nonfinite field, coefficient or out-of-range magnitude gives infinity.

### Scaling

The chart's positive power-of-two scale is in $[2^{-201},2^{240}]$. Rescaling cannot overflow the guarded fields. Any underflow rounding costs at most $2^{-1022}$ per component in physical units. Thus the weighted norm of rescaling errors across any prefix is at most $\sqrt{nN\cdot16(2^{28}+1)}\,2^{-1022}<2^{-993}$. An accepted active prefix has an error accumulator containing at least the $2^{-380}$ floor with a weight $t\ge2^{-20}$. Its exact history norm in normalized units exceeds $2^{-392}$ by the ratio test and reverse triangle inequality. The physical norm therefore exceeds $2^{-593}$. The added $10^{-30}$ comfortably covers the ratio, and one upward binary64 step after adding it covers scalar rounding. Zero prefixes remain exactly zero.

## Work accounting

For each call the setup or query dictionary partitions process CPU nanoseconds among factors, substitutions and state updates, checks and other overhead. Correction time is a subset of solve time. The counters record factor calls, substituted right-hand sides, extra corrections, total checks, compensated retries, remarches and final failures. A remarch takes three substitutions in total per active step, including the failed original march, and can require four checks. Streamed remarches recompute the active groups. The plan returns its release CPU time separately. The primary check needs one scratch column and one sparse pass per step. The second uses four scratch columns and up to ten sparse passes per step.

Estimated factor storage uses $12\,\mathrm{nnz}_{LU}+40n+16$ bytes per resident factor. Query storage includes retained data, both outputs, $64n+24N$ bytes of work allowance and in streaming mode a template allowance and the largest factor. Estimates exclude caller arrays, conversions on noncanonical layouts, language overhead, opaque solver workspace and allocator behavior.

Run the [development controls](test81.py) from the workspace root.

~~~sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 work/venv/bin/python -B work/cycle81/direct/test81.py
~~~

The [recorded run](test81.log) compares exact first-order rational elimination in the **original integer source coordinates** with direct and perturbed candidates. All 24 direct histories pass. Three histories incur a nonzero chart conversion error. Of 96 submitted histories, 80 return finite bounds and 53 pass. Every finite bound covers the exact prefix error and an independent dyadic upper enclosure of the ideal local injection test, with maximum ideal-to-reported ratio below 0.999584. Initial zero corruptions and tiny active prefixes are refused. A deliberate solver fault is repaired by remarching. The unreduced cancellation case demonstrates the need for the chart or independent information on coefficient errors.

A 32-site path with $A=I+(2^{26}-1)L_{\rm path}$, $N=256$, $h=1/8$ and a smooth constant forcing has primary bound $6.344\cdot10^{-6}$ and compensated bound $4.188\cdot10^{-8}$, rounded up. The second check avoids a remarch. With 256 sites and 32 distinct steps on a separate heterogeneous grid the five interleaved post-warmup medians are below. These are development diagnostics, with no held-out evidence.

| Mode | Setup ms | Query ms | Check ms included | Release ms | Estimated query peak bytes |
|---|---:|---:|---:|---:|---:|
| Streamed | 0.361 | 8.005 | 0.060 | 0.001 | 248,728 |
| Cached | 7.400 | 0.837 | 0.056 | 0.104 | 2,106,116 |

