# One complex solve for two real fractional wave columns

On a held-out 1,035-site heterogeneous grid at an order-one Courant proxy of 362, a repeated conjugate pair cut the table to 189 columns per source, versus 213 with a real shift and 256 with polynomials. Against the polynomial plan it crossed over at **three queries** on median CPU time with a prepared menu. Charging a fresh search moved that to **twelve**. Paying for compilation instead moved it to **fourteen** on wall time. The other grid gave inconsistent launch-level rankings. These results support using a repeated pair selectively.

[Derivation and assumptions](CERTIFICATE.md) · [Solver](wave84.py) · [Frozen protocol](PROTOCOL.md) · [Cost and verification summary](results/summary.log) · [Previous rank result](../WaveOrder/README.md)

## Mechanism

The problem is $u'=v,\ v'=-A^\alpha u+B c$ with zero start, midpoint steps and a new fractional exponent and history on each query. With a real spectral interval, real shifts concentrate interpolation nodes near one edge. Conjugate pairs move the concentration into the band. The [design search](design84.py) tunes an ellipse and pole location. The [acceptance test](ellipse84.py) separately verifies each arc in Arb. It compares the growth of the time propagator to the log magnitude of a Blaschke product on that same arc. Subtracting the target history inside the contour integral removes a small-distance factor and controls all combined modal forces.

One complex substitution per source, followed by one residual correction, produces two real rational basis vectors. The [coefficients](../../work/cycle84/pair/FAST.md) follow by advancing a checked rotation at each cardinal site. Both the stored response table and the returned fields are real for real data. A [uniform-step time kernel](../../work/cycle84/fasttime/FASTTIME.md) uses compensated rotation parameters and ordinary FMA updates with a full-horizon charge. The [source chart](../WaveBlock/chart81.py) handles cancellation before forming the two forcing rows. The [spatial](../../work/cycle84/review/REVIEW.md) and [time](../../work/cycle84/fastreview/REVIEW.md) reviews include targeted failures and a forced fallback. The earlier spatial review preceded acceleration of the time kernel and splitting compiler preparation for the real controls.

## Matched-accuracy experiment

Both grids have a positive mass term and heterogeneous nearest-neighbor graph weights. A has 527 sites and normalized spectrum in $[512,2048]$. B has 1,035 sites and a band scaled by 65,536. Each plan returns both nodal fields for 1,024 steps with $h=1/64$ and two nearly dependent sources. The query mix is three real histories and one complex history at orders $1,1/2,7/13,11/12$. The two bands have the same spectral ratio. Their grids and loads also differ. A single setup bounds every supported order, direction and time prefix in relative physical energy at $10^{-6}$. These are full-field discrete solves on a single machine. Distributed scalability, the whole spectrum of an unshifted wave operator and time-discretization error are outside this comparison.

| Grid and method | Columns per source | Factors | RHS substitutions incl. correction | Setup CPU ms | Query CPU ms | Plan / peak MiB | Bound at most |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · repeated pair | 275 | 1 | 548 complex | 129.6 | 86.0 | 2.22 / 117.23 | $5.66\,10^{-7}$ |
| A · polynomial | 355 | 0 | 0 | 97.2 | 107.4 | 2.86 / 129.47 | $5.46\,10^{-7}$ |
| A · repeated real | 330 | 1 | 1,316 real | 169.4 | 99.0 | 2.66 / 125.23 | $5.20\,10^{-7}$ |
| A · multiple pairs | 263 | 27 | 524 complex | 800.6 | 87.8 | 2.12 / 114.80 | $5.68\,10^{-7}$ |
| B · repeated pair | 189 | 1 | 376 complex | 191.1 | 112.6 | 2.99 / 138.03 | $5.86\,10^{-7}$ |
| B · polynomial | 256 | 0 | 0 | 107.9 | 145.8 | 4.05 / 144.91 | $5.66\,10^{-7}$ |
| B · repeated real | 213 | 1 | 848 real | 197.2 | 120.2 | 3.37 / 139.53 | $5.65\,10^{-7}$ |
| B · multiple pairs | 185 | 25 | 368 complex | 606.5 | 115.0 | 2.93 / 137.58 | $6.05\,10^{-7}$ |

The proposed pair used 137 and 94 repeated conjugate pairs respectively, with one factor reused throughout each orbit. Half the listed substitutions were corrections. Storing sites in Arb, Python objects and transient workspaces is excluded from the plan-array count. Peak is process resident memory including logging. The largest single factor storage estimates were 0.21 and 0.47 MiB for the repeated pair. The [A](results/cost0.json) and [B](results/cost1.json) records contain all launch lines, per-stage timings, independent-search costs and pairwise crossovers. The [process files](results/held/) retain the checks, trial widths and call counts.

### Where sharing loses

- Median setup and query CPU times give strict pair-versus-polynomial crossover at two requests on A and three on B. On A two of three matched launches instead favored the polynomial method at every count. On B the paired thresholds were two, six and three. Against a repeated real pole, median CPU lines favored the pair from the first query on both grids. The real pole won at longer reuse in two launches per grid. Three launches do not support a universal speed claim.
- If each application pays the full search, the repeated pair needed 266.1 and 317.6 ms of additional CPU. Polynomial selection took 12.1 and 14.7 ms, real selection 21.8 and 48.4 ms. Estimated pair crossover against both controls then occurred at **16 and 35** requests. These search values are individual recorded costs, separate from repeated application timing.
- With a prepared menu, median warm wall-time crossover against polynomials was seven and three. Fresh compilation per process increased these thresholds to 79 and 14. Compiler children are included in wall time. A cold run on A had no median interval where the pair beat all arms, since multiple pairs overtook it at 13. Long-horizon crossover lines extrapolate noisy measurements.
- Adding many distinct complex pairs saved only twelve and four columns. On B checking the contour and constructing generic sites consumed about 177 and 250 ms. For the repeated pair these costs were about 6 and 9 ms. Full-field synthesis still took about 79 and 107 ms of the repeated pair's mean query time. This is the next target.

## Independent verification

All 24 process launches succeeded. None fell back to the compensated time sweep. The [independent audit](audit84.py) checked **32,768 distinct prefixes**, corresponding to 294,912 comparisons with repetitions. On eight repeated-pair outputs it directly checked the original load equations using a [dyadic eigenspace residual and a 192-bit Arb recurrence](../../work/cycle82/dense/README.md). The [local adaptation](dense84.py) allows graph row sums at least 17. The largest direct relative upper endpoint was $1.858\,10^{-14}$. For the other 24 outputs, verified physical differences from the direct anchor gave upper endpoints below $8.065\,10^{-14}$. No claim of sharpness follows from the large safety margin.

Specifically, if $P$ is the anchor and $X$ the exact target with $\|P-X\|\le a\|X\|$, then the relative error of $Y$ lies between
$$
 \max(0,(1-a)\|Y-P\|_L/\|P\|_H-a)
 \quad\text{and}\quad (1+a)\|Y-P\|_H/\|P\|_L+a .
$$
The subscripts replace the squared displacement energy weight by the lower and upper endpoints of the powered band. Uniform time weights cancel. Exact zero prefixes must match. For the other prefixes the code checks a denominator floor of $2^{-210}$ and component cap $2^{220}$. Ordinary binary64 reductions of at most 8,192 positive terms followed by at most 1,024 time sums cost less than $10^{-10}$ relatively, with $10^{-6}$ padding. Absolute underflow of those sums contributes less than $2^{-255}$ after the square root and division under these guards. Direct verification replaces an inconclusive comparison.

[A prefix intervals](results/audit0.jsonl) · [B prefix intervals](results/audit1.jsonl) · [Audit log](results/audit.log) · [Launch log](results/run.log)

## Reproduction

The [72-file manifest](FREEZE.sha256) hashes to `7c04d142d3ae4ef6fb8f5f6858eca5ae7d3f3f5a991ca84c076b3cfdd872aaec`. The initial driver [stopped before any worker launched](results/initial/launcher_missing_import.log) because its parent lacked a pathlib import. [launch84.py](launch84.py) supplies that name. The [launcher hash](LAUNCH.sha256) and original frozen code are preserved. In a separate copy, from this directory with numerical libraries restricted to a single thread, run `python -Bu launch84.py`, then `audit84.py` and `summary84.py` with the same interpreter. Existing process records are skipped.
