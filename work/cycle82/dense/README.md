# Verified dense spatial audit for nonseparable C82 waves

## Working brief

Can an independent high-precision audit distinguish a narrow prefix margin on a fully two-dimensional heterogeneous stiffness? The input has the form $A=17I+L$ for an integer weighted graph Laplacian with at most four neighbors. No tensor structure, eigenvalue gap, step ratio or conditioning of the integer sources enters the enclosure. A dyadic modal proposal is checked with exact integer arithmetic. Each supplied order and history gets lower and upper bounds for every prefix. Independent 1,536-bit physical solves on tiny grids agree with all 1,152 tested brackets. Residual refinement can refuse a difficult spectral cluster. Dense cost makes this an offline reference. The decisive use is to compare the frozen solver's own claims against both endpoints on fresh nonseparable loads.

## Contract and use

From the project root, use `PYTHONPATH=work/cycle63/deps:work/cycle82/dense` and `work/venv/bin/python -B`.

~~~python
from fractions import Fraction
from dense82 import Oracle

o = Oracle(A, B, h, bits=192)
upper = o.check(Fraction(7, 13), c, u, v)
lower = o.last_interval[:, 0]
~~~

The real SciPy CSR stiffness accepts integer data or exactly integral floating entries of magnitude at most $2^{28}$, with fewer than $2^{32}$ stored entries. Duplicate sums are accumulated in int64 and checked against the same entry bound. Symmetry, row sums, signs and row sizes are checked after summation. The two integer source columns $B$ have shape $(n,2)$. Supply $N$ positive finite binary64 **halfsteps** $h$, starting from zero initial conditions, an integer or Fraction $0\le\alpha\le1$, and finite float64 or complex128 fields $c,u,v$ of shapes $(N,2),(n,N),(n,N)$. Binary64 data are interpreted exactly. Process-global Arb precision requires serial use within a process.

The exact solution $z=(u_*,v_*)$ follows the implicit midpoint equations in [the temporal audit](../oracle/README.md), with load $Bc_j$ and stiffness $G=A^\alpha$. Each prefix bounds the relative error $\|(u,v)-z\|_{G,k}/\|z\|_{G,k}$ with
$$
\|(a,b)\|_{G,k}^2=\sum_{j=1}^k 2h_j(a_j^*G a_j+b_j^*b_j).
$$
Zero-target prefixes require an exact match or give infinity. Their errors stay in subsequent numerators. A failure to resolve a required inequality raises an exception. The bounds cover the supplied order and history only.

## Independent spatial check

Let $b$ be the bit count, $192\le b\le448$, $d=2^b$. A binary64 symmetric eigensolve initializes integer arrays $U,D$ representing $Q=U/d$, $S=\operatorname{diag}(D)/d$. Corrections project the exactly accumulated residual onto approximate modal axes. Unresolved gaps are treated by local Rayleigh–Ritz steps and dyadic orthogonalization. Small resolved gaps use dyadic updates to limit binary64 mixing with distant eigenvalues. A final polar correction can repair an otherwise exact eigenpair with poor normalization.

Proposal convergence is unnecessary for the proof. The final integer checks and outward Arb square roots give
$$
\delta\ge \|U^TU-d^2I\|_F/d^2,\qquad
\rho\ge \|dAU-U\operatorname{diag}(D)\|_F/d^2.
$$
The code requires $S\succeq I$ and $\delta,\rho<2^{-100}$. The Frobenius orthogonality defect agrees for $Q^TQ$ and $QQ^T$. In a true eigenbasis of $A$, every entry of $A^\beta Q-QS^\beta$ is a corresponding residual element times a divided difference of $x^\beta$, of magnitude at most one on $[1,\infty)$ for $0\le\beta\le1$. Equal arguments give zero defect. This gives a spectral norm bound of $\rho$ for both $\beta=\alpha$ and $\beta=\alpha/2$.

Consequently the distortion and transfer constants in [the temporal proof](../oracle/README.md) remain $\delta+\rho$ and $\rho/\sqrt{1-\delta}$. The implementation inherits its recentered Arb midpoint recurrence, exact rational source cancellation and outward binary64 conversion. It batches the projections $Q^Tu,Q^Tv$ in Arb separately for real and imaginary parts, identifying repeated vectors by their exact bytes. The projection cache lasts one check. Only the most recent modal history is retained, keyed by order and complete force data. The routine imports no solver code.

The proposal may refuse after 12 iterations, on an unresolved block larger than 64, or when a final check fails. Increasing precision cannot guarantee convergence of this proposal. Setup has cubic dense arithmetic and quadratic storage, followed by $O(nN)$ modal history work and $O(n^2N)$ projection work per comparison. The measured fields are `setup_seconds`, `last_seconds` and `last_target_seconds`. The last is included in `last_seconds` and vanishes on a hit. A call to `clear_cache()` releases the retained history.

## Verification

~~~sh
export PYTHONPATH=work/cycle63/deps OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
work/venv/bin/python -B work/cycle82/dense/test_dense82.py
work/venv/bin/python -B work/cycle82/dense/bench_dense82.py
~~~

[Tiny regressions](test_dense82.log) form fractional stiffnesses independently via Acb Rump eigensystem enclosures and solve the physical midpoint displacement equations at 1,536 bits. They cover a nonseparable 3 by 4 stencil, two-weight contrast, repeated eigenvalues at order one, dependent or nearly dependent sources, real and complex fields, extreme halfstep changes and orders near zero and one. Every independent prefix ball lies inside its reported interval.

[The synthetic benchmark](bench_dense82.log) uses a 32 by 31 grid with independently chosen edge weights 1 or $2^{24}$ except for a matching of edges weighted 2919. The signed mode $m_{ij}=(-1)^{\lfloor(i+1)/2\rfloor}$, using zero-based rows, has one opposite-sign neighbor at each vertex. Its eigenvalue is $17+2\cdot2919$. The load $B=(a,2^{54}a+m)$ and $c_j=(-2^{54} f_j,f_j)$ hide this mode in the original columns. An independent 1,024-bit scalar physical recurrence verifies the response along it. The grid is nonseparable. This special solution checks the audit and does not characterize solver behavior on generic loads.

At 192 bits the signed-mode run gave $\delta\le1.65\times10^{-42}$ and $\rho\le2.55\times10^{-40}$. All 576 prefix brackets enclosed independent scalar results. For both real and complex inputs the maximum upper bounds were $9.99000000065\times10^{-7}$ or less and $1.00100000005\times10^{-6}$ or less for perturbations $0.999\times10^{-6}$ and $1.001\times10^{-6}$, respectively. The unperturbed binary64 history had maximum upper bound below $4.43\times10^{-17}$. One setup took 28.34 seconds with 697.8 MiB process peak. The fresh modal target took 0.68 seconds for real and 1.16 seconds for complex data. Median comparison times over three perturbations were 1.54 and 3.13 seconds. These reference timings are independent of solver costs. [The preliminary 600-point log](bench_unbatched600.log) predates batching and uses a different grid size.
