# C84 pre-test protocol

**Question.** Does a repeated conjugate pole pair reduce the cost of reliable fractional wave histories after paying for complex substitutions, refinement, root construction, arithmetic checks and full-field synthesis?

## Sealed inputs and threshold

The independent challenge manifest SHA-256 is `55fd33df2a299c9ae8e169c9bd518971f0e239b1db792a92e0c32ba349d9d97d`. It covers two heterogeneous nonseparable nearest-neighbor integer graph stiffnesses $A_0=512I+L_g$ of absolute row sum at most 2048, nearly dependent source pairs and four histories per grid. Use $A=s A_0$ with $s=1$ on A and $65536$ on B. These are two separate cases. The change in scale is confounded with the change in grid. Take 1,024 implicit midpoint steps, $h=1/64$ halfstep. Return displacement and velocity at every step for orders $1,1/2,7/13,11/12$ respectively. Three histories are real, the fourth complex. The spectral upper Courant proxies $2h\sqrt{s\cdot2048}$ are 1.4143 and 362.039 approximately. They describe the order-one endpoint. This is a narrow high-frequency band with a mass term, not the entire spectrum of an unshifted fine-grid Laplacian.

One setup must imply $10^{-6}$ relative error in the physical discrete energy norm on every prefix for **all** supported orders and histories. An exception, refusal or unsupported error bound is a failure. Record failed trials and all fallbacks. No retuning or changes to the solver after the manifest. A timing comparison requires acceptance and independent verification.

## Arms

Use the existing menu of sampled ellipse proposals in [menu.jsonl](results/menu.jsonl) with separate choices for each scale and method. The search uses only the model band, step schedule and a target of $2.5\cdot10^{-7}$. The continuum check has a budget of $5\cdot10^{-7}$. The remaining allowance covers the spatial and online computation.

- **pair** uses one repeated conjugate pair, one shared complex LU and a checked double-double coefficient recurrence.
- **multi** uses a covering LP with distinct conjugate groups, checked generic Arb coefficients and one LU per group.
- **real** tunes one repeated real pole and the ellipse. This family achieves the real-pole leading optimum on A. No finite-degree optimality is assumed.
- **poly** uses a factor-free integer Chebyshev recurrence with an independently tuned ellipse.

Each uses the same exact source chart, checked cardinal transform and query synthesis. Prefer a uniform-step accelerated mode only when the full estimate with $(12N+6)u$ fits. Otherwise recompute the budget for the compensated time kernel and charge the fallback. Each scale is known before seeing the matrix. Record optimizer CPU separately and add it for a fresh design. Distinguish reusable catalog and fresh-design outcomes. The question concerns the basis mechanism. This is not a head-to-head ParaDiag benchmark.

## Cost and verification

Use the workspace interpreter, single-thread numerical libraries and three new processes per method and grid, in rotated order. Compile relevant kernels per process. Record compile and load separately including wall time. No solver warmup. Measure setup once and three cycles of all four histories, rotating which query starts. Include the first application. Return new arrays and check finiteness. Digest and save unique arrays outside the query clock. Log process CPU, wall time, plan array bytes, factor estimates, peak process resident memory, timing components and every failure. Exclude imports, challenge loading, field logging and independent offline audit. Count compiler wall time separately because compiler child CPU is outside the Python process clock.

For each launch use the setup cost plus the mean whole-query time times the number of queries. Primary estimates use the median of launch setup costs and the median of launch means for the fixed mixture. Compare all arms and report the integer break-even for strict inequality. Also inspect paired launch lines, wall time and the effect of fresh compilation and design. Long reuse estimates extrapolate these lines. If a shorter basis loses on overall cost, revise generation or synthesis before expanding the grids.

Validate distinct outputs by SHA-256. For each history use the first available arm in order pair, poly, real, multi as a direct independent anchor. Use dense dyadic eigenpair verification and a recentered 192-bit Arb midpoint solve with the original integer loads. Retry at 320 bits if unresolved. For the remaining fields use the triangle inequality and extremal eigenvalues on the actual differences to this verified anchor, with direct verification on a failed enclosure. Require exact zero prefixes. All prefixes must lie within each submitted bound. Keep raw records and comparisons on disk.
