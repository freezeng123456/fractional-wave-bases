# Variable-step fractional waves with a certified choice of output fields

**Use the accuracy check first when only the physical solution is required.** On the held-out alternating schedule, an independently well-conditioned representation needed 192 additional coordinates per spatial history. The solver still certified physical accuracy with no extras. Its median CPU cost per query was 12.31 ms, compared with 17.78 ms using those coordinates and 25.69 ms synthesizing the two fields separately. The compressed algorithms had higher peak process memory.

[Solver](wave87.py) · [Placement](placement87.py) · [Protocol](PROTOCOL.md) · [Freeze](FREEZE.sha256) · [Raw times](results/held) · [Summary](results/summary.log) · [Prefix audit](results/audit.jsonl)

## What the two guarantees mean

The zero-start midpoint equations are those of [C86](../WaveScalar/PROTOCOL.md) with a different positive halfstep $h_j$ allowed in each row. Let $a\le\omega\le b$ bound the spatial frequencies, common across one query. Write $E_w(i)=\sum_{j\le i}2h_j(|v_j|^2+w^2|u_j|^2)$. A common causal representation of squared distortion $D$ satisfies
$$
 E_b(i)\le\|Y_{1:i}\|^2\le D E_a(i)
$$
for every kinematically valid scalar history and every prefix. Inputs obey $u_j-u_{j-1}=h_j(v_j+v_{j-1})$. Each time sends one scalar and may send an extra. The separate solver requirement is that the recovered physical fields have relative error at most $10^{-6}$ in the square root of the true summed energy at every prefix. This allows a larger distortion when verified numerical errors are small.

### Minimum number of extras

Use $h=h_j,\ k=h_{j+1},\ h_{N+1}=0$, incoming $x=u_j-hv_j$, outgoing $z=u_j+kv_j$. Write the row $2h(c|v|^2+e|u|^2)$ on $(x,z)$ with entries
$$
 (A,B,C)=\frac{2h}{(h+k)^2}(c+e k^2,-c+e hk,c+e h^2),\qquad
 \Delta=AC-B^2=\frac{4h^2ce}{(h+k)^2}.
$$

1. Use $(c,e)=(D-1,Da^2-b^2)$, here strictly positive. The minimum of $D E_a(j)-E_b(j)$ for fixed $z$ equals $F_j|z|^2$, where $F_1=C_1$ and $F_j=(\Delta+C F_{j-1})/(A+F_{j-1})$.
2. Switch to $(1,b^2)$. Start with $P_{N+1}=0$. In reverse put $p=P_{j+1}$ and $T_j=(\Delta+A p)/(C+p)$. If $j>1$ and $T_j>F_{j-1}$ add a coordinate on row $j$ and set $P_j=0$. Otherwise set $P_j=T_j$.
3. Emit $y_j=\sqrt{C+p}(z+B x/(C+p))$. On each selected row also emit $\sqrt{T_j}x$. The receiver uses that extra as its incoming state, otherwise it uses the propagated state. Complete the square to recover $z$, then both fields and the next state $\sqrt p z$.

The squared code norm through row $i$ equals $E_b(i)+P_{i+1}|z_i|^2$. Decoding is contractive into the $b$-energy on arbitrary codes, since each incoming state and main coordinate map isometrically to the two outputs and the propagated state. The state vanishes before a reset. For necessity, any ordinary causal row must have nonzero coefficient on the current velocity. One can cancel every later ordinary output up to the next extra. Thus a failed cut forces some extra in that interval. The scan records disjoint intervals and uses one in each. See [proof and restricted eligibility](../../work/cycle87/reset/RESULT.md), [component capacities](../../work/cycle87/reset/SLOTS.md) and [independent growth bounds](../../work/cycle87/independent/RESULT.md).

The algorithm takes linear arithmetic work. The implementation uses monotone fractional-linear updates on a directed 96-bit fixed-point lattice and resolves ambiguous comparisons by integer products on the affected ranges. Exact retries can increase bit cost and work beyond linear. [All 237 checks](results/check.jsonl) agreed with the rational control. The exposed controller requires $D>(b/a)^2$. The more general theorem includes a feasibility check for indefinite budgets.

### How the floating-point guarantee is obtained

Use the [C84 assumptions](../WavePairs/CERTIFICATE.md) for integer stencils and two int64 loads, near-dependence, real or complex binary64 histories, supported exact orders, nearest-even and correctly rounded FMA, conventional matrix products and valid interval computations. The [C87 extension](wave87.py) accepts $1\le N\le768$, $2^{-14}\le h_j\le1/64$, $s=1$ or $65536$, and $A=sA_0$ with the original band $[512,2048]$. It rechecks the scaled ellipse argument on all orders and schedules. On each of 128 arcs with angle bound $\phi$ and per-pair attenuation lower bound $g$, choose enough pairs $m\le256$ to meet
$$
 \log(\mathrm{pre}/\epsilon)-\log R+(N-1)\operatorname{atanh}(\sin(\phi/2))\le m g .
$$
Here $\epsilon=1.5\cdot10^{-7}$, and $\mathrm{pre}$ is the C84 nonuniform prefactor. This uses $\mathrm{sech}\le1$ and at most $N-1$ propagation steps after injection. Proposals come from the repeated-pair catalog and [arc geometry](../../work/cycle85/slabs/SLABS.md). No sampling of orders is required.

Use one common spatial table at all times. Its exact combination of exact scalar trajectories satisfies midpoint kinematics even with errors in the fixed columns. Decoding the exact code for that combination gives the two fields exactly. This avoids amplifying both the analytic error and the spatial table perturbation. For **unstructured** errors from time stepping, forming the signal or multiplication use the largest absolute encoder row-block Frobenius norm $G$ from $\sqrt{2h}(v,a u)$, checked with padding. A [two-step counterexample and arithmetic review](../../work/cycle87/skeptic/REVIEW.md) gives gain 3.894 despite distortion at most two on consistent data. Replacing $G$ by $\sqrt D$ here would be unsound.

Let $E,F$ be the [C82 positive transfer](../FracWave/TRANSFER.md) applied separately to stored column error bounds and column norms in the order bin containing the request. With $u_f=2^{-53}$, rounded product path length $d$, take $T=3N+5$ for the [variable-step rotations](../../work/cycle87/time/VAR.md) or $T=5.1$ for the compensated kernel. The [codec](../../work/cycle87/codec/CODEC.md) costs at most $3.1u_f$ for formation and reports decoder coefficient $\rho$ and absolute floors. Before the implementation's upward padding the compressed budget is
$$
 r=E+G(T+3.3+d)u_f F,\qquad
 \epsilon+r+\rho\big(G(1+\epsilon+E)+r\big)+10^{-12}.
$$
The 3.3 covers formation and cross terms for $d\le1029$. The final reserve covers additive floors, output scaling and both real paths as in the review. For two direct fields use $G=1,\rho=0$ and drop 3.3. Both checks include the exact chart transformation followed by binary64 conversion. In the compressed path the power of two is restored before decoding. All numerical decisions require a passing bound. Failure to establish an ordinary two-field certificate at setup rejects the plan. Unsupported inputs and arithmetic never obtain an unconditional guarantee.

The compressed policy tries one field, then the minimum-extra plan for $D=6$ if needed. Two-field and compensated fallbacks are detailed in the [protocol](PROTOCOL.md). The final integration uses $3N+5$ from the [kernel proof](../../work/cycle87/time/VAR.md) plus a separate 3.3 for encoding. The reviewer checked the compensated solver and the fast kernel separately before integration. Both development paths passed 2,880 prefix checks each. The separate [codec stress test](../../work/cycle87/codec/checks.jsonl) covered 189,333 prefixes.

## Frozen experiment

The [fresh operator](../../work/cycle87/held/NOTE.md) has 456 spatial sites, edge weights between 1 and 190, mass 512 and $s=65536$. Each of the three 384-step schedules was crossed with all three histories and both orders $1,7/13$. All methods used 185 sites and full product width 370. No paths fell back or refused. The extra counts refer to the two orders in that order. Each timing cell is median setup / mean query CPU in ms, with medians over three launches.

| Schedule | Two fields | Distortion six | Accuracy first | Extras at six | Extras for accuracy |
|---|---:|---:|---:|---:|---:|
| Increasing | 207.51 / 29.06 | 92.94 / 14.50 | 75.18 / 14.81 | 7, 0 | 0, 0 |
| Reversed | 89.79 / 33.39 | 99.12 / 17.16 | 79.35 / 14.44 | 0, 0 | 0, 0 |
| Alternating | 98.13 / 25.69 | 91.54 / 17.78 | 71.84 / 12.31 | 192, 192 | 0, 0 |

Accuracy first beat two fields at one query by the median CPU and wall lines. One paired warm launch needed two queries on the reverse grid. Charging full compilation, the median again starts at one but the worst paired wall crossovers were **76, 199 and 175**. These times include large shared-machine fluctuations. Even the common setup and identical execution paths on the reverse grid showed large differences. On the increasing grid the distortion-six method overtook accuracy first at 56 requests on the median CPU extrapolation, with no consistent ranking across launches. The strongest cost evidence is on the alternating grid, where dropping extras reduces the number of synthesized columns from 576 to 384. Counted plan arrays grew from 1.29 to 1.36 MiB. Median peak process RSS was 69.1, 81.4 and 78.1 MiB respectively. Returned fields still occupy the same space.

All **17,280 distinct prefixes** passed, covering 248,832 comparisons with repeated queries. The [audit](audit87.py) directly verified 18 reference trajectories and all field digests. The maximum upper endpoint was $8.546\cdot10^{-13}$. The difference checks pay two factors of 16 to change time weights, so that endpoint is conservative. The largest submitted compressed budget was below $4.58\cdot10^{-7}$. Timings are single-thread CPU measurements on this discrete family. Neither parallel speedup nor optimality for a known spatial spectrum follows. For the latter, [joint projections](../../work/cycle87/law/REVIEW.md) already beat independent modal coding in small exact examples.

From this folder, `python -Bu summary87.py` summarizes existing data. For fresh timings, use an isolated copy with an empty results directory, one numerical thread, and run `bench87.py`, `audit87.py` then `summary87.py`. Keep the sealed campaign intact.
