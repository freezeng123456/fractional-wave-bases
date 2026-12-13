# Independent 16-step replays after an affine prefix scan

[blocks86.py](blocks86.py) and [blocks86.c](blocks86.c) implement an
optional decoder with the [serial decoder's](DECODE.md) input contract,
API, arithmetic assumptions and exact contraction. Use `blocks86.coeff`
for this implementation. In the same pair norm, for every prefix,
$$
 \|(\widehat v-v,\sigma(\widehat u-u))\|
 \le 112\cdot 2^{-53}\|P\|+2^{-1022}.
$$
Zero prefixes stay zero. As for the serial code, charge upstream errors
and any physical energy conversion separately.

## Work and dependence

Set $B=16$, $K=\lfloor(N-1)/B\rfloor\le95$, $A=r^B$. For $1\le i\le K$,
the endpoint of the $i$th complete block obeys
$$
 q_{iB}=Aq_{(i-1)B}+z_i,\qquad
 z_i=\sum_{j=1}^B(-b r^{B-j})p_{(i-1)B+j}.
$$
Each dot product is independent. All entries of the 16 dot weights
and six powers $A^{2^k}$ are rounded directly from exact fractions once
per distinct $\sigma$, subject to a 128-entry cache.

For the inclusive Brent–Kung scan store $z_i$ at index $i$ and zero
at index 0. On the upsweep for $d=1,2,4,\ldots$ with $2d\le K$, update
each multiple $i$ of $2d$ by $z_i\gets A^d z_{i-d}+z_i$. Each updated
entry now summarizes the last $2d$ blocks ending at $i$. On the downsweep
traverse these $d$ in reverse and use the same formula at
$i=3d,5d,\ldots\le K$. Here $i-d$ already stores a prefix, and $i$
stores the last $d$ blocks. Index $d$ is already complete. This proves
the prefix invariant by descending induction. At any level the read
neighbors and writes are disjoint. The scan uses fewer than $2K$ FMAs
for $K>0$, in at most 12 levels. Each 16-step replay starts from its
own computed prefix and is independent of all other replays.

Per row the total work is $O(N)$ and the arithmetic depth is
$O(B+\log(1+N/B))$. The NEON path has at most 5 arithmetic stages for
the dot, 12 for the scan, 15 for the local recurrence, one FMA for
$\xi$ and two for conversion, totaling at most 35. The scalar path
has at most 46. This describes the numerical dependence graph with
coefficients provided, excluding input validation, loads, stores and
shuffles. The C code runs on one CPU thread and uses SIMD across
adjacent time blocks. No multicore speedup is inferred.

## Forward error

Use $e,m,\rho,b$ as in [DECODE.md](DECODE.md), and let $L=\|P\|$ on
the chosen prefix. Model each rounding, including that of a possibly
subnormal power, by $x(1+\delta)+\zeta$ with $|\delta|\le e$ and
$|\zeta|\le m$. All statements below concern only the dependency graph
of the chosen outputs. The last partial block never depends on future
data.

First bound raw magnitudes. Every rounded coefficient has magnitude
at most one. At most 16 terms enter a dot, at most 95 disjoint blocks
enter any scan entry, and each input path has at most 16 dot operations
and 12 scan operations. Thus all dot and scan intermediates are bounded
by $16\cdot95(1+e)^{28}(L+1)$, using the unit slack for additive
rounding. Up to 16 local updates with $|p_j|\le L$ then keep all
magnitudes under $2^{13}(L+1)$, including reconstruction. This is
well below overflow since $L\le2^{212}$.

Expand each computed $\widehat\xi_j$ using the displayed rounding model.
At each rounded coefficient multiplication place $\zeta$ times its
actual operand into the additive remainder. Ignoring all additive
remainders temporarily, a previous input contributes its exact weight
$-b r^{j-1-k}$ for $k<j$, multiplied by a product of factors
$1+\delta$. There is only one path per input because every scan merge
joins disjoint contiguous time intervals. Count at most

* 17 roundings for a weight and its path through a dot,
* 24 for the 12 levels including each rounded power and FMA,
* 30 for propagation through up to 15 local updates,
* one for the final FMA producing $\widehat\xi_j$.

An input inside the replay instead enters through the rounded coefficient,
product and first state FMA, then crosses at most 14 later updates. Thus
72 is a valid common limit for all past inputs. The current input has
just the rounding of $r$ and the final FMA. Since
$(1+e)^{72}-1\le73e$ and $(1+e)^2-1\le2.01e$, the shift triangle
inequality and $b/(1-\rho)=1+\rho\le2$ bound this part of the error by
$$
 [73(1+\rho)+2.01\rho]eL\le148.01eL .
$$

For each output there are fewer than 4096 additive rounding sites,
counting one occurrence per use of a rounded coefficient. The 95 dots
use at most $95\cdot32$ sites, the at most 94 internal merges in one
output's tree use two each, and the local calculation uses at most
$15\cdot4+2$ more. Each additive remainder is at most
$2^{13}m(L+1)$ and propagates with factor at most $(1+e)^{72}<2$.
Hence the aggregate norm before conversion is bounded by
$$
 X=\|\widehat\xi-\xi\|\le148.01 e L + 2^{38}m(L+1)
$$
using $\sqrt{nN}\le2^{12}$. The same reconstruction as in DECODE.md
costs at most
$3.01eL+(1+3.01e)X/\sqrt2+(\sigma+3)\sqrt{nN}m$.
This is below the stated bound, including the additive part multiplied
by $L$. The argument permits rounded powers equal to zero.

## Synthetic measurements

From this directory run `../../venv/bin/python -B block_check86.py` and
`../../venv/bin/python -B block_cost86.py`. No held inputs were used.
[Repeated calls](blockcost.jsonl) were timed as in DECODE.md. Compilation
and loading took 1.906 s. The first call per shape includes fresh table
generation. Output storage is $16nN$ bytes. Including contiguous input,
one table and one row's scratch space costs $24nN+944$ bytes before
Python, allocator, prior cached tables and any caller-owned copies.

| n | N | $\sigma$ | First wall ms | 10th percentile | Median | 90th percentile | Median kernel CPU ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 800 | 1024 | 2048 | 5.75 | 1.97 | 2.67 | 4.67 | 2.38 |
| 801 | 1535 | 16384 | 21.60 | 3.22 | 5.11 | 10.31 | 4.60 |

These are 41-call samples on an arm64 VM under varying load. They do
not establish a speed difference against the serial kernel.

[Independent checks](blockchecks.jsonl) tested 1,287 exact rational
and 219,596 140-digit decimal row prefixes against the original midpoint
equations. The largest observed error divided by
$\sqrt{({\tt rel}\,L)^2+{\tt floor}^2}$ was 0.0376 or less. Across four
scales, separate calls for every prefix length from 1 through 1536
agreed elementwise with the corresponding prefix of the full output.
