# C85 held-out comparison

The independent input manifest has SHA-256 `7f830ad284d2fed1dfc49eee58c3813d48b224d2aa8bb28ef15a23bee71dc0f5`. It covers a new nonseparable heterogeneous integer graph operator, nearly dependent loads and six histories. The input generator, the three methods and the audit are separate. Freeze all choices before reading the grid. No retuning after opening the input.

## Test

Use $A=65536 A_0$ with base spectral band $[512,2048]$, two integer loads, 1,024 midpoint steps with $h=1/64$, and each of the six histories at both orders $1$ and $7/13$. The two orders sample a stiff band and the interior of the order interval. Histories include complex inputs, high contrasts in time and near-cancelling directions. Each successful call must certify relative physical energy error at most $10^{-6}$ at every prefix for this discrete problem. Require exact initial zero prefixes.

All methods use the same pre-existing C84 conjugate-pair design for the band. The single-table control uses [C84](../WavePairs/PROTOCOL.md) with its checked accelerated time sweep. The second method uses four nested tables from one orbit. The third adds two cached response spectra, one for each requested order. Use 16 exact order intervals and pair fractions $.45,.65,.82,1$. Every spatial table used in an output row must include its full time dependence from zero start. For cached convolution, always use one complete impulse rule for the entire horizon. Permit up to two prefix calls per history, with two real FFT applications per call for complex inputs. A failed split uses the direct nested method and its full cost is charged. Failed setup or query checks count as failures.

## Measurement

Use three rotated launches per method, with a fresh process and single-thread libraries. Compile selected kernels separately. No warmup. Time one construction including all tables, checks and both spectra where applicable, then two cycles of all twelve requests in rotated order. Include all per-call choices, arithmetic, fallback and full output. Store one SHA-256 digest for each field pair outside the query clock. Record CPU, wall, compiler wall time, peak resident memory, retained array estimates and component costs. The common pre-existing menu construction cost cancels. Keep the C84 search cost available for a fresh application. Exclude imports, data loading, logging and the independent offline audit.

Primary comparison uses median process CPU for setup and median of per-launch mean query times. Compute strict integer crossovers under the balanced workload, report launch sensitivity and wall estimates with and without compiler time. Also inspect per-order results, calls and fallbacks to locate losses. A whole-mixture estimate applies when the same orders continue to recur. Startup cost for both spectra is charged even if few queries follow.

## Audit

Independently replay all measured calls by digest. If replay is different, withhold the accuracy claim for that field. For each of the twelve order and history pairs, verify the single-table output directly using the C84 dyadic modal residual and recentered 192-bit Arb time-domain oracle. If the control failed use the first successful method. Increase to 320 bits if unresolved. Use the [same verified difference inequalities](../WavePairs/README.md) for the remaining outputs. Check every reported prefix, including exact zero targets. Repeated identical outputs count once for distinct checks and once per call for coverage. Retain prefix intervals, stage costs and failures. A failed audit is a result and must not be tuned away.
