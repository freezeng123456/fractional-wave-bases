# Independent review of the uniform time sweep

I found no unsupported acceptance on the checked [solver](../../../outputs/WavePairs/wave84.py) path. This conclusion assumes the [C82 arithmetic contract](../../../outputs/FracWave/TRANSFER.md), correctly rounded SIMD FMA in each lane, the [spatial and contour review](../review/REVIEW.md), intact arrays and matching site order. The [test log](check.log) identifies the source revisions. The controls used synthetic inputs and development menu proposals only.

## Modal error

The [kernel](../fasttime/fasttime84.c) computes the same normalized two-word coefficients as C82 once per mode. It rounds each to its high word. For the rotation this costs at most \((1+10^{-10})u\) in spectral norm including the prior coefficient error, with \(u=2^{-53}\). Indeed the perturbation has the form \(d_a I + d_b J\), where \(J(x,y)=(y,-x)\), with norm \(\sqrt{d_a^2+d_b^2}\). This covers a zero or nearly zero diagonal coefficient. The load vector and reciprocal satisfy the same relative allowance. The frequency words need a separate enclosure against the true frequency. The wrapper alone checks only the word ranges and normalized high part. The solver obtains the enclosure from the checked Arb sites and order conversion.

In each scalar or vector update the load product, inner FMA and outer FMA round one vector each. Both components use the same old state. The vector stores interleave the two times of each mode, leaving an odd tail to a single step. For prior state norm \(x\) and exact increment norm \(\ell\), only the last two roundings charge \(x\). Including coefficients, the local error is at most
\[
 (3+10^{-9})u(x+\ell)+u\ell+8\cdot2^{-1074}.
\]
An active prefix has \(S_i>2^{-410}\). The floor is absorbed in the slack of the [time proof](../fasttime/FASTTIME.md). Orthogonal propagation costs at most \((3+2\cdot10^{-9})iuS_i+uS_i\) through step \(i\), using \(x\le(1+10^{-11})S_{i-1}\), which this bound preserves. The extra reciprocal and output multiplication affect only stored displacement. Their charge is below \((2+10^{-9})uS_i\), including \(32768\cdot 2^{-1074}\) in energy units. Thus the stated \((3i+3.1)uS_i\) bound holds for every supported binary64 row. A zero prefix stays exactly zero.

## Dispatch, transfer and floors

The exact integer lift followed by a single correctly rounded conversion adds \(uS_i\) and replaces the kernel's \(S_i\) by at most \((1+u)S_i\), now with the exact scaled row as reference. A coefficient \(c=3N+4.2\) suffices. The tested solver budgets \(12N+6\). Only a schedule consisting entirely of exact halfsteps \(1/64\) can enter this path in fit. If all widths fail, fit retries the entire error check using the compensated \(c=5.1\), stores the selected flag and width, and prepares the corresponding kernel. Other schedules use the compensated path directly. Failed checks or query exceptions supply no certified result.

For \(2K\le1026\) terms the assigned depth \(d\le1029\) includes the local product path and the sequential or balanced combination of partial sums. This requires full binary64 classical reductions, each term used once. The relative synthesis charge is at most
\[
 cu+(1+cu)\gamma_d=\frac{(c+d)u}{1-du}.
\]
The padding \(1+10^{-7}\) covers the denominator and positive evaluation roundoff. The per-row absolute errors enter the dual bound against the true combined response before the norm over time. The real and imaginary parts use the same estimate and add in squared norm. For a uniform schedule the positive cumulative and adjacent sum operator on any prefix of length \(k\) has norm \(\cot(\pi/(4k))<1.27324N\) as in the [earlier review](../review/REVIEW.md). No favorable cancellation of either source is presumed.

An active normalized input entry is at least \(2^{-392}\) since the integer chart divides its numerator by \(2^s\) with \(s\le392\). The first active prefix norm exceeds \(2^{-425}\) by the source singular value floor, \(\tau\ge2^{-13}\) and \(\sqrt{1+h^2H}<2^8\). Per field entry fewer than \(2^{15}\) ordinary linear underflow charges suffice after modal conversion, and power-of-two rescaling costs at most another \(2^{201}2^{-1022}\) in normalized units. Aggregation over rows, both fields, both parts and time costs at most \(\sqrt{4\cdot8192\cdot48\cdot2^{27}}<2^{25}\). The relative total lies below \(2^{-370}\), covered by the separate \(2^{-310}\) guard.

## Independent diagnostics

[check.py](check.py) selected positive and negative radial drift from 8,192 candidate frequencies and checked the exact complex midpoint transfer with 1,440-bit Arb. All 30,700 modal prefixes passed, including the scalar and odd vector tails, extreme perturbations of frequency words, cancellation, delayed tiny input, nearly identical forcing rows and resonant sign forcing. The maximum observed error divided by \(uS_i\) was below 1,083. The largest fraction of the tighter modal allowance was below 0.261.

Direct elimination in physical coordinates with 2,176-bit Arb checked 9,597 full-field prefixes. The integer sources have determinant one and entries near \(2^{50}\). Queries include exact cancellation, components near both history magnitude limits, a zero initial segment, and orders \(23/48,2^{-190},1\). The 1,536-step fast call reached at most \(5.10\cdot10^{-14}\) relative error against \(5.884\cdot10^{-7}\). Deliberately enlarging only the measured cardinal norm bounds by 64 forced all five fast trials to fail. Compensated queries then stayed below \(1.04\cdot10^{-15}\). An enlargement by \(2^{20}\) caused refusal in both branches. These inflations exercise control flow and do not estimate the natural fallback rate. Changing one halfstep by one ULP in a 127-step schedule selected the compensated kernel directly.

Run here with the workspace interpreter.

~~~sh
export TMPDIR="$PWD" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
../../venv/bin/python -B check.py
~~~
