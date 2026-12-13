# C86 one-field cache

[Python](fft86.py) and [C](fft86.c) omit the field loop in [C85](../../cycle85/fft/FFT.md). The real impulse table `Y[n,2,N]` now represents a single field, here $p=v+\sigma u$. For the supplied real binary64 tables and history `C[2,N]`, `plan = fft86.fit(Y)` followed by `plan.apply(C)` returns a binary64 $n\times N$ approximation to
$$
P_{it}=\sum_{a=0}^1\sum_{s=0}^t Y_{ia,t-s}C_{as}.
$$

The C85 hypotheses apply unchanged. Require $1\le n\le8192$, a power of two $128\le N\le4096$, and finite component magnitudes at most $2^{200}$. Use valid arrays, intact plans, nontrapping nearest-even binary64 with gradual underflow, correctly rounded square root and FMA, the provided compiler flags, and single-threaded Arb precision changes. The C functions check rounding mode and gradual underflow with a round trip. Native arm64 uses two-lane NEON with explicit FMA. Adjacent sites share a complex transform, with an odd last site paired with zero.

**Enclosure.** The fields in C85 have no common arithmetic except the input transforms and twiddles. Removing one leaves the surviving field's entire operation graph unchanged. The bank stride per pair changes from $4N$ to $2N$ complex SIMD vectors. Each source norm reduction has the same ordering as in C85. Hence its [whole-block proof](../../cycle85/fft/FFT.md#uniform-error-bound) applies directly. With $d=\log_2(2N)$, $t=\lfloor(d-1)/2\rfloor$ and $u_*=2^{-53}$, the quantities indexed only by source are
$$
\begin{aligned}
\overline y_a &=\mathrm{ynorm}[a] \ge \|Y_{:a:}\|_F,\\
\mathrm{coeff}[a]&=(3d+1.1+8.13t)u_*\sqrt N\,\overline y_a,\\
\mathrm{spectral\_err}[a]&=(d-.99+2.71t)u_*\sqrt{2N}\,\overline y_a+2^{-900}.
\end{aligned}
$$
For supplied genuine binary64 upper norms $\|C_{a,:}\|_2\le c_a\le 2^{240}$, the scalar `plan.err([c0,c1])` encloses $\|\widehat P-P\|_F$ via $(1+2^{-40})(\sum_a\mathrm{coeff}[a]c_a+2^{-460})$. The separate spectral bounds enclose errors of the cached transformations. No lower bound on the output appears in this absolute estimate.

Roundoff in forming $Y$ or $C$, spatial errors, and any reconstruction of $u,v$ must be charged separately. For example, an impulse table discrepancy with Frobenius bounds $e_a$ adds at most $\sqrt N\sum_a e_ac_a$ by Young's inequality. Nonzero prefix guarantees must account for future history visible to the FFT. Leading simultaneous zeros are reset exactly. For complex inputs apply two real calls and combine squared bounds.

**Payload.** Retained bank $64\lceil n/2\rceil N$ bytes, norm and coefficient arrays 48 bytes, output $8nN$ bytes. These are half the corresponding C85 quantities. Twiddles, query $16N$ bytes and working buffer $96N$ bytes are unchanged. The sequential peak estimate in `stats` excludes Python, external backing arrays, unrelated caches and compilation. Include additional concurrent arrays separately.

**Development checks only.** Run the three Python scripts in this directory with `../../venv/bin/python -B`. [Exact checks](check86.py) passed 16 integer polynomial cases, including delayed near-cancellation at every length. Worst observed error/bound was below 0.002079. A 200-bit Arb DFT separately checked every cached frequency at lengths 128 and 256, with ratios below 0.102. Eight invalid arrays were refused. See [raw checks](check86.jsonl). Ratios rounded after squaring may print zero by underflow. [Replay](replay86.py) matched the C85 projected spectra, all norm and bound arrays, scalar error and outputs bit for bit in 60 synthetic cases with mixed exponents, source cancellation and reversed strides. Twelve additional invalid calls were refused. [Replay data and source hashes](replay86.jsonl).

At $n=837,N=1024$ the [synthetic probe](bench86.py) retained 27,492,368 bytes including twiddles and estimated 41,205,776 bytes peak payload. Setup took 22.85 ms wall including 2.91 ms CPU for twiddles. Separate compilation and loading took 1.469 s wall. Twelve real apply calls including validation and allocation had median 7.87 ms CPU and 7.90 ms wall under concurrent load. These [raw timings](devperf86.jsonl) exclude external norm evaluation, error checks, reconstruction and PDE setup. They cannot establish solver savings.
