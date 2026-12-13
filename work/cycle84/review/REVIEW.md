# Independent C84 check

I found no unsupported floating-point acceptance on the checked path of [wave84.py](../../../outputs/WavePairs/wave84.py) under the stated storage, BLAS, arithmetic and Arb assumptions. The real-shift branch needed a revised intermediate estimate. [REAL.md](../real/REAL.md) now includes that change. The certification covers the accepted discrete histories. It requires intact plans, the same pair menu and column ordering in both parts of the transform, and a valid spectral enclosure. The fit here checks the latter by diagonal dominance. Calling the lower-level routines separately still requires the caller to match those inputs.

## Spatial kernels

In [kernel84.c](../kernel/kernel84.c) the real and imaginary residual components are the residuals of the two real block equations combined as \(r_U+p r_C\). This checks the **sum** of the substituted vector and its correction while preserving the two words. The factor \(1/v\) is charged when converting the imaginary residual to an error in the real equation. It is bounded by 100 in this contract. Old residuals rotate isometrically in \((C,tU)\). A raw error in \(U\) is handled through the bounded product \(t\sin\delta\), which has a finite limit even at the upper endpoint. The cumulative charges in [kernel84.py](../kernel/kernel84.py) use the previous raw error before adding the new one, as required.

The complex branch forms the sparse diagonal difference exactly before multiplication, so its absolute row sum is at most 1536. The real-shift branch inherited from C82 uses a separate term \(-512x\), giving a sum of magnitudes at most \(2560X\). Hence its normalized bound is \(5X/3\), exceeding the old \(1.001 X\). The revised coefficient \(4000e^2 X\) covers division and accumulation, and \(2048(4.01)+8000<65536\) preserves the existing final guard. In the real polynomial branch the signed floor division, range check and final conversion are consistent with the stated integer recurrence.

The fast pair transform uses the real part of the first amplitude and imaginary part of the second. The unscaled spatial columns require both factors \(4u\) and \(4u|p|^2\) in their respective coefficients. The exact seed magnitudes are bounded by \(2/m,8/m\), so the local complex product allowance \(64e^2\) accumulates to less than \(600e^2<2^{-96}\) with the initial split errors. This preserves the entrywise accuracy required by the C82 cardinal assembly. The [generic pair transform](../pair/PAIR.md) also has a normalized option. That option requires separately normalized spatial columns and radii and is unused here.

## Ellipse acceptance

For \(z=R e^{i\theta}\), \(\zeta=C-D(z+1/z)/2\), let \(M=D(R+1/R)/2\), \(W=D(R-1/R)/2\) and \(d=C-M>1\). On the upper parameter semicircle the real part and modulus of \(\zeta\) increase since the derivative of the squared modulus is \(2\sin\theta(CM-D^2\cos\theta)\). The sine increases only up to the midpoint. The two initial arcs in [ellipse84.py](../../../outputs/WavePairs/ellipse84.py) and their descendants respect this split.

Each scale gives \((z-a)/(1-az)\) with \(a=(p-1)/(p+1)\). Across a conjugate pair one can swap the denominators. The squared modulus of the resulting individual factor is
\[
 1+(R^2-1)(1-|a|^2)/|1-\bar a z|^2 .
\]
The code takes an upper bound on that denominator separately for each sign of the imaginary part. The free factor supplies \(\log R\) in the total log gain \(G\), so \(1/|P(\zeta)|\le 2e^{-G}/(1-R^{-2})\). At a rational pole the reciprocal has a removable zero. The Cauchy formula for interpolating a constant vanishes in the error expression because the denominator has degree at most the interpolation degree.

For scale \(s\) use the difference of the two physical midpoint solutions in that formula. In the coordinates \(((s\zeta)^{\alpha/2}u,v)\) the propagator is normal. The insertion resolvent has norm at most \(\sqrt2\) since \(|\arg (s\zeta)^{\alpha/2}|<\pi/4\). Along the straight segment from \(\lambda\) to \(\zeta\) the derivative of \((sx)^\alpha\) has modulus at most \(\alpha s^\alpha d^{\alpha-1}\). Dividing by the smaller frequency for the input and output energy changes gives at most \(\sqrt{s/d}\). Prefix summation and the adjacent inputs cost at most \(N h_{\max}(1+\sqrt{h_{\max}/h_{\min}})\) by factoring the weighted triangular sum and the adjacent sum separately. The length divided by \(2\pi\) is at most \(M\).

For \(s=1\), the propagation gain is largest at order one and the local largest halfstep because \(h^2|\zeta|\le1\). For \(s=65536\), put \(q=\alpha\log(s|\zeta|)/2\). The bound uses \(\sin(\alpha|\arg\zeta|/2)\le q|\arg\zeta|/\log(s|\zeta|)\). The maximum of \(q/\cosh(q+\log h)\) occurs at the unique root of \(q\tanh(q+\log h)=1\) above \(-\log h\). The checked bracket bounds the numerator above and the denominator below. In either branch the exact argument of atanh is at most \(1/\sqrt2<0.72\), validating the wide-box fallback.

## Long histories

For the C82 [time proof](../../cycle82/temporal/TEMPORAL.md), the new maximum sum of absolute increments is 48, so the inductive state limit becomes 96. The same local bound \(2^{22}e^2 S_i\) over at most 1536 steps gives accumulated error below \(2^{33}e^2 S_i\). The final conversion and cast still fit \(4eS_i\). At the scaled spectral ceiling \(2^{27}\), aggregation of linear underflow over both fields and real and imaginary parts costs at most \(\sqrt{4\cdot8192\cdot48\cdot 2^{27}}<2^{25}\). The C82 additive guard therefore remains sufficient.

For equal halfsteps let \(S\) denote the strict backward shift. The uniform estimate uses
\[
 \|(I+S)(I-S)^{-1}\|_2=\cot(\pi/(4N))<1.27324N .
\]
Indeed maximizing the squared ratio \(\|(I+S)x\|^2/\|(I-S)x\|^2\) is equivalent to maximizing \(x^T(S+S^T)x/x^T(I+S^TS)x\). The generalized eigenvectors have entries \(\sin(j\theta)\), \(1\le j\le N\), for the \(N\) roots of \(\cos(N\theta)=0\) in \((0,\pi)\). Their eigenvalues are \(\cos\theta\). In the unequal case the two cumulative sums add at most 3072 rounded additions along a path in the positive gain check, well inside the relative guard.

## Independent controls

[local.py](local.py) bypasses the sparse solver and injects arbitrary high and low words. A five-entry stencil with both endpoints in its spectrum stresses the sparse product. Exact fractions check the squared norms of both real and imaginary equation residuals, both state errors and both stored output errors. [All 864 inequalities](local.log) passed, including subnormal, cancellation and corner-pole inputs. The largest observed use of a local radius was about 0.9999999851. Three nonfinite or oversized correction proposals were refused.

[wavecheck.py](wavecheck.py) checks the full returned arrays against independent physical midpoint elimination at 2560-bit Arb precision. The integer load matrix has determinant one with entries near \(2^{51}\). Complex forcing cancels products near \(2^{102}\) to a unit input before scaling. Both endpoints are present. The [results](wavecheck.log) cover every prefix, including exact zero starts. The maximum relative error was below \(7.95\times10^{-16}\) against \(4.973\times10^{-7}\) for the scaled 1536-step schedule at order \(12/25\). For 128 varying halfsteps at order one the maximum was below \(5.84\times10^{-16}\) against \(3.04\times10^{-8}\). A deliberately insufficient one-pair proposal was refused for each. These are development diagnostics. They use no held data and establish no performance comparison.

Run from this directory with the workspace interpreter. Each log includes hashes of the implementations inspected.

~~~sh
export TMPDIR="$PWD" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
../../venv/bin/python -B local.py
../../venv/bin/python -B wavecheck.py
~~~
