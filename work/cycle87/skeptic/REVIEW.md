# Independent C87 floating-point audit

I found no unsupported acceptance in the [codec](../codec/CODEC.md) or its composition in [wave87.py](../../../outputs/WaveReset/wave87.py), conditional on their stated arithmetic and array assumptions and the earlier spatial, temporal and interpolation enclosures. I checked the C and Python paths and ran [three controls](probe.py). The [log](probe.jsonl) records source hashes. No held-out data entered this audit.

## A false shortcut

Use $h=(2^{-14},1/64)$, $a=b=1$, $D=2$. The exact planner needs no resets. Writing $t=h_1,k=h_2,p=2k/(1+k^2)$, the first-prefix distortion is $1+p(t+k)^2/[2t(1+t^2)]<2$, and terminal distortion is one. But an independent displacement error $u=(1,0),v=0$ gives first-prefix code norm divided by $L_1$ equal to **3.893968578**, exceeding $\sqrt D$. Its squared gain is the exact rational in the log. The actual caller uses $G=4.028085790$ on unstructured errors here.

## Kernel

* I checked the positive factor expressions against square completion, including the signed feedback. The only sensitive subtraction is covered by $g(1+b^2hk)\le1$. The double-double local and logarithmic propagation allowances leave margin for the final relative $1.01u$ and the separate absolute feedback allowance. No nearly zero feedback needs a relative bound.
* The cap comparison masks sign and rejects NaNs, infinities and oversized values. The Python grid and history limits protect all C indices including the fixed forward buffer. Multiplication by the largest stored encoder coefficient stays below $2^{234}$ before summing. Scaled decoder columns are orthonormal, so even with coefficient and FMA errors a scalar state is bounded by $2^{214}$ and physical coefficients by $2^7$. C entry points alone omit the Python shape and factor preconditions.
* The prefix must include the extra coordinate for **each** reset in it. Slicing the first $j$ array columns alone is incorrect. A reset receives an independent coordinate, and the preceding state output vanishes. The product Gram majorant therefore survives resets, drops of the terminal state and arbitrary prefix restrictions. Joint local error has gain at most $\sqrt{1+H}$, with feedback denominator $1-2.03uH$. For $H\le2050$ the denominator and scalar rounding fit the published slack. The factor $b\sqrt{2h}\le8192$ and $\sqrt{nN}\le4096$ put the accumulated local underflow below $2^{27}2^{-1074}$. Propagation stays below the additive floor. The delayed impulse control confirmed exact zero starts and gave decoder coefficient $3.70\cdot10^{-13}$, above the older C86 allowance.
* A standalone midpoint-compatible input $h=1/64,b=16384,v=2^{200},u=hv$ yields a code above the decoder cap. The decoder correctly refuses this input.

## Caller checks

The new contour test uses [C85's arc geometry](../../cycle85/slabs/SLABS.md) and [C84's nonuniform prefactor](../../../outputs/WavePairs/CERTIFICATE.md). On an arc of angular bound $\phi$, each propagation log norm is at most $\operatorname{atanh}(\sin(\phi/2))$ since the hyperbolic secant is at most one. The insertion resolvent is already charged in the prefactor, leaving at most $N-1$ rotations. The pair count is checked against the interval inequality after rounding. This avoids the uniform-step restriction of C84's sharper scaled growth formula.

The exact rational order selects a covering closed bin, including order one. The two transfer arrays are separate [weighted gain](../../../outputs/FracWave/transfer82.py) bounds for column error and stored column norms. Triangle inequality permits adding those gains. The final positive-vector ratio certifies each gain regardless of convergence of the five trial iterations. Zero extension covers all leading prefixes. The plain plan is required to fit the budget at the separate maxima before trying any order-specific width.

## Interpolation and units

For one fixed spatial table, exact site responses obey the same linear midpoint relation. Encoding, spatial multiplication and exact decoding therefore recover the pair from that table, even when its columns contain fixed spatial errors. The ideal and spatial errors can be charged directly in physical units. This reasoning needs a common table over time. Splicing several interpolants would require a fresh argument at switches.

For the temporal and product errors use the absolute encoder bound against $\sqrt{2h}(v,au)$ at each row. The site frequency is at least $a$. The existing positive site envelope thus suffices, and its weighted gain already carries the time weights. In units of $u=2^{-53}$, the combined relative error before the decoder fits $8.4+d$ since
$$
 (1+5.1u)(1+3.1u)(1+\gamma_d)-1 < (8.4+d)u,\qquad d\le1029.
$$
The code error contracts once on the whole prefix. Decoder rounding is charged against the perturbed code norm, including the ideal and spatial terms. The disjoint real and imaginary calls combine by squared norms, with two additive floors sufficient.

I separately inspected [var87.c](../time/var87.c) and [its wrapper](../time/var87.py). The lookup resolves collisions by binary64 equality, with at most 768 distinct positive half-steps in 2048 slots. Both scalar and SIMD paths use the [C84 rotation proof](../../cycle84/fasttime/FASTTIME.md) order of FMAs, now with per-step coefficients covered by C82. For variable half-steps, $2h/\sqrt{1+h^2w^2}$ increases with $h$, so a nonzero normalized input of magnitude at least $2^{-392}$ still gives $S_i>2^{-410}$. Replace $5.1$ in the product by $3N+4.2$. Then $4N+8+d$ suffices on the right. The hashed caller uses compensated time stepping.

In this caller the physical scale is restored **before** decoding. Adding a fictitious extra on every row for bounding gives
$$
 G_j^2\le1+(b/a)^2+p(k^2+a^{-2})/(2h).
$$
For $k>0$, $p\le2/k+2kb^2$. For $k=0$, $p=0$. The caller's $k\le2^{-6}$, $b/a<\sqrt6$ and $b\le2^{14}$ give $G^2<2^{29}$ including padding. Per real part the force norm is below $2^{171}$ by the two int64 columns, input limit and $n\le8192$. Since $\sum 2h\le24$, energy propagation gives true prefix norm below $24^{3/2}2^{171}<2^{178}$. Including accepted upstream errors keeps code norm below $2^{194}$. Before rescaling, normalized site states are below 48, table entries at most $2^{50}$ and there are at most 1026 inner terms. Even the coarse $2^{34}$ coefficient bound leaves ample headroom.

The [earlier chart bounds](../../cycle84/fastreview/REVIEW.md) give active normalized prefix norm above $2^{-425}$ and restoring scale at least $2^{-201}$. Two decoder floors therefore cost below $2^{-395}$ relatively. Encoder floors pass through fewer than $2^{11}$ columns of norm at most $2^{50}$ in normalized units. Scaling and ordinary dot-product underflows fit the same $10^{-12}$ reserve with wide margin. Zero prefixes remain exactly zero.
