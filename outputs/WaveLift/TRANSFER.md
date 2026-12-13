# Within-history algorithm and arithmetic scope

[Implementation](solve89.py) · [Rounding audit](../../work/cycle89/skeptic/REVIEW.md) · [Scan analysis](../../work/cycle89/scan/SCAN.md) · [Positive transfer](../../work/cycle89/broad/RESULT.md)

## Fixed-order comparison

Start with [C87's midpoint system](../WaveReset/README.md) from rest. Halfsteps satisfy $2^{-14}\le h_j\le1/64$ for $1\le N\le256$. The stiffness is $A=65536 A_0$ with integer symmetric five-point $A_0$ in the checked $[512,2048]$ band. Use two int64 source columns supported by the exact C81 chart, and real binary64 forcing coefficients as in [C84](../WavePairs/CERTIFICATE.md). Each nonzero component has magnitude between $2^{-100}$ and $2^{100}$. One exact order $\alpha\in[0,1]$ is fixed when preparing the new solver. The all-order C87 reference pays for greater flexibility. All controls must return both arrays on all 256 time steps and satisfy relative error $10^{-6}$ in the square root of summed physical energy on **every** prefix. The goal concerns the discrete system.

The precision assumptions of C84 and C87 apply to each worker. These include valid immutable arrays and plans, single-owner Arb contexts, correct interval operations, binary64 nearest-even, gradual underflow, conventional products and correctly rounded FMA. Failed checks decline an answer. No interpolated or estimated accuracy can override a refusal.

### Setup

The fixed-order methods share an order-specific polynomial table. The design itself is timed. For each of seven ellipse radii $R$ in [solve89.py](solve89.py), put $C=1280$, $M=384(R+1/R)$, $W=384(R-1/R)$, $s=65536$. On the ellipse, $|\arg\zeta|\le\phi=\arctan(W/\sqrt{C^2-M^2})$. For step $j$, let $p_j$ maximize $2x/(1+x^2)$ over $x\in h_j[s(C-M),s(C+M)]^{\alpha/2}$, computed by checking whether the interval is below, above or contains one. In the C84 contour proof use
$$
 \sum_j\operatorname{atanh}(\sin(\alpha\phi/2)p_j)
$$
for the growth and $K\log R$ for the polynomial attenuation. The C84 nonuniform prefactor is unchanged. Choose the smallest count $K\le513$ passing a $1.5\cdot10^{-7}$ analytic bound among these proposals. Each inequality uses Arb. No catalog search is needed for the fixed-order polynomial methods.

Generate the two integer spatial orbits sequentially with the [checked Q94 polynomial recurrence](../../work/cycle84/real/REAL.md). Form two cardinal maps concurrently where workers are available. Check the spectral powers, source chart, coefficient errors and [positive numerical transfer](../FracWave/TRANSFER.md) once for the target order. No worker changes an Arb context. Setup costs $O(nK+nK^2)$ for basis generation and the maps with $n$ physical nodes, plus chart, scalar interval and transfer costs. The latter include $O(KU+N)$ work for fixed bin count and $U$ distinct halfsteps.

### Query and scan

One executor processes **one** source history. Split interpolation sites over workers and solve both scalar input rows on each chunk using [variable-step rotations](../../work/cycle87/time/VAR.md). The temporal recurrence within each site is sequential. For one signal apply C87's common encoder to each scalar pair. Assemble in disjoint **time blocks** using the same $n\times 2K$ table and restore the exact power-of-two scale. Two-field control uses the same sites and block decomposition with two products. It needs no reconstruction.

The one-signal decoder state advances by $q_j=c_j q_{j-1}+d_jY_j$. Each block $[l,r]$ computes
$$
 a=\prod_{j=l}^r c_j,\qquad v=\sum_{j=l}^r d_j\left(\prod_{i=j+1}^r c_i\right)Y_j.
$$
The incoming vector for the next block is $a q_{\rm in}+v$. The [C kernel](../../work/cycle89/scan/scan89.c) forms block terminal maps concurrently, folds these maps in time order with a short serial loop, then decodes each block concurrently from its own incoming state. Nothing from a future block enters an earlier physical output. The decoder has work $O(nN)$, $O(nP)$ auxiliary storage and an $O(nP)$ sequential fold at $P$ workers. A single-worker serial baseline uses C87's direct decoder. The matched single-worker scan additionally exercises block scheduling.

For each query the leading dense product work is about $4nKN$ floating-point operations for one field and $8nKN$ for two. Packing, rotations, encoding, scale recovery, finiteness checks and the physical decoder remain in measured times. The outputs occupy $16nN$ bytes. Separating the elapsed cost of reconstruction matters when $K$ is small.

## Error guarantee

The same table at every time preserves midpoint kinematics in the exact fixed-column response. C87's exact decoding therefore incurs neither an additional ideal-interpolation amplification nor an additional fixed-column amplification. Denote the two already checked positive transfer gains for the fixed column errors and stored norms by $E,F$. The new argument bounds the remaining error without charging the worst jump in the grid.

Let $b$ enclose the highest frequency within $1+2^{-40}$, $P_j$ the C87 future cost and $g_j$ the absolute Frobenius gain of the local code from $\sqrt{2h_j}(v,bu)$. Substituting the coordinate vectors into the square-completion identity gives
$$
 2h_jg_j^2=4h_j+Q_{j+1}-Q_j,\qquad Q_j=P_j(h_j^2+b^{-2}),\quad Q_{N+1}=0.
$$
To check prefix $m$, extend the **input** of the C82 positive summation operator by zeros after $m$. Its output $s_j$ remains nonnegative and nondecreasing out to $N$. Summation by parts gives
$$
 \sum_{j\le m} h_jg_j^2s_j^2\le \sum_{j\le N} h_jg_j^2s_j^2
 \le 2\sum_{j\le N} h_js_j^2.
$$
Stopping the last sum at $m$ would leave a positive boundary term. C82 already converts the site energy to the upper frequency. Thus $1.415>\sqrt2(1+2^{-40})$ covers the amplification, including outward rounding of $b$. [Detailed proof](../../work/cycle89/broad/RESULT.md) also gives a sitewise version.

For $u_f=2^{-53}$, $T=3N+5$, $d=2K+3$, take $r=E+1.415(T+d+3.3)u_f F$ before the code's upward padding. The 3.3 covers signal formation and product cross terms. The assembled signal itself still uses the true lower frequency endpoint $a$ and the C87 absolute gain $G(a)$. With $\epsilon=1.5\cdot10^{-7}$, budget
$$
 \epsilon+r+\rho\{G(a)(1+\epsilon+E)+r\}+10^{-12}.
$$
Here $\rho=24Nu_f$ for block recovery, with an additive floor $2^{-970}$, or the C87 decoder coefficient for serial. The [scan proof](../../work/cycle89/scan/SCAN.md) includes rounding at block boundaries. The $10^{-12}$ reserve covers underflow, scaling and floors. Direct two-field assembly drops the 3.3 and decoder term and uses a multiplier of one on $F$. Exact zero starts stay zero. The independent [audit](../../work/cycle89/skeptic/REVIEW.md) checks the composition.

## Controls

Order one admits checked [cached serial midpoint](../../work/cycle81/direct/DIRECT.md) and the [C89 parallel ParaDiag implementation](../../work/cycle89/pd/PD.md). ParaDiag uses independent shifted sparse LDL solves, a damped uniform FFT pencil with causal convolution, or a variable-step pencil with a three-term Laurent correction. The submitted arrays must pass C81's physical residual test, including any retry. No spectral proposal alone establishes accuracy. These are particular implementations on one multicore host. For context see the [ParaDiag survey by Gander, Liu, Wu, Yue and Zhou](https://arxiv.org/abs/2005.09158) and the [asQ implementation](https://gmd.copernicus.org/articles/18/4535/2025/).
