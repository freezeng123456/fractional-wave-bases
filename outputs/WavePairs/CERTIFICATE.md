# One verified conjugate-pair orbit for fractional midpoint waves

## Scope

Write $A=sA_0$. The solver accepts a canonicalized symmetric integer stencil $A_0$ with at most five stored entries per row, $2\le n\le8192$, absolute row sums at most 2048, diagonal less the sum of off-diagonal magnitudes at least 512. Thus its spectrum lies in $[512,2048]$. Take $s\in\{1,65536\}$. Halfsteps $h_j$ lie in $[2^{-14},1/64]$, with all $h_j=1/64$ required for $s=65536$. Use $1\le N\le1536$. The two int64 loads, binary64 real or complex histories, fractional orders, zero initial conditions, linear midpoint dynamics, all-prefix physical energy and library assumptions follow [C82](../FracWave/TRANSFER.md). In particular the order is an integer or a Python fraction between zero and one, fixed for a single history. Each nonzero real and imaginary input component is between $2^{-100}$ and $2^{100}$ in magnitude. Valid arrays, intact plans, single-threaded precision contexts, nearest-even IEEE binary64, gradual underflow, correctly rounded FMA including SIMD lanes, classical products, no reassociation or reduced precision, and valid interval arithmetic are assumed. Solver proposals are untrusted. Failed checks and unsupported inputs supply no certificate.

## Ellipse rule for real and complex shifts

Set $C=1280,D=768$ and $\zeta=C-D(z+z^{-1})/2$. On $z=e^{iy}$, write $\lambda=\zeta$ and $t=\tan(y/2)$. For a scale $p$ with $\Re p>0$ let $a=(p-1)/(p+1)$. A scale contributes
$$
 \frac{1+ipt}{1-ipt}=\frac{z-a}{1-az}.
$$
Use every nonreal scale together with its conjugate. Taking the product we can exchange the two denominators in each pair, so the product is a Blaschke product. Include one extra free factor $z$ and call the result $B(z)$. Then $\mathcal P(\zeta)=(B+B^{-1})/2$ is real rational in $\zeta$. With $k$ slots counting multiplicities, its numerator has degree $k+1$ and its denominator has degree at most $k$. The $k+1$ simple roots in the physical interval arise when the boundary phase is $(j+1/2)\pi$. The [pair derivation](../../work/cycle84/pair/PAIR.md) proves invertibility and the cardinal coefficient formula. The interpolant of each physical field uses the same denominator with numerator degree at most $k$.

On $|z|=R>1$ set $M=D(R+R^{-1})/2$, $W=D(R-R^{-1})/2$, $d=C-M>1$. This ellipse is inside the right half-plane. With the conjugate reassignment,
$$
 G=\log |B|=\log R+\tfrac12\sum_a
 \log\left(1+\frac{(R^2-1)(1-|a|^2)}{|1-\bar a z|^2}\right),
 \qquad
 |\mathcal P(\zeta)|^{-1}\le\frac{2e^{-G}}{1-R^{-2}} .
$$
A pole of $\mathcal P$ produces a removable zero in its reciprocal. No separation of individual pole locations from this ellipse is needed for the integral.

Fix a physical eigenvalue $\lambda$ of $A_0$ and keep its combined modal forcing fixed when evaluating the entire trajectory $X(\zeta)$ at other spectral arguments. The relative norm on physical pairs $(v,u)$ uses $w_0=(s\lambda)^{\alpha/2}$ in the second coordinate. The complex trajectory uses $w=(s\zeta)^{\alpha/2}$ with the principal branch. By residues the interpolation error on this mode is
$$
 \frac1{2\pi i}\oint\frac{\mathcal P(\lambda)}{\mathcal P(\zeta)}
 \frac{X(\zeta)-X(\lambda)}{\zeta-\lambda}\,d\zeta .
$$
Subtracting the reference here is valid since constants are exactly interpolated. It avoids a factor inverse to the distance from the ellipse.

The difference in $(v,wu)$ evolves by midpoint rotations with generator $w\begin{pmatrix}0&-1\\1&0\end{pmatrix}$ driven by integrated increments
$$
 -h_j\left((s\zeta)^\alpha-(s\lambda)^\alpha\right)
 [u_j(\lambda)+u_{j-1}(\lambda)]
$$
in velocity. The initial step inverse costs at most $\sqrt2$ since $|\arg w|<\pi/4$. A straight-segment derivative bound and the two energy conversions give
$$
 \frac{|(s\zeta)^\alpha-(s\lambda)^\alpha|}
 {|\zeta-\lambda|\min(|w|,w_0)}
 \le\alpha s^{\alpha/2}d^{\alpha/2-1}\le\sqrt{s/d}.
$$
The subsequent rotations are simultaneously diagonal in an orthonormal complex basis. The log norm per step is
$$
 g_j=\operatorname{atanh}\left(
 \sin(\alpha|\arg\zeta|/2)\operatorname{sech}(\log h_j+\tfrac{\alpha}2\log(s|\zeta|))\right).
$$
In time norm weighted by $h_j$, prefix summation after multiplication by $h_j$ has entries $\sqrt{h_i h_j}$ below and on the diagonal after conjugation, hence norm at most $N h_{\max}$. Adding the previous step to the current one costs at most $1+\sqrt{h_{\max}/h_{\min}}$. The ellipse length is at most $2\pi M$. Since $|\mathcal P(\lambda)|\le1$, the full relative bound on every prefix is
$$
 \boxed{\epsilon_{\rm ideal}\le
 \frac{2 M\sqrt{2s/d}\,N h_{\max}(1+\sqrt{h_{\max}/h_{\min}})}{1-R^{-2}}
 \exp\left(\sup_{y,\alpha}[\textstyle\sum_j g_j-G]\right).}
$$
The proof treats the exact modal forcing from all loads as a unit. Summing the squared modewise inequalities works for arbitrary cancellation. The code encloses the exponent continuously, with no sampled-order assumption.

### Scalar checks

On the half-circle, $\Re\zeta$ and $\rho=|\zeta|$ increase with $y$. For each arc split at $\pi/2$, [ellipse84.py](ellipse84.py) bounds $|1-\bar a z|^2$ above by using the extrema of sine and cosine. For $s=1$, $h_{\max}^2(C+M)\le1$ implies that the largest growth occurs at $\alpha=1$. It increases with the step, so replacing each group of steps by its largest member is valid. Bound the argument of atanh by
$$
 \frac{\sqrt2 h W\max|\sin y|}
 {(1+h^2\rho_{\min})\sqrt{\rho_{\min}+\min\Re\zeta}} .
$$
For $s=65536$ use $q=\alpha\log(s\rho)/2$ and $\sin x\le x$. The argument is at most
$$
 \frac{\arctan(W\max|\sin y|/\min\Re\zeta)}{\log(s\rho_{\min})}
 \max_{q\ge0}q\operatorname{sech}(\log h+q).
$$
Bracket the unique maximizer where $q\tanh(q+\log h)=1$ to the right of $-\log h$. The numerator and denominator use opposite bracket ends. Both cases also obey the independent bound $1/\sqrt2<.72$, used for overly wide arcs. The implementation uses Arb at 144 bits, bisects every unresolved arc, and rejects failure to prove the required margin. The [sampling and LP search](design84.py) only proposes pole locations, counts and radii.

## From one conjugate substitution to two real vectors

For $p=u+iv$ put $\mathcal N=(A_0-512I)/1536$, $\mathcal W=I-\mathcal N$, $g=|p|^2$ and $K=2u$. Here $u,v$ denote the scale components. Start with $C_0$ the exactly transformed spatial source and $U_0=0$. At each pair solve
$$
 z=(\mathcal W+p^2\mathcal N)^{-1}(U+pC),\quad
 y=\Im z/v,\quad x=\Re z+u y .
$$
Store $Z=\mathcal N(x+y)$ and $V=y-Z$. Advance
$$
 C'=C-2K\mathcal N x,\qquad U'=U+2K\mathcal W y.
$$
In a scalar mode $(C,tU)$ rotates by the sum of the two conjugate phases. Use $C_0,V_1,Z_1,\ldots$ in that order. One paired right-hand substitution and one correction advance both real source columns. Complex factorization is shared within each consecutive group. The [checked spatial recurrence](../../work/cycle84/kernel/KERNEL.md) charges the residual of the split solution and correction, the state updates and the cast of each stored vector. Pair conversion includes the amplification $1/v$. The allowed component range is $.01\le u,v\le16$. The [generic transform](../../work/cycle84/pair/PAIR.md) folds the two basis normalizations into the checked cardinal coefficients. The [single-pair acceleration](../../work/cycle84/pair/FAST.md) uses checked seed amplitudes decaying with the reciprocal of the multiplicity and a compensated complex product recurrence, preserving the absolute $2^{-96}$ coefficient budget.

[Real-pole and polynomial controls](../../work/cycle84/real/REAL.md) use the same contour and query budget. The polynomial orbit uses signed fixed-point recurrence. The real shift uses one shared real factor. The narrowed interval changes the real sparse accumulation bound to $5X/3$ after normalization, still covered by the existing arithmetic guard. The split cardinal matrix multiplication is [unchanged from C82](../FracWave/TRANSFER.md). Scaling $A_0$ by $s$ only changes the site eigenvalues, the physical dual moments and the energy weights. Scaling does not change the cardinal vectors.

## Query-time accuracy and refusal

The [time sweep](../../work/cycle84/fasttime/FASTTIME.md) calculates the five rotation and conversion coefficients in two words, then uses binary64 FMA for the stored states. Under its assumptions, in units of the absolute integrated impulse sum $S_i$ the error at step $i$ is at most $(3i+3.1)u_f$ with $u_f=2^{-53}$. Including the one-time dyadic chart conversion, the implementation reserves $(12N+6)u_f$. Where that fails, or the step is nonuniform, [time84.py](time84.py) uses the C82 compensated recurrence with the increased step limit. Accumulating $N2^{22}u_f^2$ now costs at most $2^{33}u_f^2$ per $S_i$ and $S_i\le48$, preserving its $4u_f$ output and $5.1u_f$ chart-inclusive bounds. The solver checks the final multiplication paths in either case. Arithmetic or spectral failures reject the plan.

For uniform steps, the C82 componentwise transfer matrix becomes $\theta (I-S)^{-1}(I+S)$ with $S$ the strict backward shift. Its 2-norm is $\theta\cot(\pi/(4N))$. The generalized eigenvector of the two Gram matrices with components $\sin(j\pi/(2N))$ gives the largest eigenvalue, or use the [review derivation](../../work/cycle84/review/REVIEW.md). The code rounds upward with $1.27324 N\theta$. Nonuniform steps retain the checked positive-vector bound. The same dual calculation covers every order and real or complex history. The [second review](../../work/cycle84/fastreview/REVIEW.md) tested the accelerated path, a forced transfer to compensated arithmetic and forced refusal. Underflow, exact zero starts and final scaling follow those reviews. These are error guarantees for the stated **discrete equations**.
