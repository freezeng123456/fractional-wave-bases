# Row-dependent pole counts for the C84 ellipse

[Checker](slabs85.py) · [Sampled controls](check_slabs85.py) · [Log](checks.jsonl)

Use [C84](../../../outputs/WavePairs/wave84.py) with constant halfstep $h=1/64$, spectral enclosure $s[512,2048]$, $s=1$ or $65536$, and one repeated conjugate pair. The returned bound covers **exact interpolation only**. Each entry of `stops` is the last approved one-based output index for a pair count in `sizes`. Zero approves no rows. Order bin $i$ covers both endpoints of $[i/2^b,(i+1)/2^b]$. Select by exact rational arithmetic. For each output row, use any approved table in that bin. Start its time sweep with zero state at time zero and include every earlier input. Switching tables never transfers a time state.

## Why one allowance suffices

Use the [C84 contour proof](../../cycle84/review/REVIEW.md) with $z=R e^{i\theta}$ and $\zeta=C-D(z+1/z)/2$, $C=1280$, $D=768$. Write $M=D(R+1/R)/2$, $W=D(R-1/R)/2$, $d=C-M>1$. At a mode $\lambda\in[512,2048]$, set $\omega_x=(sx)^{\alpha/2}$, $E_j=\|(\omega_\lambda u_j,v_j)\|_2$ and $E_0=0$. Define
$$
 g=\operatorname{atanh}\!\left(\frac{\sin(\alpha |\arg\zeta|/2)}
 {\cosh(\alpha\log(s|\zeta|)/2+\log h)}\right).
$$
The complex midpoint propagator has norm $e^g$ in the $\omega_\zeta$ coordinates. The insertion resolvent has norm at most $\sqrt 2$ since $|\arg\omega_\zeta|<\pi/4$. In the error integral subtract the value at $\lambda$ since the interpolant reproduces constants. The difference of the two solutions is forced in the velocity equation by $h(\omega_\lambda^2-\omega_\zeta^2)(u_j+u_{j-1})$. Conversion to output energy and the Cauchy denominator together cost at most
$$
 \frac{|\omega_\lambda^2-\omega_\zeta^2|}
 {|\zeta-\lambda|\min(\omega_\lambda,|\omega_\zeta|)}
 \le \alpha s^{\alpha/2}d^{\alpha/2-1}\le\sqrt{s/d}.
$$
The first inequality follows by integrating the derivative on the segment in $\Re x\ge d$.

For $m$ pairs let $G_m=\log R+mG$ be the log modulus of the C84 product, including the free factor. Then $1/|P_m(\zeta)|\le 2e^{-G_m}/(1-R^{-2})$. Put
$$
 A_* = \frac{4M\sqrt{2s}\,N h}{\sqrt d(1-R^{-2})},\qquad
 L_* = \log(\mathrm{budget}/A_*).
$$
A row $t$ is allowed when $(t-1)g-G_m\le L_*$ on the contour. Each forced term $j\le t$ carries at most $e^{(t-j)g-G_m}\le e^{L_*}$. The length divided by $2\pi$ is at most $M$. Thus the error in that row is bounded by
$$
 \frac{\mathrm{budget}}{2N}\sum_{j\le t}(E_j+E_{j-1}).
$$
Every row has the same positive majorant independently of its table. Prefix sums have norm at most $N$, adjacent sums at most two. This proves the requested single analytic bound on every prefix after summing squared modal norms, without charging a factor for the number of tables. The full table uses the original [ellipse84.check](../../../outputs/WavePairs/ellipse84.py) test with $Ng$ in place of $(t-1)g$.

## Finite checks

On each of 48 arcs in $[0,\pi]$ use monotone endpoint moduli. The derivative of the squared modulus has sign $\sin\theta(CM-D^2\cos\theta)$. The absolute angle increases until $C\cos\theta=M$, then decreases. Its global maximum is $\arctan(W/\sqrt{C^2-M^2})$. Use this maximum if the arc cannot be proved to lie on one side of the turning point.

Write $a=(p-1)/(p+1)$, $x=\cos\theta$, $T=1+R^2|a|^2-2R\Re(a)x$, $Y=2R\Im(a)\sin\theta$, $c=(R^2-1)(1-|a|^2)$. Multiplying the two C84 gain factors gives
$$
 G=\tfrac12\log\!\left(1+\frac{c(2T+c)}{T^2-Y^2}\right).
$$
Use the smaller endpoint $T$ and the larger endpoint denominator since $T^2-Y^2$ is convex in $x$. A zero denominator only increases attenuation. Reflection gives the other half of the ellipse.

For $q=\alpha\log(s|\zeta|)/2$, enclose its interval with the two bin endpoints and modulus endpoints. For $s=1$, $q<\log 64$, so use the upper order and the upper $q$ in $g$. Otherwise bound its atanh argument by the arc maximum angle divided by the lower $\log(s|\zeta|)$ times the maximum of $q/\cosh(q-\log 64)$. The latter function increases up to the unique root of $q\tanh(q-\log 64)=1$ above $\log 64$, then decreases. Verify a bracket by Arb. If the interval intersects the bracket, bound its peak using the upper bracket numerator and lower bracket denominator.

With lower gain and upper growth, the maximum approved $t-1$ is bounded conservatively by rounding down the lower endpoint of $(L_*+\log R+mG)/g$ and taking the minimum over arcs and $N-1$. A nonprovably positive allowance can be discarded. All interval operations use 144-bit Arb and require a single-thread precision context. Reject any exception, invalid argument, failed C84 full check or nonmonotone result. The pair counts round the exact binary64 level fractions upward. Repeated counts are allowed.

## Numerical charge and controls

For each table use its own C84 radii, frequencies, temporal charge and assembly path. At fixed order bound the local positive weight $E+\mathrm{coeff}\,F$ by its maximum over eligible tables. Multiply once by the C84 uniform full-horizon gain and add the analytic bound and C84 rounding guards. Alternatively the maximum of separately checked full-horizon numerical charges works since that gain is identical. Dual trials may differ if each is valid for the **same** source chart and true combined state. Preserve the original full-length normalization and zero prefixes. Refuse an unsupported combined budget.

From this directory run `../../venv/bin/python -B check_slabs85.py > checks.jsonl`. The diagnostic evaluates the complex Cayley factors and pole products directly on sampled angles and orders of the public menu. The largest sampled fraction of budget over 18 settings was below 0.914. Eight negative controls declined. The interval proof supplies the continuum claim.
