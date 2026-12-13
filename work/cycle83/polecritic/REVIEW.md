# Independent real-pole audit

[POLES.md](../poles/POLES.md) survived the sampling, aliasing, contour and stationary-point checks. In particular $c>\max(4CP,P)$ gives room for the exterior Fourier tail and both oscillatory alias tests. Choose $C>\sup_N Q_N$ first to make the one diagonal sequence independent of the solver's adaptive degree. The theorem is asymptotic for fixed spectral and halfstep bounds. It gives no finite solver certificate.

The original single-schedule JSON witness cost exceeded its quoted high by $7.63\cdot10^{-17}$. This did not disprove the bound on the optimum. The revised high uses the rounded weights and passes an exact sum check.

Run `work/venv/bin/python work/cycle83/polecritic/replay.py` in the workspace. The [log](replay.log) hashes the revised JSON. The checker uses independent Arb calculations for all inequalities and no LP or BLAS. The only numerical input from NumPy is the geometric schedule, enclosed jointly with its exact geometric analogue. It also includes both binary64 and exact $1/52$. Passing establishes the four saved intervals and witnesses, without any claim about another schedule or the general floating-point verifier.

## Replay inequalities

Write $a=\log(L)/2$, $b=\log(H)/2$, $D=b-a$, $m(u)=\operatorname{mean}_j\operatorname{sech}(\log h_j+u)$ and $S(x)=\max_{0\le u\le x}u m(u)/x$. Since $|(\log m)'|\le1$, the optimizer may be restricted to $[1,x]$ here. For a positive sum, its log second derivative is the weighted mean of the log second derivatives plus the variance of the log first derivatives. Thus $(\log (u m(u)))''\ge -2$ there. Including the moving endpoint, a grid of spacing $l$ underestimates $S$ by a factor at most $\exp(l^2/4)$ by linear interpolation in log value. Arb comparisons verify the correct last grid index at every call.

For $A_N$, integrate $S(x)/\pi$. Every branch $\alpha m(\alpha x)$ has first and second derivatives bounded in modulus by one, so $S+x^2/2$ is convex and its slope variation is at most $2+D$. On one cell of length $\delta$ the trapezoidal overestimate of a convex function is at most $\delta^2/8$ times its slope increase by integration against the nonnegative curvature measure. Subtracting the quadratic gives absolute bias at most $(2+D)\delta^2/8$ over the interval.

Use $z=\log\tan(y/2)$ and $g=dx/dz=(\tanh(z+D)-\tanh z)/2$. The primal ratio is
$$
 \frac{gS(x(z))}{\sum_i w_i \operatorname{sech}(z+\log p_i)}.
$$
For each positive order its log second derivative is at least $-2-(g^2+|g'|)-1\ge-4.5$. On $z<-D-1/2$ the log slope is at least $-\tanh(z+D)-g>0$, and on $z>1/2$ it is at most $-\tanh z+g<0$. Here $g<(1-\tanh(1/2))/2$ on either tail. Linear interpolation in log value over the retained interval costs at most $\exp(4.5\,\delta_z^2/8)$ plus the separate multiplicative order factor. The dual sum is a positive mixture of shifted sech functions of $\log p$, whose log second derivative is at least $-1$. Its grid factor is $\exp(\delta_p^2/8)$.

The checker upper bounds the primal ratio and dual constraint maximum by $u,v<1$. It checks the original witness budgets directly. Scaling primal weights by $u$ and dual weights by $1/v$ gives the slightly sharper intervals printed in the log. All underlying input numbers from JSON are treated as recovered binary64 values.
