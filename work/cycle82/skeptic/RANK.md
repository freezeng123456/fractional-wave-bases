# Varying orders force additional spatial rank

## Working brief

Can a common spatial table use one shifted solve per time step while supporting every fractional order? Assume a symmetric positive definite stiffness, one velocity source, zero initial data and relative time-weighted midpoint energy accuracy on every prefix. At tolerance $10^{-6}$ an exact integer witness requires 67 velocity directions for 32 uniform steps at nine fractional orders. A single denominator space with free source needs at least 66 shifted solves. A phase argument for arbitrary real spectra also forces asymptotic rank above $1.56N$ using just five orders. The obstruction allows full-history, nonlinear coefficient selection.

There is a useful restricted regime. If the loaded spectrum lies in $[512,2048]$, one repeated shift gives 125 solves per source for 256 steps with an exact-arithmetic error bound below $7.58\cdot10^{-7}$ simultaneously for all orders, histories and permitted schedules. The restriction can be imposed on an invariant subspace containing the source range. In floating point the recurrence can amplify leakage outside this subspace. A decisive next test would charge the errors and runtime of that recurrence, the cosine transform and final basis synthesis against separately checked solves.

## Common contract

Let $A$ be real SPD, $\alpha\in[0,1]$ fixed within each query, and $\omega^2=\lambda^\alpha$ on an eigenvalue $\lambda$. The midpoint step of duration $2h_j$ has the form
$$
 u_j-u_{j-1}=h_j(v_j+v_{j-1}),\qquad
 v_j-v_{j-1}=-h_j\omega^2(u_j+u_{j-1})+2h_j f_j .
$$
Here $f_j$ is the modal force from $Bc_j$ and the start is zero. Use the norm of $Y_j=(v_j,\omega u_j)$ weighted over each prefix by $2h_j$, summed over all modes. A common velocity subspace is fixed after seeing $A,B$ and the query family. Each velocity column must belong to it. The lower bounds allow different, unrestricted displacement outputs and arbitrary coefficients. They do not constrain a solver that generates new spatial directions per query.

For the lower bounds take $h_j=h$ and one source $b=\mathbf 1$ on diagonal $A$. Inject $c_1=1$ then zero. Divide both fields by the common $2h$. The exact modal state has
$$
 v_j+i\omega u_j=\cos(\theta/2)e^{i(j-1/2)\theta},
 \qquad \theta=2\arctan(h\lambda^{\alpha/2}).
$$
This follows from the first multiplier $(1-ih\omega)^{-1}$ and subsequent rotations $(1+ih\omega)/(1-ih\omega)$. Concatenate the $N$ velocity snapshots over $q$ orders into $Y\in\mathbb R^{m\times L}$, with $m$ eigenvalues and $L=qN$. Accuracy $\varepsilon$ on the last prefix alone forces
$$
 \|\widehat Y-Y\|_F\le\varepsilon\sqrt{mL}.
$$
This uses only $\cos(\theta/2)\le1$. The same bound holds when the common step differs between queries after dividing each query by its own injection factor.

## A finite obstruction with integer data

Use $N=32$, $h=1/64$, $\alpha=8/16,9/16,\ldots,16/16$ and the 67 positive integers listed in [check.log](check.log). They lie in $[19,258574550]\subset[17,2^{28}]$. The [checker](check.py) gives a dyadic right-inverse candidate $R$ for which
$$
 \|I-\widehat Y R\|_F
 \le \|I-YR\|_F + \varepsilon\sqrt{mL}\|R\|_F
 \le A_0+\varepsilon B_0,\quad
 A_0\le10^{-9},\quad B_0\le613147.
$$
The full-precision rational bounds give a failure threshold strictly above $1.630931\cdot10^{-6}$. At $10^{-6}$ the right side is at most $0.613147$ by the combined integer comparison. Thus $\widehat Y R$ must be invertible, so any common velocity subspace has dimension at least 67. At a single order on this grid, arbitrary histories for the same source lie in the span of the 32 impulse snapshots by time translation. For one source, a shared denominator $d$ of degree $k$ and numerators through degree $k$ give at most $k+1$ velocity directions including the free source. This forces $k\ge66$. Counting independent factors alone misses the multiplicities. The rank statement survives embedding in a larger diagonal matrix by zero-padding the source. A pair of nearly dependent sources containing this one must also handle this direction.

**Robustness and source cancellation.** If the emitted snapshots are within $\eta\sqrt{mL}$ in Frobenius norm of a common rank-$r$ table, the same argument applies with $\varepsilon+\eta$. In particular a synthesis defect up to $6.3\cdot10^{-7}$ in these normalized units still forces rank 67 at $\varepsilon=10^{-6}$.

For two nearly dependent inputs take $A\oplus A$ and columns $(b,0)$, $(b,\delta b)$ for any $\delta>0$, for example $2^{-40}$. Query the first column alone and then the difference of the columns. Normalize the latter snapshots by their extra amplitude $\delta$. The exact target is $Y\oplus Y$. The two sets of velocity errors together have Frobenius norm at most $\sqrt{2}\varepsilon\sqrt{mL}$. With candidate inverse $R\oplus R$ the spectral norm of the inverse defect is at most $A_0+\sqrt2\,\varepsilon B_0<0.868$ using $\sqrt2<1.415$. Thus the common velocity rank is at least 134 regardless of how small the difference is. A source compression discarding the second direction on the basis of its small absolute contribution would fail this test.

### Verification

[probe.py](probe.py) chooses integer eigenvalues and an approximate inverse using standard floating-point arithmetic. All claims about their suitability are rechecked using integers. For $S=2^{74}$ the code forms $F=\lfloor S\lambda^\alpha\rfloor$ by repeated integer square root with a postcheck. For $h=2^{-p}$ compute
$$
 q_0=S^{-1}\left\lfloor S\frac{S2^{2p}-F}{S2^{2p}+F}\right\rfloor.
$$
Then $|q_0|\le1$ and $|q_0-\cos\theta|\le2/S$ by the derivative bound $2/2^{2p}$ and rounding. The velocity is $[T_{j-1}(\cos\theta)+T_j(\cos\theta)]/2$ for first-kind Chebyshev polynomials. The checker runs the recurrence at $q_0$ with each product rounded down at scale $S$. Relative to the true recurrence the initial absolute error is at most $2/S$ and each forcing error is at most $5/S$ since the true cosine is bounded by one. The propagated coefficient $U_l(q_0)$ has magnitude at most $l+1$ by the sine formula and continuity. Thus each $T_j$ has error at most $[2j+5j(j-1)/2]/S$, and the final rounded average has error below $4N^2/S$.

For computed integers $Y_0,R_0$ representing the midpoint approximation and dyadic candidate $R=R_0/S$, the verifier takes
$$
 e=\left\lceil\|S^2I-Y_0 R_0\|_F\right\rceil,\qquad
 g=\left\lceil\sqrt{mL}\|R_0\|_F\right\rceil,\qquad
 A_0=(e+4N^2g)/S^2,\quad B_0=g/S .
$$
All products, ceilings and comparisons here are exact. No trust in the candidate SVD or trigonometric functions enters these inequalities.

## Phase variation across orders

This argument allows bounded real eigenvalues and increasing spatial dimension. Partition a log-eigenvalue interval into $q$ shells and assign order $\alpha_s>0$ to shell $s$. Write $x=\log\lambda$ and
$$
 \theta_s'(x)=\frac{\alpha_s}{2\cosh(\log h+\alpha_s x/2)}.
$$
Let $\Delta\theta_s$ denote the phase increment over its shell, and $c>0$ a common lower bound for $\cos(\theta_s/2)$ on each assigned shell. For worst-case common velocity dimension $r_N$,
$$
 \boxed{\displaystyle
 \liminf_{N\to\infty}\frac{r_N}{N}
 \ \ge\ (1-2q\varepsilon^2/c^2)\sum_s\frac{\Delta\theta_s}{\pi}.}
$$
Only nonnegative bounds are informative. The sum accumulates the phase derivatives in different regions of the spectrum. It may exceed the full phase range of a single order.

Trim the shell endpoints by an arbitrarily small fixed amount, so distinct closed shells are separated. In each trimmed shell choose all nodes where $\theta_s=i\pi/N$, $1\le i<N$. Then $m/N$ tends to the sum of trimmed phase increments divided by $\pi$. For each order, right-multiply its normalized velocity block $\sqrt{2/N}\,Y_s$ by the matched cosine columns $\sqrt{2/N}\cos((j-1/2)i\pi/N)$. These columns are orthonormal by summing geometric series. Concatenate the products across orders, equivalently using a block diagonal isometry on the right. The resulting square matrix is $D+E$, with $D$ diagonal and $D_{ii}\ge c$. Within a shell all other entries vanish. Across shells each entry is $O(1/N)$ since the two phases at that query order have fixed positive separation, and their sum stays away from $0,2\pi$. Indeed the unnormalized cosine sum at phase $t$ equals $\sin(Nt)/(2\sin(t/2))$. Thus $\|E\|_F=O(1)$ at fixed trims.

The approximate product has rank at most $r_N$ and distance at most $\|E\|_F+\varepsilon\sqrt{2qm}$ from $D$. On an orthonormal basis of its right kernel that distance is at least $c\sqrt{m-r_N}$ if $r_N<m$. Divide the squared bound by $N$, take the limit inferior, then remove the trims. For $h=1/64$ choose base-two log endpoints $5,14,16,18,22,28$ with orders $1,7/8,3/4,5/8,1/2$. Then $c^2\ge1/5$ and the lower bound exceeds $1.561519756$ for $\varepsilon=10^{-6}$. [bounds.py](bounds.py) encloses powers of two by integer square roots and arctangents by alternating series. This asymptotic argument does not require the diagonal entries to be integers.

## A sufficient restricted regime

Assume the spectral support of $B$ lies in $x=(\lambda-\sigma)/(\lambda+\sigma)\in[-a,a]$, where $0<a<1$. Precompute
$$
 V_l=T_l\big((A-\sigma I)(A+\sigma I)^{-1}/a\big)B,
 \quad l=0,\ldots,k.
$$
The three-term recurrence needs one factorization and $k$ applications of the shifted inverse per source. At query time solve the scalar midpoint recurrences at the $k+1$ roots of $T_{k+1}(x/a)$ for the supplied order, time steps and history of each source. Interpolate each field in $T_l(x/a)$ by a cosine transform and synthesize it with $V_l$. Linearity makes this procedure equal to interpolation of the combined history on each physical eigenmode. It costs $O((k+1)N)$ scalar stepping per source, plus cosine transforms and a dense spatial synthesis. Storing the basis costs $n(k+1)$ scalars per source.

For $\rho>1$ let $b=a(\rho-\rho^{-1})/2$, $d=a(\rho+\rho^{-1})/2$ and assume $d^2+a^2\le1$. Put
$$
 D^2=\frac{(1+d)(1+a)}{(1-d)(1-a)},\quad
 s=\frac b{\sqrt{1+b^2}},\quad J=\sqrt{1+b^2}+b,\quad
 M=2N\sqrt\kappa(D^2-1)(1-s)^{-1/2}J^{N-1},
 \qquad \kappa=\max h_j/\min h_j .
$$
For every order in $[0,1]$, every history and every prefix the relative error in exact arithmetic is bounded by
$$
 \boxed{\displaystyle 4M\rho^{-(k+1)}/(1-\rho^{-1}).}
$$

**Complex continuation.** At a complex parameter $z$ inside the ellipse of semiaxes $d,b$ let $w=\sigma^{\alpha/2}\exp(\alpha\operatorname{atanh}z)$ and let $w_0$ denote the real value at the mode $x$. The ellipse lies inside the unit disk. On the boundary, $z=d\cos t+i b\sin t$, so the tangent of $2|\arg w|$ is bounded by
$$
 \frac{2b|\sin t|}{1-d^2+a^2\sin^2 t}\le\frac{2b}{1-b^2}.
$$
The bound uses $d^2+a^2\le1$ and monotonicity in $|\sin t|$. Thus $|\arg w|\le\arctan b$, which also holds inside by harmonicity. The log ratio $|\log(w/w_0)|\le\operatorname{atanh}d+\operatorname{atanh}a=\log D$ follows from the power series.

**Relative history bound.** For a fixed mode, keep its true scalar forcing unchanged as $z$ varies. Set $H=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ and $Q_j=(I-h_j wH)^{-1}$. Diagonalizing the fixed normal matrix gives
$$
 \|Q_j\|\le[(1+h_j^2|w|^2)(1-s)]^{-1/2},\qquad
 \|Q_j(I+h_jwH)\|\le\sqrt{(1+s)/(1-s)}=J .
$$
These bounds also ensure analytic dependence on $z$. In coordinates $(\delta v,w\delta u)$ the difference between the complex and true physical solutions evolves by this propagator plus
$$
 -Q_j\binom{h_j(w^2-w_0^2)(u_j+u_{j-1})}{0},
$$
where the unmarked displacements are the true ones. Its forcing norm is bounded by
$(1-s)^{-1/2}|w/w_0-w_0/w|\,(\|Y_j\|+\|Y_{j-1}\|)$.
The ratio difference is at most $D-D^{-1}$ by the hyperbolic sine series. Returning to the true energy coordinates costs at most $D$. The lower-triangular sum with entries bounded by $J^{N-1}$ has spectral norm at most $N J^{N-1}$ on every prefix. The neighboring sum costs at most two in unweighted time, and the conversion to the weighted time norm costs $\sqrt\kappa$. This yields $M$ times the true history norm for the analytic difference on the whole ellipse, including when the true history is zero.

**Interpolation.** Subtract the exact physical history at $x$ as a constant in $z$ and use the true energy coordinates. Chebyshev coefficients of the resulting vector-valued analytic function have norm at most $2M\rho^{-l}$ times the true norm at degree $l\ge1$, by integrating the Laurent series at radius $\rho$. Each higher cosine aliases on the root grid to zero or a signed cosine of degree at most $k$, bounded by one throughout the real interval. Therefore the interpolation error is at most twice the coefficient tail. Squaring and summing the inequalities over physical modes proves the all-source result without any divisors involving the conditioning of $B$.

**Concrete case.** For $\sigma=1024$, $\lambda\in[512,2048]$, $a=1/3$, $\rho=5/2$, one has $b=7/20$, $d=29/60$, $D^2=178/31$, $J<141/100$ and $(1-s)^{-1/2}<5/4$. Take $N=256$, $k=125$, $\kappa\le2048$. The exact rational comparison in [bounds.log](bounds.log) gives an upper bound below $7.57243\cdot10^{-7}$. This leaves about $2.42\cdot10^{-7}$ for all other errors at the requested tolerance. No rounding or runtime claim is made. A spectral support assumption on the exact load alone does not control roundoff exciting modes outside the interval, where the scaled Chebyshev recurrence can grow exponentially.

Run from the workspace root with `work/venv/bin/python -B work/cycle82/skeptic/check.py` and `work/venv/bin/python -B work/cycle82/skeptic/bounds.py`.
