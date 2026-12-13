# Independent audit and a sharp law for grids with increasing steps

This audit concerns exact arithmetic in [the scalar encoder note](../passive/RESULT.md). It assumes a known finite grid, zero start, arbitrary velocity histories, the same code at all frequencies, and a separate norm comparison at every prefix. There are no floating-point or timing claims.

## Verdict and scope

The minimax proof works. For a lower triangular invertible encoder, every chosen input prefix admits a continuation whose remaining outputs all vanish. The terminal lower inequality and the prefix upper inequality then force the stated quotient. The cost-to-go completion has positive pivots, and each encoded row determines the new state because $h+k>0$. Summing the completed squares gives equality in the lower bound on the code's prefix Gramian. The strict Schur checks are equivalent to $d>D_*$ because a failed pivot already violates positive definiteness at the indicated cut. The determinant in both recursions is $4h^2ce/(h+k)^2$. The proof even covers any encoder for which every input prefix admits such a zero-output continuation, including nonlinear causal bijections with causal inverses. Extra output coordinates or a restricted input class can invalidate the continuation argument.

The decreasing-grid polynomial bounds check out. In the first branch the residual after subtracting the asserted lower bound on $Q$ is $2(t+w)^3+4tw(t+w)^2$. In the last branch $7r+1/r\ge 2\sqrt7>5$. In both sharp examples, write $q=1$ or $4/3$ for the limiting tail cost divided by $b$. With $\lambda$ the specified top eigenvalue, $hc=q/[2(\lambda-1)]\le1/(2\kappa)$ at the chosen step. Hence the prescribed growing mode works even when $a=b$. The first row has vanishing relative cost, and both limiting constructions are legitimate suprema over finite lengths. Constant-step $P=b$ is the infinite-tail fixed point. A finite zero-terminal-cost tail need not have that value. The divergence and boundedness claims for growing steps also hold. Below is a sharp replacement for their order estimates.

## A positive two-pass test without bisection

Let $K_j=\sup |z_j|^2/E_a(j)$ and $S=\max_{j<N} P_{j+1} K_j$, with empty maximum zero. The same forward elimination as in the note, now at $(c,e)=(1,a^2)$, gives
$$
 K_0=0,\qquad K_j=\frac{1+A_j K_{j-1}}{C_j+\Delta_j K_{j-1}},
 \quad \Delta_j=4h_j^2 a^2/(h_j+h_{j+1})^2 .
$$
Together with the backward $P$ pass, all arithmetic in this bound uses nonnegative quantities. The exact minimax formula immediately yields
$$
 1+S\le D_*\le \kappa^2+S.
$$
Thus the test is exact when $a=b$. For fixed $\kappa$, bounded $S$ is necessary and sufficient for bounded distortion on any collection of grids. The additive gap is at most $\kappa^2-1$. If this interval straddles a decision threshold the original strict test still applies. These are real-number bounds. Directed enclosures and separate charges for executing the encoder and decoder would be necessary for an arithmetic certificate.

## Sharp worst case under a growth ratio and a cap

Fix $r>1$ and $\kappa=b/a\ge1$. Let $Z=bH$ and take the supremum over arbitrary finite lengths with $0<h_i\le H$ and $h_{i+1}\le r h_i$. Then
$$
 \boxed{\displaystyle
 \sup D_*\sim \frac{r-1}{3(2C_r)^{1/3}}\, Z^{4/3},\qquad
 C_r=\frac{(1+1/r)^2}{2(1-r^{-3})}
 }\qquad (Z\to\infty).
$$
The norm factor grows as $Z^{2/3}$. The equivalence is for fixed $r>1$, with no uniformity claimed as $r\downarrow1$ or $\kappa\to\infty$.

Normalize to $b=1$ by multiplying half-steps and displacements by $b$ and both energies by $b$. This preserves the quotient and each product $P_{j+1}K_j$. Write $t_i$ for normalized half-steps. At a cut just before a step $t$, write $K$ for the past reachability coefficient, and $p$ for the future minimum cost coefficient. The incompletely observed scalar at this cut is $x=u_{i-1}+t v_{i-1}$. In each row with step $t$ and positive successor $w$ introduce incoming $s=x/t$ and outgoing $s'=z/w$. The kinematic identity is
$$
 s+s'=(1/t+1/w)u,\qquad v=u/t-s=s'-u/w .
$$

### Preliminary bounds

Uniformly in both portions of the grid,
$$
 K\le C_{r,\kappa}\max(1,t),\qquad
 p\le4\max(1,t),\qquad t^2p\le Z^2\quad (Z\ge2).
$$
For $K$, a preceding row of size $h$ gives $K\le(\kappa^2+t^2)/(2h)$, which suffices if $t\ge1$ or $h\ge1$ since $h\ge t/r$. Otherwise use the increment identity in the note, bounding the squared state increase by $[(1+r)\kappa/2+r/2]$ times that row's energy. Induction proves the first inequality. For $p$, forcing $z=0$ costs $2t(1+w^2)/(t+w)^2$ per unit incoming squared state. This suffices when $t\ge1$ or $w\ge1$. For $t,w<1$ take $v=-x/(1+t+w)$, which costs at most $4(|x|^2-|z|^2)$, and apply backward induction.

For the last bound the terminal coefficient is $2t/(1+t^2)$. Else use monotonicity in $p'$ and substitute $p'\le Z^2/w^2$ in the backward recurrence. The inequality for $p$ reduces with $\rho=w/t$ to
$$
 (1+\rho)^2+2t(\rho^2-1)/Z^2-4(tw/Z^2)^2\ge0.
$$
For $\rho\ge1$ use $tw\le Z^2$. For $\rho\le1$ use $2t/Z^2\le1$ and $tw/Z^2\le\rho$ to get $2\rho(1-\rho)\ge0$.

Consequently $Kp/Z^{4/3}\to0$ along any sequence with $t/Z^{2/3}\to0$ or $\infty$. Only cuts with $t/Z^{2/3}\to\sigma\in(0,\infty)$ can contribute to the leading constant.

### Past cost

For $t\to\infty$,
$$
 \limsup K/t\le (r-1)/2 .
$$
Normalize $s=1$ at the cut. Minimum prefix energy is $W=t^2/K$. It suffices to consider sequences with $W=O(t)$. For fixed $m$, each of the last $m$ past steps, when present, is at least $t/r^m$. Thus all their displacements are bounded by the energy hypothesis. The identity for $s+s'$ shows that the incoming and outgoing normalized states alternate sign with modulus $1+o(1)$ back through these rows. Fewer than $m$ rows would contradict the zero start for large $t$. The velocities also have modulus $1+o(1)$. Hence $W/t\ge(2-o(1))\sum_{l=1}^m r^{-l}$. Now let $m\to\infty$.

The bound is attained by past steps $t/r^m,\ldots,t/r$ with $m$ chosen so $t/r^m\to0$. Alternating velocities $+1,-1,+1,\ldots$ keep the displacement equal to $t/r^m$. Their prefix energy is asymptotic to $2t/(r-1)$ and $|x|\sim t$.

### Future cost

Define $q=1/(t^2p)$. The backward recursion in the note gives, for positive successor $w$,
$$
 q=\frac{d(t,w)+(1+t^{-2})q'}{1+w^{-2}+2tq'},
 \qquad d(t,w)=\frac{(1/t+1/w)^2}{2t}.
$$
The map is nondecreasing in $q'$. On a last row $q=(1+t^2)/(2t^3)$. For any sequence with $t/Z^{2/3}\to\sigma\in(0,\infty)$,
$$
 \liminf Z^2q\ge 1+C_r/\sigma^3 .
$$
Prove this for the partial constants $C_0=0$, $C_{m+1}=(1+1/r)^2/2+r^{-3}C_m$, then let $m\to\infty$. The base case is the cap bound $t^2p\le Z^2$. Pass to a subsequence realizing the lower limit and with $w/t\to\rho\in[0,r]$, treating a terminal row separately as it gives divergence. If $\rho=0$, monotonicity at $q'=0$ gives $q\ge1/[2t(1+w^2)]$, so $Z^2q\to\infty$. If $\rho>0$ insert the induction lower bound for $q'$ into the monotone recursion. The denominator at the inserted bound tends to one, giving
$$
 \liminf Z^2q\ge 1+\frac{(1+1/\rho)^2/2+\rho^{-3} C_m}{\sigma^3}
 \ge1+C_{m+1}/\sigma^3 .
$$

For attainment ramp the future steps $t,tr,tr^2,\ldots$ up to $Z$, clipping the last increase at $Z$, and append sufficiently many constant $Z$ rows that their cost coefficient tends to one. The number may depend on $Z$. Iterating $s+s'=(1/t_i+1/t_{i+1})u_i$ to the first $Z$ row and applying weighted Cauchy–Schwarz gives
$$
 q\le \sum_{i\text{ on ramp before }Z} d(t_i,t_{i+1})+(1+o(1))/Z^2 .
$$
Indeed $q$ is the supremum of squared initial normalized state divided by future energy, and one may discard all ramp velocity costs. Every full ratio contributes a geometric term, with the clipped final one $O_r(Z^{-3})$. This attains the bound.

### Optimizing the cut

The two parts combine independently at the cut. For $t\sim\sigma Z^{2/3}$ the limiting upper bound on $Kp/Z^{4/3}$, attained by the joined grid, is
$$
 \frac{r-1}{2}\frac{\sigma^2}{\sigma^3+C_r}.
$$
Its maximum occurs at $\sigma^3=2C_r$. The preliminary bounds exclude both ends, and $D_*-S$ is bounded at fixed $\kappa$, proving the equivalent.

## Prior work and limits on attribution

The shorted positive operator is the general quadratic form obtained by minimizing over a complementary subspace. See [Anderson and Trapp, *Shorted Operators II* (1975)](https://doi.org/10.1137/0128007) and the variational treatment in [Friedrich, Günther and Klotz, *A generalized Schur complement for nonnegative operators on linear spaces* (2018)](https://doi.org/10.1215/17358787-2017-0061). For a positive definite terminal Gramian $G=L^*L$ with $L$ lower triangular, shorting to a prefix gives exactly $L_{11}^*L_{11}$ by canceling the remaining output. This is the general mechanism behind the finite minimax identity. [Skaf, *Solving the LQR Problem by Block Elimination*](https://stanford.edu/class/ee363/notes/riccati-derivation.pdf) supplies the related Riccati elimination background. The scalar step-dependent constants and growth law require separate arguments. This is a focused background check only and does not establish novelty.
