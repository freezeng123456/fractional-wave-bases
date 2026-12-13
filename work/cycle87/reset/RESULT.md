# Minimum extra coordinates for a prescribed prefix distortion

The minimum equals the number of intervals produced by a backward greedy scan. Those intervals are disjoint on the eligible rows. Each interval forces one extra coordinate for **any** causal linear code. A code with only two outputs on the chosen rows achieves the target. Planning takes linear arithmetic work in the number of steps.

## Scope and notation

Use the [scalar setting](../../cycle86/passive/RESULT.md) with known positive half-steps $h_j$, $h_{N+1}=0$, zero start and $u_j-u_{j-1}=h_j(v_j+v_{j-1})$. All scalar histories over the reals or complex numbers are allowed. One fixed linear encoder using current and past data outputs one or more scalars per time, with optional extras restricted to a set $S$ (default all rows). Normalize the common lower bound to one by scaling the code. For $E_w(i)=\sum_{j\le i}2h_j(|v_j|^2+w^2|u_j|^2)$ the exact target at every prefix is
$$
 E_b(i)\le\|Y_{1:i}\|^2\le D E_a(i),\qquad 0<a\le b.
$$
These endpoints suffice for all $a\le w\le b$. The norm distortion is $\sqrt D$. Row 1 never needs an extra coordinate.

At row $j$ write $h=h_j$, $k=h_{j+1}$, $s=h+k$, $x=z_{j-1}=u_j-hv_j$, $z=z_j=u_j+kv_j$. The state satisfies $z=x+sv_j$ with $z_0=0$. The row form $2h(c|v_j|^2+e|u_j|^2)$ on $(x,z)$ has entries and determinant
$$
 (A,B,C)=\frac{2h}{s^2}(c+e k^2,-c+e hk,c+e h^2),\qquad \Delta=4h^2ce/s^2 .
$$

## Three passes and exact decision boundaries

**1. Budget.** Require $D\ge1$. With $(c,e)=(D-1,Da^2-b^2)$ compute
$$
 F_1=C_1,\qquad G_j=F_{j-1}+A_j,\qquad F_j=(\Delta_j+C_j F_{j-1})/G_j\quad(j\ge2).
$$
Any $F_j<0$, $G_j<0$, or $G_j=0$ with $B_j\ne0$ means infeasible, even with unlimited extras. For $G_j=B_j=0$ use $F_j=C_j$. These rules minimize $D E_a(j)-E_b(j)$ over the preceding history at fixed $z_j$, producing $F_j|z_j|^2$. For fixed $z_j$ the preceding state is free since $s>0$. A negative pivot or a nonzero cross term at a zero pivot makes the minimum unbounded below. Degeneracies including $a=b,D=1$ are covered.

**2. Placement.** Switch to $(c,e)=(1,b^2)$ for the rest of the algorithm. Define
$$
 T_j(p)=A_j-\frac{B_j^2}{C_j+p}=\frac{\Delta_j+A_jp}{C_j+p}>0\qquad (p\ge0).
$$
The second form uses positive quantities. Initialize $p=K=0$, $q=r=N+1$ and an empty placement. For $j=N,\ldots,2$ do the following.

* Set $p\gets T_j(p)$. If $j\in S$, set $q\gets j$ and $K\gets0$. Otherwise set $K\gets T_j(K)$.
* If $p\le F_{j-1}$, continue.
* If $K> F_{j-1}$, declare infeasibility under $S$.
* Otherwise record the witness $[j,r-1]$, select row $q$, set $r\gets q$ and $p\gets K$.

When all rows are eligible, a failed cut immediately selects $j$ and sets $p=0$. The second candidate $K$ can be dropped.

**3. Coefficients.** For the selected set $R$, start with $P_{N+1}=0$. In reverse order compute $t_j=T_j(P_{j+1})$ and set $P_j=0$ on $R$, $P_j=t_j$ elsewhere. This pass can be merged with placement if all rows are eligible. Storage is linear for coefficients and one scalar for the state. Complexity counts arithmetic operations. Exact rational comparisons may use growing integer lengths.

## Why arbitrary causal maps cannot improve the placement

For any proposed set $R$ of rows with at least two outputs, the necessary and sufficient cut conditions after the budget check are
$$
 P_{i+1}\le F_i\quad(1\le i\le N).
$$
At every ordinary row the current velocity coefficient is nonzero. Otherwise the impulse at that row would violate its prefix lower bound. Thus an arbitrary prefix ending at $i$ admits a continuation with **zero outputs** until just before the next row in $R$, or through $N$ if there is none. The code norm stays fixed. Completing the square in $z$ in the $b$-energy plus $p|z|^2$ gives minimum $T_j(p)|x|^2$. Consequently the lower bound at the last ordinary row forces the code's prefix norm squared to cover $E_b(i)+P_{i+1}|z_i|^2$. The budget gives the displayed inequality. It holds regardless of the number of coordinates on an extra row, the amount of encoder memory, or the chosen causal basis.

For sufficiency put $p=P_{j+1}$, and output
$$
 y_j=\sqrt{C_j+p}\left(z+\frac{B_j}{C_j+p}x\right),\qquad
 r_j=\sqrt{t_j}\,x\quad\text{only on }R.
$$
The same square completion gives
$$
 |y_j|^2+\mathbf1_{j\in R}|r_j|^2
 =2h(|v_j|^2+b^2|u_j|^2)+P_{j+1}|z|^2-P_j|x|^2.
$$
Summing gives equality in the prefix lower obstruction simultaneously for every cut. At the terminal row the total code energy equals $E_b(N)$. Adding a coordinate thus removes the prior state's charge at the previous cut while preserving the terminal energy.

For a direct optimality witness consider every pair $i<t$ satisfying
$$
 T_{i+1}\circ\cdots\circ T_t(0)>F_i .
$$
Every feasible set must intersect $[i+1,t]$, by monotonicity of $T_j$. Conversely a failing cut gives such an interval ending just before the next selected row, so hitting all these intervals suffices. No enumeration is needed. In the reverse scan $r$ is the next chosen row, $p$ is the cost through $r-1$, and $K$ is the cost up to the first eligible row $q$ exclusive (through $N$ if none). A violation forces a hit in $[j,r-1]$. If $K$ also exceeds the cap then $[j,q-1]$ contains no eligible hit. Otherwise $q<r$ is the earliest eligible hit, and resetting there satisfies the cut without worsening any already checked cut. Every subsequently produced witness ends before $q$, so it shares no eligible element with the current one. The resulting packing of mandatory intervals certifies the minimum.

## Stable realization and what it assumes

The streaming encoder can use both physical input fields. Put $L^2=2h(1+b^2h^2)+ps^2$. Use
$$
 y_j=\frac{(2h+psk)v_j+(2h^2 b^2+ps)u_j}{L},
 \quad r_j=\sqrt{t_j}(u_j-hv_j).
$$
No subtraction of nearly equal Riccati quantities occurs in the coefficients. Assume the contributions to each two-term sum, including coefficient errors and final rounding, have relative errors at most $\eta$ (or componentwise for complex data). Write $q_j=\sqrt{2h}(v_j,a u_j)$. The impulse at row $j$ gives $L^2\le 2hD(1+a^2h^2)$. The two nonnegative coefficients on $q_j$ for $y_j$ have dot product $L/\sqrt{2h}$ with $(1,ah)$, so the smaller is at most $\sqrt D$. For the extra row the smaller summand magnitude is at most
$$
 \sqrt{t_j}\min(h|v_j|,|u_j|)
 \le \frac{h\sqrt{t_j}}{\sqrt{2h(1+a^2h^2)}}\|q_j\|
 \le\sqrt D\|q_j\|,
$$
using $h^2 t_j\le h^2 A_j\le 2h(1+b^2h^2)\le 2hD(1+a^2h^2)$. For either output the sum of absolute summands is bounded by its absolute value plus twice the smaller summand magnitude. Thus for every prefix,
$$
 \|\widehat Y-Y\|\le (1+2\sqrt2)\eta\sqrt{D E_a}.
$$
This includes cancellation between the two terms. Write $\rho=(1+2\sqrt2)\eta$. If $\rho\sqrt D<1$, the perturbed energy distortion is bounded by $D(1+\rho)^2/(1-\rho\sqrt D)^2$. A strict machine target needs corresponding slack. Input state integration from velocities alone requires its own error analysis.

For synthesis take $\alpha=\sqrt{2h}$, $\beta=b\alpha$, $\gamma=\sqrt p$, $d=(\alpha,h\beta,s\gamma)$, $e=(0,\beta,\gamma)$. Then $L=\|d\|$, $J=\|d\times e\|=L\sqrt{t_j}$, and $d\times e=(-k\beta\gamma,-\alpha\gamma,\alpha\beta)$. Form orthonormal columns
$$
 f=d/L,\qquad g=((d\times e)/J)\times f.
$$
With $w=r_j$ at a selected row and $w$ the previous scaled state at other rows (initially zero), use
$$
 f y_j+g w=(\alpha v_j,\beta u_j,\sqrt p\,z_j).
$$
Indeed $d v_j+e x$ has this right-hand side and projections $y_j,\sqrt{t_j}x$. Only the third entry passes to the next row. Before a reset that entry is identically zero. The decoder on a prefix is an isometry into the weighted fields plus final state, even on arbitrary perturbed codes. If each block application incurs norm error at most $\epsilon\|(y_j,w)\|$, then the error at prefix $i$ is at most $((1+\epsilon)^i-1)\|Y_{1:i}\|$ by composing the maps on past fields, state and remaining code. This avoids division by a small state weight.

These estimates assume bounded coefficient and arithmetic errors. The demonstration code does not certify those bounds. Use exact or outward-rounded decisions in planning and require verified coefficient enclosures, normal-range arithmetic or explicit absolute allowances, and slack when claiming a machine guarantee. For positive $p$, $0\le p T_j'(p)/T_j(p)\le1$, so the positive backward map is nonexpansive in log scale. The budget recurrence can have cancellations when $Da^2<b^2$.

## Obstructions and development checks

* Uniform $a=b=1$, $h=1$ gives $B=0$, $T_j=1$ and $F_i=D-1$ at every nonterminal cut. All $N-1$ extras are necessary for $1\le D<2$. At $D=2$ none are necessary.
* Uniform $a=b=1$, $h=1/2$, $D=19/10$, $N=7$ passes every one-row continuation test. Indeed $T_j(0)=4/5$ and $F_i\ge9/10$ before termination. Yet $[4,5]$ and $[6,7]$ are mandatory. Selecting rows 4 and 6 is optimal.
* For any finite $D\ge (b/a)^2$, set a last step $H$ and recursively choose each predecessor $\delta$ so small relative to the next $H$ that
$$
 \frac{H b^2(\delta+H)^2}{1+b^2 H^2}>
 \delta[(D-1)+(Da^2-b^2)\delta^2].
$$
The left side has positive limit at fixed $H$. An impulse at the predecessor followed by the minimum-cost single continuation forces an extra at that next row. Hence even for large $D$ every row after the first can be mandatory. For $D<(b/a)^2$ some grids already fail the budget check, e.g. one sufficiently long step.

[reset.py](reset.py) gives a rational planner and a moderate-range floating demonstration. [check.py](check.py) independently forms dense prefix Gramians in velocity coordinates, eliminates future velocities, and enumerates placements and eligibility masks on tiny grids. [check.log](check.log) records 46 schedules and targets, 1,013 eligibility cases and an empirical reconstruction check. No PDE workloads or timing runs were used.

[The equal-component extension](SLOTS.md) allows arbitrary cross-component mixing and independent integer storage limits on each row.
