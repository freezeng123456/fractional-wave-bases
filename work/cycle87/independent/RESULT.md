# Causal coding with occasional double rows

Use the setting and row coefficients of [C86](../../cycle86/passive/RESULT.md). The encoder is one fixed linear causal map, common to all frequencies and data. The schedule may use the entire known grid. A double row sends two coordinates and a scalar row sends one. Distortion is the energy ratio, so the norm factor is its square root. These are exact arithmetic results.

## Fixed layout and exact minimum budget

For double rows in $J$, run the C86 backward recurrence, except set $P_j=0$ at $j\in J$. Thus $P_{j+1}|z|^2$ is minimum continuation energy at frequency $b$ through the scalar rows strictly before the next double. Here $z=u_j+k v_j$, $h=h_j$, $k=h_{j+1}$, $h_{N+1}=0$. The optimal distortion is
$$D(J)=\max_j\sup_{v_{1:j}\ne0}\frac{E_b(j)+P_{j+1}|z|^2}{E_a(j)}.$$
Every scalar output has a nonzero diagonal coefficient by the lower norm bound on its prefix. Extend any prefix by zero outputs through that scalar run, which proves necessity. This argument also covers encoders that use arbitrary past data or send more than two coordinates at selected rows.

For attainment use C86's scalar row and at a double use $T=2h+P_{j+1} k^2$ and
$$y_{j,1}=\sqrt T\left(v_j+\frac{P_{j+1}k}{T}u_j\right),\qquad
 y_{j,2}=\sqrt{2h b^2+2hP_{j+1}/T}\,u_j.$$
Their energy is the current $b$-energy plus $P_{j+1}|z|^2$. Summing telescopes to the numerator. This causal code is invertible on its range with one scalar state. Row 1 never needs a double because its incoming state is zero.

For target $d$, compute the C86 forward coefficients $F_i$ for $d E_a(i)-E_b(i)$ independently of $J$. Reject if any prefix form fails positive semidefiniteness. Concretely require $F_1=C_1\ge0$. For $i\ge2$ require $G=F_{i-1}+A_i\ge0$. If $G>0$ set $F_i=C_i-B_i^2/G$. For $G=0$ require $B_i=0$ and set $F_i=C_i$. Require $F_i\ge0$ at every step. This computes the minimum prefix form for fixed outgoing state as $F_i|z|^2$. Thus $D(J)\le d$ precisely when all $F_i\ge P_{i+1}$.

Scan $i=N-1,\dots,1$. Compute the scalar candidate $P_{i+1}$ from $P_{i+2}$. If $F_i<P_{i+1}$ mark row $i+1$ double and replace $P_{i+1}$ by zero. This is an exact minimum-count algorithm in linear time. At each new mark, the interval from $i+1$ through the row before the next existing mark (or $N$) requires a double in every feasible code by zero continuation. These intervals are disjoint and the constructed code is feasible. A strict target uses positive definiteness and strict comparison throughout, marking on equality. For numerical implementation unresolved comparisons may conservatively add doubles after certifying strict prefix positivity. That rule can overestimate the required count.

## Sharp worst case without a growth limit

For every finite $d\ge(b/a)^2$ and $N$, exactly $N-1$ extra coordinates are necessary in the worst case. Double every row except the first to obtain $D\le(b/a)^2$. This universal distortion is itself sharp by a very large first step. For the lower bound fix any upper step $H>0$ and take $h_N=H$. Working backward, choose $\delta=h_{j-1}<h_j$ sufficiently small that
$$1+\frac{h_j b^2(\delta+h_j)^2}{(1+b^2 h_j^2)\delta(1+a^2\delta^2)}>d.$$
At each such pair set all previous velocities zero and $v_{j-1}=1$. If row $j$ is scalar, extending with zero output costs at least the one-row minimum future energy, giving the displayed lower bound. This forces every row after the first to be double, even on a bounded increasing grid. Repeating a single bad pair already forces density at least one half on an oscillatory grid.

## Bounded growth and the sharp long-gap limit

Suppose $h_{i+1}\le r h_i$ for fixed $r>1$. Put $\kappa=b/a$, $t_i=a h_i$, $w_i=a u_i$, $S_c=(a/2)E_{ac}=\sum t_i(|v_i|^2+c^2|w_i|^2)$. At a cut $j$ set $t=t_j$, $q=t_{j+1}$, $Z=w_j+q v_j$. Write $W_L$ for the supremum over grids and cuts of $[S_\kappa(j)+\text{minimum next }L\text{ rows of }S_\kappa]/S_1(j)$. Then
$$W_L\le\kappa^2(1+r+\cdots+r^L),\qquad W_L>r^L\ (L\ge1),\qquad \lim_{L\to\infty}W_L/r^L=1.$$

For the simple bound choose the first continuation $(v,w)=(-\kappa^2 q,1) Z/(1+\kappa^2 q^2)$ and then alternate $v$ keeping $w$ constant. With $A_L=(r^L-1)/(r-1)$ the added cost is at most
$$q A_L\frac{\kappa^2 |Z|^2}{1+\kappa^2 q^2}
\le \kappa^2 r A_L S_1(j).$$
This trial continuation bounds the encoder distortion. The actual decoder still uses the backward recurrence.

For the strict lower bound use $t_i=t_1 r^{i-1}$ with $t_1>0$ sufficiently small. Set $v_1=1$ and $v_i=(-1)^{i-1}c$ for $i\ge2$, $c=1+1/r$. Then $w_i=0$ for $i\ge2$ and
$$S_1(j)=c^2 t_j r/(r-1)-\Delta,\qquad \Delta=t_1(c^2 r/(r-1)-1-t_1^2)>0.$$
For any continuation of $L$ rows set $A=\sum_{s=1}^L t_{j+s}$, $T^2=\sum_{s=1}^L t_{j+s}^{-3}$, $U^2=\sum_{s=1}^L t_{j+s}|w_{j+s}|^2$. Iterating the velocity equation gives $|v_{j+s}-(-1)^s v_j|\le 2UT$. Thus the continuation costs at least
$$c^2 A-4c A UT+\kappa^2 U^2\ge c^2 A-4c^2 A^2 T^2/\kappa^2.$$
For fixed $L$ the last error is $O(1/t_j)$. Since $S_\kappa(j)\ge S_1(j)$ the numerator exceeds $r^L S_1(j)$ by at least $(r^L-1)\Delta-O(1/t_j)>0$ at every sufficiently late cut.

For the limiting upper bound normalize $S_1(j)=1$ and consider any sequence $L\to\infty$, extracting subsequences of $q$ in the extended positive half line.

* If $q\to0$, $|Z|^2$ stays bounded. For $t\ge1$ use the last row directly. Otherwise start after the last prefix row with $t_i\ge1$ (or at zero). Its outgoing state has squared modulus at most 2 since $t_{i+1}<1$. On all remaining small rows the increment of squared state is bounded by $(r+r^2)t_i(|v_i|^2+|w_i|^2)$ by C86's state identity. The trial continuation then costs $o(r^L)$.
* If $q$ stays in a compact positive interval, $t\ge q/r$ bounds $|Z|$. Enforce zero outgoing state on the next row by taking $(v,w)=(-1,t_{j+2}) Z/(q+t_{j+2})$. Its cost is bounded, and later rows vanish.
* If $q\to\infty$, $t\to\infty$. For any fixed $m$, the last $m$ prefix steps, when present, satisfy $t_{j-i}\ge t r^{-i}$. The velocity equation implies $v_{j-i}=(-1)^i v_j+O_{m,r}(t^{-3/2})$ there since each $|w_{j-i}|\le r^{i/2}/\sqrt t$. If $j<m$, extend the same comparison back to $v_0=0$. Therefore $\sqrt t |v_j|\le(\sum_{i=0}^{m-1}r^{-i})^{-1/2}+o(1)$. In the trial bound use $\kappa |Z|/\sqrt{1+\kappa^2 q^2}\le |v_j|+|w_j|/q$ and $q/t\le r$. After division by $r^L$ the limsup is at most $1/(1-r^{-m})$. Let $m\to\infty$.

In particular, a periodic double every $L+1$ rows suffices when $d\ge\kappa^2(1+\dots+r^L)$. With $K$ doubles the last $N-1$ rows can be arranged with at most $\lfloor (N-1)/(K+1)\rfloor$ successive scalars. Conversely, if $d\le r^L$, every block of $L$ late rows on the same geometric grid must contain a double. Hence for fixed $r,\kappa$ and large $d$, worst-case minimum density as $N\to\infty$ is asymptotic to $\log r/\log d$. This bounded-growth obstruction allows arbitrarily large steps, unlike the unrestricted-ratio construction above.

Some thresholds are exact. For $\kappa=1$, $W_1=1+r$ by $t_1=1/\sqrt r$, $t_2=\sqrt r$ and $v_1=1$. For general $\kappa$, if $\kappa^2(1+\cdots+r^L)\le d\le r^{L+1}$, the worst asymptotic minimum double density equals $1/(L+1)$ by the two bounds above, allowing $L=0$.

## Finite-horizon minimax law, including the first block

For fixed $r>1$, $\kappa\ge1$, define
$$D_{N,K}=\sup_{h_{i+1}\le r h_i}\ \min_{|J|\le K}D(J),\qquad 0\le K<N.$$
No absolute step cap is imposed. Uniformly over $N,K$,
$$\boxed{D_{N,K}=\Theta_{r,\kappa}\left(r^{(N-K)/(K+4/3)}\right).}$$
In particular, without doubles the exponent is $3N/4$ up to a bounded additive error. The first scalar block can be $4/3$ as long as later scalar blocks. The offset $4/3$ matters for a fixed small budget. Using $N$ instead of $N-K$ in the exponent changes the estimate by a factor less than $r$.

### Upper bound

Normalize $S_1(j)=1$. Suppose the first $m$ rows are scalar. At cut $1\le j<m$ write $\ell=m-j$. The generic continuation costs $O_{r,\kappa}(r^\ell)$. For the first block one can improve this. Expanding the velocity recurrence back to the zero initial state,
$$Z=q\sum_{i=1}^j(-1)^{j-i}(t_i^{-1}+t_{i+1}^{-1})w_i,\qquad
\frac{|Z|^2}{q}\le q\sum_{i=1}^j\frac{(t_i^{-1}+t_{i+1}^{-1})^2}{t_i}
\le \frac{(1+1/r)^2}{1-r^{-3}}\frac{r^{3j}}{q^2}.$$
Here $t_i\ge q r^{-(j+1-i)}$. The alternating trial costs at most $A_\ell |Z|^2/q$, hence $O_r(r^{\ell+3j}/q^2)$.

If $q\ge1$, imposing zero outgoing state on the first continuation row as above costs at most
$$(q^{-1}+\kappa^2 q)|Z|^2\le(q^{-1}+\kappa^2 q)(1+q^2)r/q=O_{r,\kappa}(q^2).$$
Taking the smaller of these bounds and the generic one gives cost
$$O_{r,\kappa}\left(r^{\min(\ell,(\ell+3j)/2)}\right)=O_{r,\kappa}(r^{3m/4}),$$
as $\min(m-j,m/2+j)\le3m/4$. If $q<1$, the earlier small-state estimate gives $|Z|^2\le2+r+r^2$. Set all continuation velocities zero until the first step at least 1, keeping $w=Z$. That first larger step, if present, is at most $r$ and can enforce zero outgoing state at bounded cost. Total cost is $O_{r,\kappa}(m)=O_{r,\kappa}(r^{3m/4})$.

Write $\alpha=(N-K)/(K+4/3)$. Place $K$ doubles with at most $\lceil4\alpha/3\rceil$ scalars before the first and at most $\lceil\alpha\rceil$ scalars between doubles and after the last. The capacities sum to at least $N-K$. Apply the improved bound to the first block and the generic one to all other cuts, including cuts directly after a double. This proves the upper estimate.

### Matching grid

Let $p=\lfloor\alpha/3\rfloor$. If $p<2$, the trivial bound $D\ge1$ suffices up to a factor $r^6$. Otherwise put $L=3p$ and choose
$$t_1=C_r r^{p/2},\qquad C_r^2=\frac{8}{(r-1)(1-r^{-3})},\qquad t_i=t_1 r^{i-1}.$$
After row $p$ at least $N-p-K\ge(K+1)L$ scalar rows remain. Every schedule has a run of $L$ scalars after some cut $j\ge p$. Use the previous alternating prefix with $c=1+1/r$, so
$$S_1(j)\le t_1^3+c^2 t_j/(1-1/r)\le [C_r^2 r+c^2/(1-1/r)]t_j.$$
For the run following that cut use the previous $A,T$ estimate. Since $t_j\ge C_r r^{3p/2-1}$,
$$\frac{4 A T^2}{\kappa^2}\le\frac{4r^L r^{-2}}{(r-1)(1-r^{-3}) t_j^2}\le\tfrac12.$$
Thus every continuation costs at least $c^2 A/2\ge c^2 t_j r^L/2$. Zeroing the scalar outputs forces $D\ge c'_r r^L\ge c'_r r^{\alpha-3}$ for a positive constant independent of $N,K$, as required.

## Capped finite-gap profile

Let $W_L(H)$ be the same one-cut supremum as $W_L$, now with $t_i=a h_i\le H$. Assume $H\ge1$ and $L\ge1$. Define
$$A_L(x;H)=\sum_{s=0}^{L-1}\min(x r^s,H),\qquad
x_*^3=\min\{A_L(x_*;H),H^2\},\quad 1\le x_*\le H.$$
The root exists and is unique since $x^2$ increases and the right side divided by $x$ is nonincreasing. Then, uniformly in $L,H$,
$$\boxed{W_L(H)=\Theta_{r,\kappa}(x_*^2).}$$
This describes the transition with finite gaps. The sharp constant for unlimited lengths is separately treated in [C86's audit](../../cycle86/proof/AUDIT.md).

For the upper estimate use the audit's preliminary bounds in units $t_i=a h_i$. Applying the future bounds at frequency $a$ and then multiplying by $\kappa^2$ suffices. The missing factor 2 in our energy convention only changes constants. For $q\le1$ the ratio is uniformly bounded. For $q\ge1$, $|Z|^2/S_1(j)=O_r(q)$ and the future coefficient is $O_\kappa(\min(q,H^2/q^2))$, with $1\le H<2$ covered by the first bound. The alternating continuation also gives coefficient at most $A_L(q;H)/q^2$. Thus the excess ratio is
$$O_{r,\kappa}\big(\min\{q^2,H^2/q,A_L(q;H)/q\}\big)=O_{r,\kappa}(x_*^2).$$

For the lower estimate put $q=x_*$ and $n=\lceil\log_r q\rceil$. Use $t_1=t_2=q r^{-n}$, then $n$ growth steps of ratio $r$ ending at $t_j=q$. Choose $v_1=1$ and $v_i=2(-1)^{i-1}$ thereafter through $j$. This gives $w_j=0$, $S_1(j)=O_r(q)$. Set $t_{j+s}=\min(q r^{s-1},H)$ for $1\le s\le L$. Stop estimating after the shortest initial part of this tail with sum $A\ge q^3$. Such a part exists by the root equation, and $A\le(1+r)q^3$ by the growth cap. Its $T^2=\sum t_{j+s}^{-3}$ is bounded by
$$T^2\le\frac{q^{-3}}{1-r^{-3}}+A/H^4=O_r(q^{-3}),$$
using $q^3\le H^2$. In the velocity comparison from the strict lower bound, take the weighted norm before squaring. For $V=\sum t_{j+s}|v_{j+s}|^2$ this gives $2\sqrt A\le\sqrt V+2\sqrt A\,UT$. Therefore
$$V+\kappa^2 U^2\ge\frac{4 A}{1+4AT^2/\kappa^2}\gtrsim_r q^3.$$
Divide by the prefix cost. All constants are independent of $L,H$. For $H<1$ the small-step bounds already give $W_L(H)=\Theta_{r,\kappa}(1)$.
