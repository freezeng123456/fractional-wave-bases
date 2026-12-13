# Optimal causal scalar compression on a known grid

Assume positive half-steps, zero start, $u_j-u_{j-1}=h_j(v_j+v_{j-1})$, $0<a\le\omega\le b$. Write $E_\omega(j)=\sum_{i\le j}2h_i(|v_i|^2+\omega^2|u_i|^2)$. For an invertible lower triangular map from $v$ to $y$, minimize $D=M/m$ in $m E_\omega(j)\le\sum_{i\le j}|y_i|^2\le M E_\omega(j)$ simultaneously. The norm factor is $\sqrt D$. Divide $y_j$ by $\sqrt{2h_j}$ for weighted storage. The grid may be known before any data arrive. All results here are exact-arithmetic statements.

## Exact finite answer, two scalar passes

Set $h=h_j,k=h_{j+1},s=h+k$ and $h_{N+1}=0$. Incoming $x=u_{j-1}+h v_{j-1}$ and outgoing $z=u_j+k v_j$ give $v_j=(z-x)/s$, $u_j=(k x+h z)/s$. The row $2h(c|v_j|^2+e|u_j|^2)$ has coefficients
$$
 (A,B,C)=\frac{2h}{s^2}(c+e k^2,-c+e hk,c+e h^2)
$$
on $(|x|^2,2\Re(\bar x z),|z|^2)$. For $(c,e)=(1,b^2)$ run backward from $P_{N+1}=0$,
$$
 R_j=C+P_{j+1},\qquad P_j=\frac{4h^2 b^2/s^2+A P_{j+1}}{R_j},
 \qquad y_j=\sqrt{R_j}(z+B x/R_j).
$$
Completing the square proves $P_j|x|^2$ is the minimum remaining $b$-energy from row $j$. It also gives $\sum_{i\le j}|y_i|^2=E_b(j)+P_{j+1}|z|^2$. The output determines $z$, hence both fields, with one scalar state. The sharp optimum is
$$
 D_* =\max_{1\le j\le N}\sup_{v_{1:j}\ne0}
 \frac{E_b(j)+P_{j+1}|z|^2}{E_a(j)}.
$$
Indeed for any invertible causal encoder continue the output by zeros. Its unchanged norm must cover $m$ times the whole $b$-energy, at least $m$ times this numerator. The proposed encoder attains the bound.

Test $d>D_*$ in linear time. Recompute $(A,B,C)$ with $(c,e)=(d-1,da^2-b^2)$. Set $F_1=C_1$ and require $F_1>P_2$. At each later row require $G=F_{j-1}+A_j>0$ and
$$
 F_j=(4h^2 c e/s^2+C_j F_{j-1})/G>P_{j+1}.
$$
This eliminates all past variables at fixed $z$ in $d E_a(j)-E_b(j)$ by Schur complements. Trial coefficients may be indefinite. Rational data permit exact checks. With intervals require strict separated inequalities, otherwise increase precision or refuse.

## Sharp uniform and decreasing-grid limits

Put $\kappa=b/a$. For uniform grids the sharp supremum over lengths is $1+\kappa^2$. For nonincreasing steps it is
$$
 \lambda_{\max}\begin{pmatrix}1&4\kappa/3\\4\kappa/3&\kappa^2\end{pmatrix}.
$$
In both cases $|z|^2-|x|^2=2(h+k)\Re(\bar u_jv_j)+(k^2-h^2)|v_j|^2\le4h|u_jv_j|$. This holds at every cut before $N$. It gives the bounds if $P_{j+1}/b\le1$ and $4/3$, respectively. On constant steps $P=b$ is a fixed point, and $y=\sqrt{2h}(v+b u)$ is an equivalent infinite-tail choice since $\|y_{1:j}\|^2=E_b(j)+b|z|^2$ using $k=h$ at all cuts.

For the decreasing case set $t=bh$, $w=bk$, $p'=P_{j+1}/b$. Inductively $P_j/b\le\min(1+2t,4/3)$. To prove a proposed upper bound $p$ check
$$
 Q=p[(t+w)^2p'+2t(1+t^2)]-2t(1+w^2)p'-4t^2\ge0
$$
at the upper bound on $p'$ by monotonicity of the Riccati map. For $p=1+2t,p'=1+2w$, $Q\ge(t-w)^2+2t(t^2-w^2)+4t(t^3-w^3)$. For $p=4/3$ and $w\le1/6$, substitute $p'=1+2w$ to obtain $3Q=2t(1-2t-w)^2+4w^2(1+2t+2w-3tw)\ge0$. For $w\ge1/6$ take $p'=4/3$, $r=w/t$. Then $9Q/(4t^2)=-5+8r+4r^2+6t(1-r^2)\ge-5+7r+4r^2+1/r>0$.

For sharpness take a long uniform prefix with $bh=1/2$ and the same step immediately after the cut. A long constant tail gives $P_{j+1}/b\to1$ since the uniform Riccati iteration increases from zero to its positive fixed point. If instead that first continuation step is followed by a long constant tail of step $w/b$ then $w\downarrow0$ gives $P_{j+1}/b\to4/3$ by the displayed map. On the prefix choose $(v_i,a u_i)$ parallel to the maximizing positive eigenvector (off-diagonal $\kappa$ or $4\kappa/3$) after a nonzero first row. Its ratio $c=v_i/u_i$ satisfies $0<hc<1$, so the state grows by $(1+hc)/(1-hc)>1$ per row. The first-row mismatch vanishes in relative energy.

## Why growth matters

Two steps $\delta,H$ with $v_1=1$ force
$$
 D_*\ge\frac{\delta(1+b^2\delta^2)+H b^2(\delta+H)^2/(1+b^2H^2)}
 {\delta(1+a^2\delta^2)}.
$$
Even fixed $H>0$ gives divergence as $\delta\downarrow0$.

Bounding consecutive growth alone by $r>1$ also fails if $bH$ is unrestricted. A long uniform $H$ prefix with next step $H$ reaches state $z$ with $E_a\to a|z|^2$ at fixed $z$, by $v_i=a u_i$ after the first step. Choose $H>1/a$. On the remaining rows renumber $h_i=H r^{i-1}$ up to $h_L\ge b^2 H^3$. Iterating the velocity equation gives $|z|/H\le |v_L|+\sum_i 2|u_i|/h_i$. Weighted Cauchy yields
$$
 P_{j+1}\ge [H^2/(2h_L)+2/(b^2 H(1-r^{-3}))]^{-1}.
$$
Thus $D_*$ diverges with $H$.

With both $k/h\le r$ ($r\ge1$) and $h\le H$, a simple bound independent of the smallest step does hold. The test continuation $v=-b x/(1+bs)$ gives $z=x/(1+bs)$ and row energy at most $2b(1+bH)(|x|^2-|z|^2)$. Hence $P_j\le2b(1+bH)$. The state increment identity above yields $|z|^2/E_a(j)\le(1+r)/(2a)+(r-1/r)H/2$. Insert both in the exact optimum with $E_b/E_a\le\kappa^2$. The scalar tests will usually be tighter.
