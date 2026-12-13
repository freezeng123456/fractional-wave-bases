# Exact finite minimax error with one repeated pole

## Working brief

For the temporal matrix of [SPACE §1](../../cycle79/skeptic/SPACE.md), how much relative error is forced by the number of powers, and how much by causal output? We assume exact arithmetic, arbitrary modal histories, and the whole unit circle. The finite optimum is a semidefinite program. Removing the degree limit after reversing the error gives a smaller causal interpolation problem, solved exactly by a sequence of positive matrix constraints. Removing causality as well gives the Stein norm. Both relaxations can have strict gaps. Two physical steps with ratios $(3,1/3)$ have exact one-power squared error $0.4069628\ldots$ against the Stein value $0.4$, but every even degree attains Stein. Three physical steps $(1,3,3)$ defeat Stein even at unlimited analytic degree. The open practical question is whether the smaller constraints supply a cheap enough rejection test for large horizons. None of these results measures floating-point costs or supplies a verified PDE solve.

## Reversal and notation

Use $A=W^{1/2}RW^{-1/2}$ and conjugate all other matrices the same way. Write $D=A^M$, $M\ge1$, $\rho(A)<1$. The causal coefficients are lower triangular. The relative-error optimum $s_M$ is the least circle norm of
$$
 F(z)=z^ME(1/z)=z^MI-z^{M-1}P(1/z)(zI-A)
     =\sum_{l=0}^M F_lz^l,\qquad \sum_l F_l A^l=D.
$$
The final constraint is sufficient by polynomial division on the right. Specifically
$z^l I-A^l=\sum_{j=0}^{l-1}z^{l-1-j}A^j(zI-A)$.
The norm also covers every prefix by triangularity. Attainment follows by compactness of bounded coefficient sets. Real coefficients suffice for real data by averaging with the reflected conjugate.

Define the relaxed optimum $s_{\rm c}$ by allowing bounded analytic lower triangular $F$ of arbitrary degree with the **same** right interpolation condition. It is a relaxation of the reversed problem. It does not yield an admissible $M$-power solver by itself. Write
$$
 G(z)=(I-zA)^{-1},\quad g_x=Gx,\quad
 X_j=\sum_{r\ge0}(A^r)^* e_je_j^* A^r,\quad X=\sum_{j=1}^N X_j.
$$
For normalized angular measure, $\|g_x\|^2=x^*Xx$. Write $\Pi_+$ for the orthogonal projection onto nonnegative powers. Interpolation gives
$$
 \Pi_+[F(1/z)g_x]=g_{Dx}.
$$
Indeed the coefficient at power $r\ge0$ is $\sum_l F_l A^{l+r}x$. All right evaluations converge absolutely by stability. In particular
$$
 \gamma=\|D\|_X\le s_{\rm c}\le s_M\le1.
$$

## 1. Exact finite program

Let $T$ be the block downshift on $M$ blocks of length $N$, $B$ inject the first block, and $C=[F_1\ \cdots\ F_M]$. Minimize $u$ over the causal interpolating coefficients above and a Hermitian $H\succeq0$ subject to
$$
 \begin{bmatrix}
  \operatorname{diag}(H,uI)-[T\ B]^*H[T\ B] & [C\ F_0]^*\\
  [C\ F_0] & I
 \end{bmatrix}\succeq0 .
$$
The minimum is $s_M^2$. This test has one main block of order $(M+2)N$. There is no frequency grid.

For sufficiency, the Schur complement says that under
$x^+=Tx+Bv$, $y=Cx+F_0v$, one has
$\|x^+\|_H^2-\|x\|_H^2+\|y\|^2\le u\|v\|^2$.
Sum from zero state for a long harmonic input. After $M$ samples the output is harmonic with gain $F(z)$, proving the claim at every phase. For necessity, take $x^*Hx$ to be the infimum of
$\sum_{t<0}(u\|v_t\|^2-\|y_t\|^2)$ over finite pasts having last $M$ inputs equal to state $x$ in reverse order. This is a nonnegative quadratic form. Indeed extension by zero and Parseval give nonnegativity, and the infimum is the squared distance in the resulting seminorm to the subspace of pasts with zero final state. Equivalently, take the Hilbert completion after quotienting out the null space and project away the closure of that subspace. Every state is reachable. Appending one sample and reindexing gives the required inequality. Once $F$ is obtained, right division reconstructs $P$.

## 2. Exact causal analytic relaxation

For $u\ge0$, set
$$
 K_j=uX_j-D^*X_jD .
$$
Then $s_{\rm c}^2$ is the minimum $u$ for which Hermitian matrices $Q_j$ exist satisfying
$$
 \boxed{\quad Q_0=Q_N=0,\qquad
 Q_j-A^*Q_j A\succeq0,\qquad
 L_j=Q_{j-1}+K_j-Q_j\succeq0 \quad (1\le j\le N).\quad}
$$
Each $Q_j$ is positive by iteration, and $0\preceq Q_j\preceq\sum_{i\le j}K_i$ by telescoping. This bounds feasible matrices on bounded $u$-intervals and ensures attainment. They have support in the first $j$ rows and columns by triangularity. In particular the number of matrix variables is independent of $M$.

**Necessity.** Let $J_j$ retain the first $j$ components. For $1\le j<N$ define
$$
 x^*Q_jx=\inf_{w\in H_-^2}
 \left(u\|J_j(g_x+w)\|^2-
       \|J_j F(1/z)(g_x+w)\|^2\right),
$$
where $H_-^2$ consists of strictly negative powers. The excess is nonnegative by causality and the norm bound. As in Section 1 this infimum is a quadratic form by orthogonal projection. Multiplication by $z^{-1}$ preserves the excess and turns any candidate into one for $Ax$ since $z^{-1}g_x=g_{Ax}+z^{-1}x$. This proves the Stein inequality.

For the next component use a near minimizer at $j-1$ with all later entries of $w$ set to zero, which changes nothing at earlier outputs. In the new row the input energy is $x^*X_jx$ and the output energy is at least $x^*D^*X_jDx$ by the nonnegative projection identity. It follows that $Q_j\preceq Q_{j-1}+K_j$. In the last row the same argument permits $Q_N=0$ by nonnegativity.

**Construction.** For $s=\sqrt u>0$, factor $L_j=Z_j^*Z_j$ and $Q_j-A^*Q_jA=V_j^*V_j$, with $V_0=V_N=0$. Since $A$ commutes with $D$,
$$
 \begin{bmatrix}Z_j A\\s e_j^*\\V_{j-1}\end{bmatrix}
 \quad\text{and}\quad
 \begin{bmatrix}Z_j\\ e_j^*D\\V_j\end{bmatrix}
$$
have identical column Gramians. Map the first to the second isometrically on its column space and by zero on the orthogonal complement. Cascade these contractions in increasing $j$, feeding each third output to the next third input. Stacking the states gives a contraction
$\mathcal U=\begin{bmatrix}T&B\\ C&H\end{bmatrix}$ mapping
$[ZA;sI]$ to $[Z;D]$, where $Z$ stacks the $Z_j$. Contractivity follows by summing squared norm inequalities and cancelling internal connections. The cascade is lower triangular in the physical row index, including its state connections.

Take
$$
 F(z)=s\big[H+zC(I-zT)^{-1}B\big].
$$
Applying $\mathcal U$ to $[z\xi;v]$ with $\xi=(I-zT)^{-1}Bv$ proves $\|F(z)\|\le s$ for $|z|<1$. Any boundary pole is removable by boundedness. The equations $Z=TZA+sB$ and $D=CZA+sH$ prove right interpolation by iterating the first equation. The remainder tends to zero since $T$ is contractive and $A^n\to0$. If $u=0$, telescoping forces $D=0$ and $F=0$ works.

If causality is removed, use one group containing all components. The same construction needs only $L=uX-D^*XD\succeq0$, giving the exact unconstrained analytic value $\gamma$. More generally any partition into consecutive groups gives a lower bound by imposing causality only between groups and summing their $K_j$. Refining the partition increases the bound weakly. A single split already detects the three-step obstruction below.

## 3. A cheap strict causal obstruction

In this section use the original coordinates, $g_x=(I-zR)^{-1}x$, $F$ conjugated back, $W$ diagonal, $X_W=\sum_{r\ge0}(R^r)^* W R^r$ and $W_{>k}$ equal to $W$ with the first $k$ diagonal entries zero. Take arbitrary $x$ and $y$ with only $y$ restricted to the first $k$ components. Then
$$
 \boxed{\qquad
 s_{\rm c}^2\ge
 \frac{|y^* X_W R^M x|^2}
 {(y^*X_W y)\,x^*(X_W-W_{>k})x}.\qquad}
$$
Use positive denominators. In the inner product $\langle g_y,F(1/z)g_x\rangle_W$ move $F$ to the first argument as its weighted adjoint, now analytic and upper triangular. Its product with $g_y$ has zero constant term in components $>k$. Delete the corresponding constant tail of $g_x$ before applying Cauchy–Schwarz. Optimization is a generalized singular value calculation. Taking $k=N$ recovers Stein.

For step ratios $(1,3,3)$, $M=1$, drop a common factor from $W$. Direct substitution gives
$$
 W=\operatorname{diag}(1,3,3),\qquad
 R=\begin{bmatrix}0&0&0\\1&1/2&0\\-1/2&3/4&1/2\end{bmatrix},\qquad
 X_W=\begin{bmatrix}9&4&0\\4&9&2\\0&2&4\end{bmatrix}.
$$
Since $10W-X_W$ has leading minors $1,5,126$, Stein gives
$\gamma^2=1-1/\lambda_{\max}(W^{-1/2}X_W W^{-1/2})<9/10$.
The new test with $k=2$, $y=e_2$, $x=(1,1/6,7/8)^T$ gives
$$
 s_{\rm c}^2\ \ge\ (79/8)^2/(9\cdot2291/192)=79/87>9/10 .
$$
Thus causality alone can cost accuracy at unlimited analytic degree.

## 4. Two steps give a complete Stein equality criterion

Use normalized coordinates $A=\begin{bmatrix}a&0\\c&b\end{bmatrix}$ with $a,b\in(-1,1)$ and $c>0$ as in the physical model. The causal analytic relaxation always attains Stein. Indeed in Section 2 set $u=\gamma^2$ and $Q_1=K_1=(u-a^{2M})X_1$. Its Stein difference is positive semidefinite and $L_2=uX-D^*XD$.

If $D$ is scalar then $F=D$ suffices at every degree in question. Otherwise take any extremizing $v$ with $D^*XDv=\gamma^2Xv$, and put $g=g_v$, $h=g_{Dv}$. Then
$$
 \boxed{\qquad s_M=\gamma\quad\Longleftrightarrow\quad g_2(z)/h_2(z)
 \text{ is a polynomial}.\qquad}
$$
The two numerators over the common denominator $(1-az)(1-bz)$ are
$v_2+z(cv_1-av_2)$ and $(Dv)_2+z(c(Dv)_1-a(Dv)_2)$. In the nonscalar case the criterion reduces to
$c(Dv)_1=a(Dv)_2$.

To verify the nondegeneracies, $\gamma>\rho(D)$ whenever $D$ is nonscalar here. For unequal eigenvalues of $D$, its eigenvectors $e_2$ and $(1,c/(a-b))^T$ have nonzero $X$-inner product $c/((1-ab)(a-b))$, using $X_{22}=1/(1-b^2)$ and $X_{21}=cb/((1-b^2)(1-ab))$. If the operator norm equals the spectral radius, a maximal-modulus eigenvector is also an adjoint eigenvector and must be orthogonal to the other eigenspace. A nonscalar repeated eigenvalue is a Jordan block, also impossible at equality by growth of normalized powers (or directly for spectral radius zero). Hence $v_1\ne0$, and $v,Dv$ are independent. The numerator map $(r_1,r_2)\mapsto(r_2,cr_1-ar_2)$ is invertible, so no common linear factor cancels.

At equality the projection identity forces $F(1/z)g=h$, and norm saturation gives $F(1/z)^*h=\gamma^2g$ almost everywhere. In particular
$\overline{F_{22}(1/z)}=\gamma^2g_2(z)/h_2(z)$,
which proves necessity. Conversely the analytic solution just constructed has $F_{11}=a^M$ and, under the criterion, $F_{22}$ has degree at most one. The first equality yields
$$
 F_{21}(1/z)=\frac{h_2(z)-F_{22}(1/z)g_2(z)}{g_1(z)}.
$$
As a function of $w=1/z$, this is a polynomial of degree at most two divided by $w-b$, up to a constant. Bounded analyticity cancels that pole, leaving degree at most one. Thus it already meets the budget $M\ge1$.

In particular if either diagonal entry is zero, every $M$ attains Stein. If both are nonzero, $M=1$ requires $v_2=0$, impossible since $X_{21}\ne0$ and $v$ maximizes $X$ for $M=1$. For step ratios $(3,1/3)$,
$$
 A=\begin{bmatrix}1/2&0\\5/12&-1/2\end{bmatrix},
 \qquad A^2=I/4 .
$$
Every even $M$ attains Stein. Every odd $M$ fails because $D$ is a nonzero scalar multiple of $A$. For $M=1$, $v=(1,-2/3)^T$, $Av=(1/2,3/4)^T$, and $X=(I+A^*A)/(1-1/16)$ give $\gamma^2=2/5$. The quotient $g_2/h_2$ has a pole at $9/2$.

A quantitative test works at any size. In normalized coordinates, for a Stein extremizer $v$ and any feasible $F$ of norm at most $s$,
$$
 \|F(1/z)^*h-\gamma^2g\|^2\le
 \gamma^2(s^2-\gamma^2)\|g\|^2 .
$$
Expand the square and use the projection identity. In the last component one may minimize the left side over $p(z)h_N-\gamma^2 g_N$ with $\deg p\le M$ and $p(A_{NN})=(A_{NN})^M$ for real diagonals. This is a small scalar least-squares problem. In the displayed example it gives $s_1^2\ge5399/13400$. The exact optimum follows next.

## 5. Exact strict example at $N=2$, $M=1$

Continue with $a=1/2$, $b=-1/2$, $c=5/12$. Take a root $r\in(39149/10^5,39150/10^5)$ of
$$
 (1-S)\frac{S}{S-a^2}c^2
 =S\left(1+\frac{9}{16(1-r^2)}\right)-\frac5{16}-\frac r4,
 \qquad S=\frac{2(1-r^2)^2}{9r}.
$$
Endpoint signs are opposite. The following certificate applies to any such root, and $S$ decreases strictly on this interval, so the root is unique. The exact answer is
$$
 \boxed{\quad s_1^2=S=0.4069628367\ldots .\quad}
$$
Set $m=-r$, $\lambda=S/(S-a^2)$, $D_p(t)=1-2pt+p^2$. All real feasible affine transfers take the form
$$
 F(z)=\begin{bmatrix} a+(z-a)d&0\\w(z)&\ell(z)\end{bmatrix},
 \quad w=c(1-e)+(z-a)f=q+zf,\quad \ell=b(1-e)+ze.
$$
The optimum has $d=0$. Put
$$
 H=b^2+\lambda c^2(1-m^2)/D_a(m),\quad
 e=\frac{H-bm}{1+H-2bm},\quad
 f=c(1-e)\frac{a-m}{D_a(m)},\quad
 q=c(1-e)-af.
$$

**Upper certificate.** For $d=0$ and $S>a^2$, the Schur complement for $SI-FF^*$ is equivalent to
$J=\lambda|w|^2+|\ell|^2\le S$. For fixed parameters $J$ is affine in $t=\operatorname{Re} z$. For any interior $t$, minimizing $J$ over $e,f$ gives the displayed formulas with $m$ replaced by $t$, first completing the square in $f$, then in $e$. The minimized value is
$$
 J_*(t)=1-\frac{(1-bt)^2D_a(t)}
 {D_a(t)D_b(t)+\lambda c^2(1-t^2)} .
$$
The difference $S-J_*(t)$ equals a strictly positive factor $(1-t^2)/(D_aD_b+\lambda c^2(1-t^2))$ times
$$
 S\left(1+\frac9{16(1-t^2)}\right)-\frac5{16}+\frac t4
 -(1-S)\lambda c^2.
$$
The parenthesis and its first derivative vanish at $m$ by the two root equations. Since the parameter derivatives vanish there, the fixed-parameter affine $J$ has value $S$ and slope zero. Thus the proposed $F$ attains squared norm $S$ at every phase.

**Lower certificate.** On the circle put $y=(a\overline w,S-a^2)^T$, $x=F^*y=(S\overline w,(S-a^2)\overline\ell)^T$. The identity $J=S$ gives $Fx=Sy$, hence $\|x\|=\sqrt S\|y\|$. Choose a conjugate-symmetric probability measure on phases with first two cosine moments
$$
 \mathbb E t=m,\qquad
 \mathbb E t^2=n=
 \frac{a(q^2+f^2+2qfm)-(q^2+f^2)m}{2qf}.
$$
Direct interval substitution gives $qf>0$, $m^2<n<1$. For instance mix a point at $t=m$ with the endpoint distribution of mean $m$, assigning the point weight $(1-n)/(1-m^2)$.

For every feasible variation $\Delta F$ the functional
$\mathbb E\operatorname{Re} y^*\Delta F x$ vanishes. The $e,f$ terms are $(S-a^2)^2/2$ times the derivatives of $J(m)$, zero by minimization. The $d$ term is a constant times $\mathbb E (t-a)|w|^2=0$ by the prescribed second moment. Therefore every feasible $\widetilde F$ satisfies
$$
 \|\widetilde F\|_\infty\,\sqrt S\,\mathbb E\|y\|^2
 \ \ge\ \mathbb E\operatorname{Re} y^*\widetilde F x
 = S\mathbb E\|y\|^2 .
$$
This proves optimality even allowing $d\ne0$. Real coefficients were sufficient by symmetrization. [checks.py](checks.py) verifies the arithmetic with rational intervals. The binary64 searches in exploratory suggested examples only. In particular their iteration-limited optimizer does not determine the last digits of the optimum.
