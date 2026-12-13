# Which frequencies must mix?

Use the known diagonal spectrum and all-prefix contract of [REVIEW](../law/REVIEW.md). Write $f_i=F_i/(D-1)$ for $D>1$ and $m_{i+1}$ for the unmodified scalar minimum future energy at unit state. Define the bad modes as those with $m_{i+1}>F_i$ at any cut. All statements use exact arithmetic.

**One slot.** If one slot suffices and any modes are bad, its minimum support is *exactly* the bad modes. Omitting a bad mode leaves its scalar recursion unmodified. At each cut with $S\ge0$, a mode fails without a reset precisely when $S_l=0,L_l\ne0$ or $\lambda_l>0$ for $S_l>0$. In the former case $p_l=1$ is forced. In the latter case eliminating that positive coordinate on $u^\perp$ gives the stated LP by weighted Cauchy–Schwarz, with zero eigenvalues forcing zero weight. Deleting weights of all good modes only relaxes each homogeneous inequality. Renormalize.

**Any slot schedule is hereditary under deleting modes.** For PSD $T$ define $[T]$ on retained coordinates by minimizing its quadratic form over omitted coordinates. For $R=M^{1/2}\Pi M^{1/2}$, $[M]-[R]$ is PSD of rank at most $\operatorname{codim}\operatorname{ran}\Pi$. Indeed $[M]$ measures squared distance of the retained columns' linear combination from the span of omitted columns of $M^{1/2}$. For $[R]$ enlarge that span by $\ker\Pi$. Also $[M_j(R)]\succeq M_{j,\mathrm{ret}}([R])$ by dropping omitted row energy before minimizing. Induct backward maintaining $R'_{j+1}\preceq[R_{j+1}]$. Monotonicity gives $M'_j\preceq[M_j]=[R_j]+L^*L$ with $\operatorname{rank}L\le m_j^{\rm slots}$. Factor $M_j'^{1/2}=U[R_j]^{1/2}+V L$ via a contraction $[U\ V]$ on the stacked range. Projecting off $\operatorname{ran}(V L)$ yields $R'_j\preceq[R_j]$. All prefix bounds survive. Hence general optimization can discard every good mode, restoring its scalar code afterward.

**Rational check.** [check.py](check.py) scales each mode by $M_N^{-1/2}$ to keep all matrices rational. It checks the LP, both prefix bounds in velocity coordinates and ranks of PSD output increments. For the two-mode example the exact feasible range is $40349/52920\le p_1\le72217/79380$. A three-mode example is $h=(1,3,6,24)$, $\Omega^2=(11,1/13,1/144)$, $D=19/4$. Uniform weights on the final slot work. The three cuts respectively force the three modes. See [check.log](check.log).

## No universal support bound, even near uniform steps

For any $s\ge1$ take $N=2s+3$, $I=\{2,\ldots,s+1\}$, $D=2+\epsilon$, $h_1=1$. For small $\epsilon>0$ set
$$
 x_i=\epsilon^{1/(2i-1)},\qquad
 \delta_i=h_{i+1}-h_i=
 \begin{cases}\epsilon(1-x_i/8)&i\in I,\\0&\text{otherwise}.\end{cases}
$$
Write $q=\omega^2=1+t$ and $d_i=m_{i+1}/f_i$. At unit steps
$$
 d_i^0=\frac{1-\rho^i}{1+\rho^i}\frac{1-\rho^{N-i}}{1+\rho^{N-i}},\qquad
 \rho=((\sqrt q-1)/(\sqrt q+1))^2=t^2/16+O(t^3),
$$
by iterating the uniform scalar Schur maps. For $i\in I$,
$$
 d_i=1+\delta_i+t(\delta_i+\delta_{i+1})/4-2(t^2/16)^i
       +O(\epsilon^2+\epsilon t^2+t^{2i+1}).
$$
Indeed the first variations at unit steps of $f_i,m_{i+1}$ are $-(1+3t/4)\delta_i$ and $t\delta_{i+1}/4$ up to $O(\epsilon t^2)$. Differentiate $C_i-B_i^2/(A_i+f_{i-1})$ and $A_{i+1}-B_{i+1}^2/(C_{i+1}+m_{i+2})$ using $B=t/2$ and denominators $2+O(t)$. For all other cuts the first variation at $t=0$ is $\delta_i=0$, including the endpoints, so $d_i\le1+O(\epsilon t+\epsilon^2)$.

On $t=a x_i$, $1\le a\le8$, the excess $d_i-1-\epsilon$ divided by $\epsilon x_i$ tends uniformly to
$$
 -1/8+b_i a-2(a^2/16)^i,\qquad b_i=\begin{cases}1/2&i<s+1,\\1/4&i=s+1.\end{cases}
$$
It is positive at 1 and negative at 8. Every other cut passes strictly throughout this interval. For $j\in I$ earlier than $i$, the negative $t^{2j}$ term dominates $\epsilon t$ and the errors. For later $j\in I$ the negative $\epsilon x_j/8$ dominates.

Choose one frequency per interval at a boundary of the violating set. There $m_{i+1}=F_i$ and $L\ne0$ since all intervening $q h_j h_{j+1}>1$. Thus $S>0$ and $\lambda_i=0$ for this mode. Every off-diagonal test is strictly negative. Perturb each frequency into its violating side. The positive entries can be made arbitrarily small with the others bounded strictly below zero for fixed $\epsilon$, so uniform reset weights satisfy all LP inequalities. The strict tests permit rational data. One extra slot on row $N$ suffices, but **every** one-slot solution must touch all $s$ modes. Separate encoding needs exactly $s$ slots, since resetting the final row in every mode works. This construction offers no uniform numerical margin.

## Test a single row for one slot

Let $b$ be the last unmodified violating cut, assuming one exists. **Only test the earliest eligible row $k>b$.** Any slot at or before $b$ leaves cut $b$ unchanged. If a later row works, revert to the unmodified recursion through row $k$. This increases $R_k$ by a PSD matrix of rank at most one. Indeed the Schur map is monotone and the difference of two invertible matrices' inverses has the same rank as their difference. Write the unmodified matrix as $M$. Projecting off the range of $M^{-1/2}(M-R_k)M^{-1/2}$ at row $k$ produces a matrix no larger than $R_k$, preserving all earlier tests. All cuts from $k$ on already pass. Hence one LP, with $O(nN)$ data preparation, suffices.

**Unrestricted capacities.** An optimum can use exactly $r_j=n_+(M_j-F_{j-1})$ slots at each row $j\ge2$, conditional on its chosen downstream subspaces. For $D>1$, a retained subspace is feasible at this cut iff it is nonpositive for $M_j^{1/2}F_{j-1}^{-1}M_j^{1/2}-I$, whose positive index is $r_j$. Enlarge any such subspace to dimension $n-r_j$. Indeed after congruence to $\mathrm{diag}(I,-I,0)$, the positive coordinates are a contraction of the negative ones on the subspace. Extend the contraction by zero on the orthogonal complement of its domain and allow all null coordinates. This frees $e$ slots and increases $R_j$ by PSD rank $e$. At row $j-1\ge2$, the new $M'$ exceeds the old $R$ by PSD rank at most the old slot count plus $e$. Project off $\operatorname{ran}(M'^{-1/2}(M'-R)M'^{-1/2})$, again obtaining a matrix no larger than $R$. Continue backward. For row 2 discard freed slots. At $D=1$ all retained subspaces are zero. This reduction still requires choosing subspace orientations.
