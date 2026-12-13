# Independent review and a mixed-frequency separation

## Verdict

I found no failure in [C87's scalar laws](../independent/RESULT.md) or [C86's capped asymptotic](../../cycle86/proof/AUDIT.md) under their stated assumptions. Both require a known grid, zero start, arbitrary input histories, a common causal map and a norm comparison at **each** prefix. The claims concern exact arithmetic. They do not by themselves certify a floating-point implementation.

* A double row contributes the entire current cost plus the outgoing continuation cost. A scalar row also subtracts the incoming continuation cost. For necessity, zero the scalar outputs and stop at the last scalar before the next double. Each failed backward comparison yields a disjoint compulsory interval even for a history-dependent linear map. The non-strict Schur test handles zero pivots correctly.
* In normalized units the backward velocity expansion at cut $j$ gives the initial-run upper bounds $O(r^\ell)$, $O(r^{\ell+3j}/q^2)$ and, for $q\ge1$, $O(q^2)$. Optimizing their minimum gives exponent $3m/4$ for $m=j+\ell$. In the lower construction $N-K\ge(3K+4)p$ leaves at least $(K+1)3p$ scalar rows after cut $p$, and $4AT^2/\kappa^2\le1/2$ with the stated $C_r$. Thus the offset $4/3$ survives an arbitrary schedule. The strict $W_L>r^L$ construction uses sufficiently late cuts ($j\ge2$). At fixed $r>1$ the last-$m$ estimate yields the claimed upper limit as $m\to\infty$.
* In C86 the cap substitution gives exactly the displayed polynomial in $w/t$. The past constant $(r-1)/2$ multiplies $\sigma^2/(\sigma^3+C_r)$, maximized at $\sigma^3=2C_r$. C87's finite-gap root agrees in order for unlimited lengths. Compare units carefully. C86 caps $bh_i$, C87 caps $ah_i$, and the two constants called $C_r$ have different definitions.

## Fixed spatial spectrum with arbitrary causal mixing

The [isotropic slot result](../reset/SLOTS.md) has a genuine scope boundary. With known distinct frequencies, mixing can beat **every** allocation of slots to separate modes. Here is an exact characterization and a small rational example.

Use $n$ modes with $E(i)=\sum_{j\le i}2h_j(\|v_j\|^2+\|\Omega u_j\|^2)$, fixed positive diagonal $\Omega$, $D\ge1$, and target $E(i)\le\|Y_{1:i}\|^2\le D E(i)$. Row $j$ allows $n+m_j$ outputs. Let $A_j,B_j,C_j$ be C86's diagonal row blocks for $c=I,e=\Omega^2$, $x=z_{j-1}$, $z=z_j$. Let $F_i$ be the diagonal minimum of $(D-1)E(i)$ at fixed $z_i$.

**Exact criterion.** Start at $R_{N+1}=0$. Feasibility is equivalent to existence of orthogonal projections $\Pi_j$ with $\operatorname{codim}\operatorname{ran}\Pi_j\le m_j$ such that
$$
 M_j=A_j-B_j(C_j+R_{j+1})^{-1}B_j^*,\qquad
 R_j=M_j^{1/2}\Pi_j M_j^{1/2},\qquad R_{i+1}\preceq F_i .
$$
Here $j=N,\ldots,2$ and $1\le i\le N$. For sufficiency send the $n$ coordinates completing the square in $z$, plus the coordinates of $(I-\Pi_j)M_j^{1/2}x$ on its range. At row 1 use only the completed square since $x=0$. The squared prefix norm telescopes to $E(i)+z_i^*R_{i+1}z_i$.

For necessity let $Q_i$ denote the actual prefix output Gramian. Induct backward from $Q_N\succeq E(N)$, identifying forms with their matrices. Suppose $Q_j\succeq E(j)+z_j^*R_{j+1}z_j$. Minimize both sides separately over the current input. The row's current-input block has full column rank by the impulse lower bound. Its minimized squared output is $\|L\,\cdot\|^2$ on the past with $\operatorname{rank} L\le m_j$. Writing $Z$ for the map from past velocities to $x$, we obtain
$$
 H+L^*L\succeq Z^*M_j Z,\qquad H=Q_{j-1}-E(j-1)\succeq0 .
$$
Hence $M_j^{1/2}Z=U H^{1/2}+V L$ for a contraction $[U\ V]$. Indeed define the contraction on the range of the stacked map $(H^{1/2},L)^T$ by that identity and extend by zero on its orthogonal complement. Project off $\operatorname{ran}(V L)$ to get $Z^* R_j Z\preceq H$. This gives the induction step and the upper prefix tests. Projection selection for a general multi-row budget remains a subspace feasibility problem.

### One slot instead of two

Take $h=(1/2,1,4)$, $\Omega^2=\operatorname{diag}(1/4,16)$ and $D=7/2$. Direct scalar elimination gives
$$
 M_3=\operatorname{diag}(2/5,128/257),\quad
 F_2=\operatorname{diag}(1/4,1570/2563),\quad
 F_1=\operatorname{diag}(85/72,50/9).
$$
Without extras the low mode violates cut 2 ($2/5>1/4$). The high mode violates cut 1 ($[M_2]_{22}=41120/5969>50/9$). Separate encoding therefore needs at least two slots. Fully resetting row 3 suffices since then $M_2=\operatorname{diag}(2/5,32/17)$.

Use only one slot on row 3. Retain $v=(1,2)^T/\sqrt5$, so $R_3=ww^*$ with $w=M_3^{1/2}v$. Then
$$
 w^*F_2^{-1}w=195784/201745<1,\qquad
 R_2=M_2=\operatorname{diag}(2/5,205600/45721)\prec F_1 .
$$
This code is optimal. The separation uses known frequencies and permission to mix spatial modes. It does not apply to the common isotropic endpoint contract.

### Exact linear program for one extra slot

Fix its row $k\ge2$. Check the ordinary downstream cuts $i\ge k$ and compute diagonal $M=M_k$. Write $\Pi_k=VV^*$ with orthonormal columns spanning $u^\perp$ for a unit vector $u$. At each earlier cut $i<k$, complete squares on the unmodified segment $i+1,\ldots,k-1$ with zero terminal cost. Its energy and final state are
$$
 z_i^*P z_i+\|y\|^2,\qquad z_{k-1}=Lz_i+Uy,\qquad W=UU^* .
$$
$P,L,W$ are diagonal by mode separation. The empty segment has $P=W=0,L=I$. They can be updated on prepending row $j$ by $J=C_j+P$, $G=-J^{-1}B_j^*$ and simultaneous assignments
$$
 P\gets A_j+B_jG,\quad L\gets LG,\quad W\gets W+LJ^{-1}L^* .
$$
Minimizing over $y$ after adding $\|V^*M^{1/2}z_{k-1}\|^2$ gives the cut test with $S=F_i-P$ and $B=V^*M^{1/2}$,
$$
 S\succeq L^* B^*(I+BWB^*)^{-1}BL .
$$
Reject if $S\nsucceq0$. Schur complementation requires $BL\ker S=0$ and
$$
 V^*\operatorname{diag}(\lambda)V\preceq0,\quad
 \operatorname{diag}(\lambda)=M^{1/2}(LS^\dagger L^*-W)M^{1/2}-I .
$$
Set $p_l=|u_l|^2$, $p\ge0$, $\sum_l p_l=1$. The kernel condition forces $p_l=1$ wherever $S_l=0$ and $L_l\ne0$. Two positive $\lambda_l$ make the cut impossible. With no positive entries it passes. With one positive $\lambda_s$, require
$$
 p_l=0\quad(\lambda_l=0),\qquad
 \frac{p_s}{\lambda_s}\ge\sum_{\lambda_l<0}\frac{p_l}{-\lambda_l}.
$$
Indeed eliminate the $s$ coordinate of a vector perpendicular to $u$ and apply sharp weighted Cauchy–Schwarz. These constraints force $p_s>0$. Thus all cuts impose only linear conditions on one probability vector, and $u_l=\sqrt{p_l}$ realizes any feasible point. For a fixed candidate row the diagonal data take $O(nN)$ arithmetic before solving the linear program. Testing all candidate rows decides whether one slot suffices. No claim of cheap general multi-slot optimization or finite-precision certification follows.
