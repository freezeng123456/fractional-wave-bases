# A common test for a projection and its competitors

## Working brief

For the midpoint wave and fixed real pole inventory of [MULTIPOLE](../multipole/MULTIPOLE.md), can a small projection norm be necessary as well as sufficient? Assume exact arithmetic, all positive SPD frequencies, arbitrary forces and relative energy over every prefix. The same compressed shift gives both bounds. The upper estimate loses at most the step contrast in the change of coordinates. A weighted lower estimate uses a single physical impulse and applies even to separate rational field fits with free source columns and fully adaptive coefficients. It is exact on matched uniform grids. A scalar time history on the same source yields the stronger Stein obstruction in §5. For one substitution this is the exact optimum for the final prefix alone. The attaining method can leak future inputs to earlier outputs. Whether multiple poles attain the same lower bound in the final-prefix setting remains open here. A useful next test is whether the Stein lower and contour upper already separate inventories on target schedules.

## 1. The unweighted comparison

Throughout let $\tau_i=2h_i$, $W=\operatorname{diag}(\tau_i)$, $r_i=h_i/h$, $b_i=(r_i-1)/(r_i+1)$, $A_i=\sqrt{1-b_i^2}$, $A=\operatorname{diag}(A_i)$ and $D=\operatorname{diag}(b_i)$. Write $S$ for the zero-start downshift,
$$
 R=(I+DS)^{-1}(D+S),\quad B=W^{1/2}RW^{-1/2},\qquad
 V=A^{-1}(I+DS)W^{-1/2}.
$$
The actual and replacement products are
$\Pi_{j:v}=\prod_{i=j}^v g_{b_i}$, $\Pi=\Pi_{1:N}$,
$C=\prod_{l=1}^M g_{s_l}$, $g_b(z)=(z-b)/(1-bz)$.
Set $\mathcal K_\Pi=H^2\ominus\Pi H^2$. In its chronological orthonormal basis $\phi_i=A_i\Pi_{1:i-1}/(1-b_i z)$, multiplication by $z$ compressed to this space has matrix
$$
 T=VBV^{-1}=A^{-1}(D+S)(I+DS)^{-1}A .
$$
Indeed $z\phi_j=b_j\phi_j+A_j\Pi_{1:j}$ and
$\Pi_{1:k-1}=A_k\phi_k-b_k\Pi_{1:k}$. Thus the subdiagonal entries at $i>j$ are $A_iA_j\prod_{j<l<i}(-b_l)$. The omitted space $\Pi H^2$ is invariant under analytic multiplication, so compression of $C$ gives $C(T)$.

With $H_f q=P_-(f q)$ for $q\in H^2$ and strictly negative projection $P_-$,
$$
 \|H_{C/\Pi}q\|=\|P_{\mathcal K_\Pi} Cq\|,\qquad
 \|H_{C/\Pi}\|=\|C(T)\|_2\le1.
$$
This follows by multiplying by $\bar\Pi$ on the unit circle. Only the component of $q$ in $\mathcal K_\Pi$ contributes. Consequently the all-prefix projection gain $\|C(B)\|_2$ of MULTIPOLE lies between $\|H_{C/\Pi}\|/\kappa_2(V)$ and $\kappa_2(V)\|H_{C/\Pi}\|$.

For $x_i=\sqrt{r_i}\,u_i$, $u_0=0$, telescoping the cross terms gives
$$
 4\|\sqrt{2h} Vx\|^2 =
 \sum_{i=1}^N\big(r_i|u_i+u_{i-1}|^2+r_i^{-1}|u_i-u_{i-1}|^2\big)+2|u_N|^2 .
$$
With $\eta=\max_i\max(r_i,1/r_i)$, bound the sum by replacing both weights by $\eta$ or by $1/\eta$. Thus all singular values of $\sqrt{2h}V$ lie in $[1/\eta,\eta]$. Taking $h$ the geometric mean of the two extreme halfsteps gives
$\kappa_2(V)\le\max h_i/\min h_i$.
Long constant blocks at the two extremes with alternating test vectors supported inside each attain this bound in the limit. This is sharpness for the coordinate change alone.

For $\rho>1$ such that $f=C/\Pi$ is analytic on the closed annulus $\rho^{-1}\le|z|\le1$ after cancellation, write $\Lambda=\operatorname{diag}_{k\ge0}(\rho^{-k})$. The Hankel entries are Laurent coefficients $f_{-1-i-j}$ for $i,j\ge0$. Rescaling and reflection give
$$
 H_f=\rho^{-1}\Lambda H_{f(\cdot/\rho)}\Lambda,\qquad
 \|H_f\|\le \rho^{-1}\max_{|z|=\rho}|\Pi(z)/C(z)|.
$$
A second bound is
$$
 \|H_f\|^2\le\sum_{k\ge1} k|f_{-k}|^2
 \le \max_{k\ge1} k\rho^{-2k}\int|\Pi(\rho e^{i\theta})/C(\rho e^{i\theta})|^2\,\frac{d\theta}{2\pi}.
$$
The first inequality sums squared matrix entries and the next uses Parseval. For rational data one can check a proposed maximum bound exactly by clearing squared moduli to a polynomial inequality in $\cos\theta$. These estimates concern analytic error alone.

## 2. An adaptive physical lower bound with no lost step

Let $L_i=\sum_{v=i}^N\tau_v$ and let $T_{j:N}$ denote the trailing principal submatrix of $T$. Any algorithm guaranteeing all prefixes over all finite SPD spectra in the classes below must allow relative error at least
$$
 \boxed{\quad
 \max_{1\le j\le N}
 \left\| \operatorname{diag}_{i=j:N}\sqrt{L_i/L_j}\; C(T_{j:N})\right\|_2 .
 \quad}                                                     \tag{1}
$$
Here the diagonal entries are $\sqrt{L_i/L_j}$. In particular the result is at least $\sqrt{\tau_N/L_1}\,\|C(T)\|_2$ and at least
$\sqrt{L_t/L_j}\,\|C(T_{j:t})\|_2$ for each $j\le t$. For $b_i=0$ and $C=z^M$ it is exactly $\sqrt{\max(1-M/N,0)}$.

**Spectral separation.** Inject one real velocity impulse at step $j$. Divide responses in $v_{\rm phys}+i\omega u_{\rm phys}$ by the nonzero injected amplitude, including the factor $Q_0K_j$, $Q_0=(1+z)/2$, $K_j=(1-b_j)/(1-b_jz)$. The exact normalized response is $f_v=\Pi_{j+1:v}$ for $v\ge j$. Put $d=\prod_l(1-s_l z)$ and $e=\prod_l(z-s_l)$, so $C=e/d$.

The common state approximation is $p_v\in\mathcal K_C/K_j$. In the enlarged split-field class with common denominator $\prod_l(1+h^2a_l^2\omega^2)$ and proper numerator degrees below $M$ in $\omega^2$, it has the form
$$
 p_v(z)= (1-b_j z)\frac{P_{2M-1}(z)}{d(z)e(z)},\qquad
 \deg P_{2M-1}\le 2M-1 .
$$
Indeed $i\omega=(z-1)/(h(z+1))$ combines the even and odd fields into every real polynomial of degree at most $2M-1$ in $i\omega$, and division by $Q_0K_j$ consumes one power of $z+1$. The common class is contained in this one. Free source columns add terms proportional to $(1-b_jz)/(1+z)$ and $(1-b_jz)(z-1)/(1+z)^2$.

Choose any real-coefficient polynomial $q$ divisible by $(1+z)^2$ with $\|q\|_{H^2}=1$. Give the injected energy spectral density $|q|^2$ relative to normalized angular measure. Multiply errors on the circle by $m=\bar q\, g_{b_j}/(z C)$. Its modulus is $|q|$. Each proper term becomes
$$
 m p_v=\bar q\,\frac{(z-b_j)P_{2M-1}(z)}{z e(z)^2}.
$$
This is analytic outside the circle and vanishes at infinity, also when some $s_l=0$. The free terms have the same properties because $\bar q=q(1/z)$ cancels the possible double pole at $-1$. Thus $P_+(m p_v)=0$ for the projection onto nonnegative frequencies. On the other hand
$$
 m f_v = z^{-1}\overline{q\,C/\Pi_{j:v}},\qquad
 \|P_+(m f_v)\|=\|H_{C/\Pi_{j:v}}q\| .
$$
In particular the Hankel product **includes step $j$**, also for split fields and free columns. The argument places no restriction on how coefficients were chosen.

**A single matrix.** The spaces $\mathcal K_{\Pi_{j:v}}$ are nested prefixes of the chronological basis $\phi_i^{(j)}=A_i\Pi_{j:i-1}/(1-b_i z)$. The squared lower numerator therefore equals
$$
 \sum_{v=j}^N\tau_v\|H_{C/\Pi_{j:v}}q\|^2
 = \sum_{i=j}^N L_i|\langle \phi_i^{(j)}, Cq\rangle|^2.
$$
The denominator is $L_j$. Maximizing over all unit $q$ gives (1), since the trailing compressed shift has exactly that basis. Real coefficients suffice by taking a real right singular vector. The restricted polynomials used above are dense in the real-coefficient Hardy space. A square-summable sequence orthogonal to all $z^k(1+z)^2$ would be $(-1)^k(\alpha+\beta k)$ and hence zero.

**Finite spectra.** For each fixed such $q$, an even midpoint grid of circle angles avoids $\pm1$. Its weighted error Gram matrices converge uniformly in the relative quadratic-form sense on the finite-dimensional span of targets and trial terms. Indeed the weights cancel all boundary poles in products, and after removal of dependencies the limiting Gram matrix is positive definite. Fold conjugate nodes, put $\omega=\tan(\theta/2)/h>0$ on the upper semicircle, and choose the real forcing amplitudes so their squared injection energies are the paired masses. This realizes each lower bound up to arbitrarily small slack on a finite diagonal SPD oscillator. Real field coefficients suffice since taking real parts of a physical state is nonexpansive. The last prefix alone proves necessity. Applying the argument at a shorter horizon is also valid.

For rational ratios a comparison with a squared threshold can avoid square roots. With $J=\operatorname{diag}_{i=j:N}(1-b_i^2)$, $Y=(D+S)(I+DS)^{-1}$ restricted to the same horizon, $C(T_{j:N})=J^{-1/2}C(Y)J^{1/2}$. Test
$$
 C(Y)^T \operatorname{diag}_{i=j:N}\!\left(\frac{L_i}{L_j(1-b_i^2)}\right) C(Y)
 \preceq \varepsilon^2 J^{-1}.
$$
A single violating rational Rayleigh quotient rejects the inventory. A pass is only necessary.

## 3. Exact single-impulse optimization and a strict gap

For a fixed $j$, the exact supremum over finite SPD spectra and real impulse amplitudes of the best squared relative error on the **last prefix** is
$$
 \boxed{\quad
 \min_{\{p_v\}_{v=j}^N}\ \max_{|z|=1}
 \frac1{L_j}\sum_{v=j}^N\tau_v|f_v(z)-p_v(z)|^2 .
 \quad}                                                    \tag{2}
$$
Use the proper class under consideration. Free columns do not change the value when all positive frequencies are allowed, including arbitrarily large ones.

To prove the equality first restrict angles to a closed subinterval of $(0,\pi)$ with nonempty interior, allowing the free columns. In independent real coefficients the maximum is coercive since a nonzero rational tuple cannot vanish on the whole arc. At its minimum, zero is in the convex hull of the coefficient gradients at the active angles. Otherwise a separating direction strictly decreases every active quadratic and hence the maximum by continuity and compactness. This convex hull is compact since linear dependence reduces any convex combination to at most the coefficient dimension plus one points. The resulting finite angular distribution makes the same tuple optimal for the weighted least-squares problem, by vanishing gradient and convexity. It is physically realizable by the preceding amplitude choice. Conversely the worst uniform error bounds every such least-squares error.

Now expand the arcs towards both endpoints. The minimizers stay bounded by coercivity on the initial arc and the feasible zero response. A convergent subsequence yields a bounded rational error on the entire open semicircle. The double pole at $-1$ forces the displacement free coefficient to vanish, then the simple pole forces the velocity free coefficient to vanish. The proper residuals extend continuously across both endpoints and obey reflection symmetry. This proves (2) even for freely chosen coefficients after seeing the spectrum. If the single-impulse objective is the maximum over prefixes, (2) still supplies a lower bound. The equality stated here uses only the final prefix.

**Finite convex program.** Take the common denominator $D_*$ equal to $\prod_{i=j+1}^N(1-b_i z)$ times $d$ for the common class or $de$ for the split class. Set $n=N-j+M$ or $N-j+2M$ respectively. Form $U$ with row $v$ the ascending coefficient vector of $\sqrt{\tau_v/L_j}\,D_*(f_v-p_v)$ padded through degree $n$, and $a(z)=(1,z,\ldots,z^n)^T$. Minimize $u$ subject to
$$
 \begin{bmatrix} H & U^* \\ U & I \end{bmatrix}\succeq0,\qquad
 a(z)^*H a(z)=u |D_*(z)|^2\quad (|z|=1).
$$
The equality just matches sums along diagonals. Sufficiency follows by Schur complement. For necessity the nonnegative trigonometric polynomial $u|D_*|^2-\|Ua\|^2$ is the squared modulus of a polynomial of degree at most $n$. To see this for a nonconstant expression of actual order $k$, multiply by $z^k$, group the roots into reciprocal conjugate pairs and take half the multiplicities on the circle, which are even by nonnegativity. Choosing one root from each other pair gives a factor whose squared modulus differs only by a positive constant. The zero and constant cases are immediate. Add the corresponding rank-one Gram matrix to $U^*U$ to obtain $H$. Taking real parts gives real data if needed. The principal matrix order is at most $n+1+N-j+1$.

**Two-step control.** For $(r_1,r_2)=(3,1/3)$, $C=z$, $j=1$, the lower bound in (1) at this impulse squared is
$$
 \lambda_{\max}\left(
 \begin{bmatrix}1/2&0\\3/4&-1/2\end{bmatrix}^{T}
 \operatorname{diag}(1,1/10)
 \begin{bmatrix}1/2&0\\3/4&-1/2\end{bmatrix}
 \right)=(53+\sqrt{2169})/320\approx0.311164 .
$$
For the proper common space each $p_v=(1-z/2)c_v$. Choose $(c_1,c_2)=(1,0)$. The two error moduli are $1/2$ and $1$ everywhere, giving (2) equal to at most $13/40$. At $z=\pm1$ with weights $(3/4,1/4)$ both weighted derivatives vanish at those coefficients. Thus (2) equals $13/40=0.325$ exactly by continuity from the physical arcs. The full causal **linear modal** optimum squared in [MINIMAX](../minimax/MINIMAX.md) is larger again. The quantifiers differ.

## 4. Extension for causal linear modal transfers

In the narrower setting of [MINIMAX](../minimax/MINIMAX.md) let $P(z)$ have causal matrix entries in $\mathcal K_C$. The all-prefix gain of $E(z)=I-P(z)(I-zB)$ is the circle norm of
$$
 F(z)=C(z)E(1/z)=C(z)I-\widehat P(z)(zI-B),\qquad
 \widehat P(z)=C(z)P(1/z)/z .
$$
Reversal of the numerator over $d$ is a bijection on $\mathcal K_C$. Thus $F\in\mathcal K_{zC}$ entrywise with causal coefficients, and its right evaluation $\sum_{k\ge0}F_k B^k$ equals $C(B)$. Conversely this condition makes $d(z)[C(z)I-F(z)]$ right-divisible by $zI-B$ using the polynomial difference identity of MINIMAX. The quotient has degree below $M$ and causal coefficients, so this describes the exact finite class.

For $\mathcal K_C$ use the chronological design basis $\psi_i$, compressed shift $T_C$ and vector $b_C=(\psi_i(0))_i$. The basis vector is $(I-zT_C)^{-1}b_C$, directly by the expansion of the backward shift on this coinvariant space in a real basis. Thus every candidate $F$ has the form
$$
 F_0+z\,U[I-z(T_C\otimes I)]^{-1}(b_C\otimes I).
$$
The basis entries are independent, so the realization is reachable and the shift is stable. The bounded-real program of MINIMAX §1 applies with this shift and injection. In the necessity argument the infinite response tail is square summable by stability. The analytic relaxation and split tests of §§2–3 use $C(B)$ in place of $B^M$ because interpolation and commutation are unchanged. These linear tests do not by themselves obstruct nonlinear adaptive physical fits, for which (1) and (2) apply.

## 5. Arbitrary real histories give the Stein obstruction for adaptive physical fits

One fixed real source with an arbitrary scalar time history forces the stronger lower bound
$$
 X=\sum_{k\ge0}(B^k)^*B^k,\qquad D_*=C(B),\qquad
 \boxed{\quad\gamma=\|X^{1/2}D_*X^{-1/2}\|_2.\quad}
$$
Here $D_*$ denotes a matrix, unrelated to the polynomial in §3. This obstruction is necessary even for full-history nonlinear fitting in the enlarged physical space. In particular it applies to a guarantee on every prefix.

**Proof.** Normalize by the source amplitude times $Q_0$, and incorporate $W^{1/2}$ in the output. The target is $x(z)=(I-zB)^{-1}v$ for any prescribed real $v$. Indeed the physical impulse amplitudes over time map to $v$ by the invertible real factors $W^{1/2}(I+DS)^{-1}(I-D)$ and positive step scalings. The modal amplitudes of the one spatial source can still be selected independently by the SPD example. The trial tuple $p$ has the form in §2 with the factor $1-b_j z$ removed, since the normalization omits $K_j$.

As in §2, use spectral density $|q|^2$ for the squared source amplitudes after $Q_0$ normalization, with real polynomial $q$ divisible by $(1+z)^2$. Then $P_+(\bar q\,p/C)=0$ because the proper terms after dividing by $C$ have numerator degree at most $2M-1$ over $e^2$ and the free terms decay at infinity with their boundary poles removed. Choose $q\to1$ in $H^2$ using the density argument. In this limit the squared true norm tends to $\|x\|^2=v^*Xv$. The squared lower error norm tends to
$$
 \|P_+(\overline C\,x)\|^2
 =\|(I-zB)^{-1}D_*v\|^2
 =v^*D_*^*X D_*v.
$$
Here boundedness of the fixed target on the circle gives convergence, and the identity follows coefficientwise from the real Taylor series of $C$. The finite-spectrum approximation is performed for each fixed polynomial before passing to the limit. A real maximizing $v$ suffices. For rational comparisons, use the unconjugated $R$ and solve $X_W-R^TX_W R=W$, then check $C(R)^T X_W C(R)\preceq\varepsilon^2 X_W$.

In fact the Stein bound dominates (1). With $q$ as in §2, a normalized single-impulse target $x=Gv$ written under the present normalization has the weighted lower quotient $\|P_+(\bar C\bar a x)\|/\|a x\|$ where $a=q/K_j$. The numerator is $\|G D_* a(B)v\|$ and the denominator is at least $\|P_+(\bar a x)\|=\|G a(B)v\|$, with $G=(I-zB)^{-1}$. This gives at most $\gamma$, and taking suprema proves the claim. The impulse lower remains useful when the allowed time histories are restricted.

**Exact one-pole result for the last prefix alone.** For a single substitution take its halfstep as the reference, so $C=z$. The Stein equation gives
$$
 \gamma^2=1-1/\lambda_{\max}(X),\qquad
 P=I-(1-\gamma^2)X,\qquad 0\preceq P\preceq I.
$$
Use the constant common trial transfer $I-P$ from $v$ to the approximate weighted state. Its reversed relative error is
$F(z)=(I-P)B+zP$. Since the block row $[(I-P)^{1/2},P^{1/2}]$ is coisometric, for $|z|=1$ one has
$$
 \|F(z)y\|^2
 \le y^*\big[B^*(I-P)B+P\big]y=\gamma^2\|y\|^2 .
$$
The last equality uses $X-B^*XB=I$. Thus a **noncausal final-prefix** common state approximation achieves the lower bound even against fully adaptive split-field competitors. This is a theorem about the error accumulated to the end of the horizon. The full matrix $I-P$ can use future inputs for earlier outputs. It need not control any earlier prefix, and solving separately for each shorter horizon would not give one consistent output history.

[check.py](check.py) and [check.log](check.log) give exact rational checks of the similarity, two-step strict gap and one-pole identity, plus a small binary64 Fourier comparison including the free columns. No floating-point certification is claimed.
