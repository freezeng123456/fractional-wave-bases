# Two real columns from one conjugate-pair substitution

## Working brief

Can the complex poles in [C83](../../cycle83/poles/POLES.md) be used at one complex substitution per pair with a certifiable real cardinal transform? Assume a real symmetric operator with supplied spectral interval and a pole scale in the open first quadrant. A single complex solve produces two independent real rational functions. Checking two real block residuals avoids inverse imaginary-part factors in the error bound. A second substitution is needed for one refinement. Orthogonality is exact in the site metric, with no distinctness requirement on the poles. The [implementation](sites84.py) checks the sites and split coefficients for up to 256 pairs on $[512,2048]$. Independent 384-bit inversion and rational product tests passed on four synthetic menus including repeated near-imaginary scales. The remaining issue is whether spatial rounding and setup costs permit a useful full wave certificate. The next decisive test compares a fixed pair menu against repeated real shifts with the same certified accuracy and charges each factorization, substitution, check and query.

## Real state and substitution

Put $N=(A-LI)/(H-L)$, $W=I-N$. Work spectrally with $t=\sqrt{N/W}$ and use limits at either endpoint. Start at $C=B,U=0$ for the source $B$. Each upper-half-plane scale $p=u+iv$ with $u,v>0$ represents two slots $p,\overline p$. Put
$$
 h=|p|,\quad K=2u,\quad E=W-h^2N,\quad
 S=W+p^2N=E+KpN,\quad D=|S|^2=E^2+K^2NW .
$$
The shifted matrix is proportional to $A-\lambda_p I$ with
$\lambda_p=L-(H-L)/(p^2-1)$. This matches the disk construction for $p=(1+a)/(1-a)$, where $a$ is the upper-half-plane disk zero. The phase advance is
$$
 \delta=2\operatorname{atan2}(Kt,1-h^2t^2)
        =2\arctan(pt)+2\arctan(\overline p t)
$$
on the branch continuous from zero. It increases from zero to $2\pi$. In particular $D>0$. Compute
$$
 z=S^{-1}(U+pC),\qquad y=\Im z/v,\qquad x=\Re z+u y.
$$
Indeed $z=x-\overline p y$ gives exactly
$$
 \begin{pmatrix} E&-K W\\ K N&E\end{pmatrix}
 \binom{x}{y}=\binom U C,\qquad
 x=\frac{E U+K W C}{D},\qquad y=\frac{E C-K N U}{D}.
$$
Hence the state update and two output columns are
$$
 C'=C-2K N x,\qquad U'=U+2K W y,
 \qquad Z=Nx+Ny,\qquad V=y-Z .
$$
The state $(C,tU)$ rotates by $\delta$, since $\cos\delta=1-2K^2NW/D$ and $\sin\delta=2KE\sqrt{NW}/D$. For unit input write $C+i t U=e^{i\Phi}$, where $\Phi$ sums the previous advances. Then
$$
 F=\frac{e^{i\Phi}}{1-h^2t^2-iKt}=W(y+i t x),
 \qquad (1+it)F=V+i Z/t.
$$
These formulas use the same two real sparse products $Nx,Ny$ throughout. All columns are real rational functions of the spectral variable. At each stage $x,y$ acquire a quadratic denominator and at most one extra degree of numerator. Thus $C',U',V,Z$ gain at most two numerator degrees. One pair contributes the denominator $D$, proportional to $(\lambda-\lambda_p)(\lambda-\overline{\lambda_p})$. Multiplicities are allowed. Column independence below refers to functions. A finite operator and a particular source can of course collapse their span.

## Orthogonal transformation

For the current pair use $F_1=\sqrt K F$, $F_2=-i\sqrt K h t F$. The two normalized columns are
$$
 \psi_1=\sqrt 2\,\Re((1+it)F_1)=\sqrt{2K}\,V,
 \qquad \psi_2=\sqrt 2\,\Re((1+it)F_2)=\sqrt{2K}\,h Z .
$$
Let $d(t)=1-h^2t^2-iKt$ and $P(t)=\overline{d(t)}/d(t)$. Direct subtraction gives
$$
 \frac{P(t)\overline{P(s)}-1}{2i(t-s)}
  =\frac{K(1+h^2ts)}{d(t)\overline{d(s)}} .
$$
After multiplying by the preceding phase products and summing over pairs the right side becomes $\sum_{i=1}^{2m}F_i(t)\overline{F_i(s)}$, now indexing both functions per pair. The left side telescopes to $(e^{i(\Phi_m(t)-\Phi_m(s))}-1)/(2i(t-s))$, where $\Phi_m$ is the final phase. Use the same identity at $-s$ with $F_i(-s)=\overline{F_i(s)}$. Write $\theta=2\arctan t$, and use $\Delta$ and $\Sigma$ for differences and sums at $t,s$. Taking real parts and adding $\psi_0=1$ yields
$$
 \sum_{i=0}^{2m}\psi_i(t)\psi_i(s)=\frac12\left[
 \frac{\sin(\Delta\Phi_m+\Delta\theta/2)}{\sin(\Delta\theta/2)}
 +\frac{\sin(\Sigma\Phi_m+\Sigma\theta/2)}{\sin(\Sigma\theta/2)}
 \right].
$$
At the $2m+1$ roots of $\Phi_m+\theta=(j+1/2)\pi$ the terms cancel off diagonal. On diagonal they give
$$
 D_j=1+\frac{\Phi_m'(t_j)}{\theta'(t_j)}
 =1+\sum_{\text{pairs}} K\,
 \frac{(1+t_j^2)(1+h^2t_j^2)}
 {(1-h^2t_j^2)^2+K^2t_j^2}.
$$
Thus $\psi_i(t_j)/\sqrt{D_j}$ has orthonormal rows. The functions span the entire $(2m+1)$-dimensional rational space with the common denominator and numerator degree at most $2m$. For normalized columns the inverse evaluation matrix has entries $\psi_i(t_j)/D_j$. For the spatial columns $1,V_1,Z_1,\ldots$ the corresponding entries are
$$
 \boxed{1/D_j,\quad 2K V(t_j)/D_j,\quad 2K h^2 Z(t_j)/D_j}
$$
with $K,h$ specific to each pair. These formulas avoid all radicals in the unnormalized spatial and transform arithmetic except those used in norm bounds.

## Error transfer with no inverse imaginary-part factor

An arbitrary proposal $x,y$ gives two real residuals
$$
 r_U=U-E x+K W y,\qquad r_C=C-K N x-E y .
$$
A refinement uses the same $S$ with right-hand side $r_U+p r_C$. The residuals must be checked on the actual proposal, including errors of extracting $x,y$ and any accumulated correction. This is essential when $v$ is tiny. A complex residual alone can hide a large $r_C$ because it equals $r_U+p r_C$.

The solve error is the inverse real block applied to $(r_U,r_C)$. In particular the squared injection into $(C',tU')$ is exactly
$$
 4K^2 N\frac{N r_U^2+W r_C^2}{D}
$$
on each real mode. Use $D\ge K^2NW$ and
$$
 D=\frac{u^2}{h^2}(W+h^2N)^2+\frac{v^2}{h^2}(W-h^2N)^2.
$$
Thus the Euclidean injection is bounded by
$$
 I=\sqrt{(4\|r_U\|/h)^2+(2\|r_C\|)^2}.
$$
No product with $t$ need be computed, and both endpoint limits exist. The factor $1/v$ in extracting the proposal does not appear in this test.

For $J=V,Z$ let $G_J$ bound the gain from $(C,tU)$ in Euclidean energy and $H_J$ the gain from an error in the unscaled $U$ alone. One valid choice is
$$
 G_V=\frac{\max(h,1)}u,\qquad G_Z=G_V/h,\qquad
 H_V=\frac{1/2+1/h}{u},\qquad H_Z=\frac{1+2/h}{uh}.
$$
Indeed the formula for $F$ gives modal energy gains $\sqrt{W/D}$ and $\sqrt{N/D}$. For raw $U$ the gains are $N|KW+E|/D$ and $N|E-KN|/D$. The first is at most $(\sqrt{NW}+N)/\sqrt D$ and the second at most $N/\sqrt D+K N^2/D$, giving the stated bounds. One may use twice the displayed $H_V$ to simplify common factors.

Errors in $U'$ must be handled separately since $t$ can be infinite. Across one later pair $t|\sin\delta|=2KN|E|/D\le 4/h$. The sharp bound is
$$
 \beta=\begin{cases}
  4u/h^2 & u/h\ge 1/2,\\
  1/(h-u)&u/h<1/2 .
 \end{cases}
$$
To see this, set $z=h^2 t^2$, $r=u/h$. Maximize $z|1-z|/((1-z)^2+4r^2z)$ times $4u/h^2$. Reflecting $z\mapsto1/z$ permits restriction to $z\ge1$. The maximum is at infinity for $r\ge1/2$ and at $1/(1-2r)$ otherwise. For several later pairs $t|\sin(\sum\delta)|$ is bounded by the sum of the individual bounds.

A convenient running bound starts with $R=P_0=0$. Given norm enclosures $a=\|r_U\|$, $b=\|r_C\|$, independent local update errors $e_C,e_U$ and output errors $e_V,e_Z$, use the old $R,P_0$ for both columns and the right sides of both updates:
$$
 \operatorname{rad}(J)=G_J(R+b)+H_J(P_0+a)+e_J,\qquad
 R\gets R+I+e_C+\beta P_0,\qquad P_0\gets P_0+e_U .
$$
Here $R$ accumulates energy errors and leakage of prior raw $U$ errors into $C$. Each raw error after intervening exact rotations contributes at most its own norm to $U$ and at most the sum of intervening $\beta$ times its norm to $C$. The current solve residual acts on $V,Z$ exactly as input defects of sizes $b,a$, independent of prior state errors. This superposition proves the recurrence. For normalized columns scale their full radii accordingly. The transfer inequalities require genuine upper bounds on local errors and on the arithmetic in their accumulation. They do not by themselves certify an unchecked solver.

## Checked sites and development diagnostics

[sites84.py](sites84.py) accepts one ordinary complex128 array containing 1 through 256 upper-half-plane scales with both binary64 components between 0.01 and 16. It uses $L=512,H=2048$ and the exact values of the supplied binary64 components. The proposals use log-coordinate bisection. Four 192-bit Arb Newton steps supply candidate centers. Each positive root is certified only by strict Arb phase inequalities at two endpoints. The derivative above proves uniqueness, and the increase of the total phase from zero to $(2m+1)\pi$ proves completeness. Site intervals must be strictly ordered inside the given spectral interval. Interval evaluation uses $d(t)$ and sines and cosines of the accumulated previous phase. Each coefficient must pass the [C82 split check](../../../outputs/FracWave/sites82.py) giving absolute error less than $2^{-96}$ per entry. The default map expects unnormalized $V,Z$ in that order. The optional normalized map expects the two $\psi$ columns. Use the same C82 arithmetic assumptions, intact input arrays, serial Arb context and correct interval enclosures. Failure of any check supplies no certificate.

Run `OPENBLAS_NUM_THREADS=1 ../../venv/bin/python -B check84.py` here. The [diagnostic](check84.py) brackets roots using products of the two separate complex Cayley factors, performs 135 more bisections with 384-bit balls, directly inverts the scalar block evaluation table and checks both split maps. It then compares C82's floating cardinal product on eight synthetic modes including both endpoints with a rational Lagrange product. The [log](check84.log) records four menus, including a mixed corner case and eight repeated $0.01+16i$ scales. The largest split discrepancy was below $1.6\times10^{-31}$. The largest cardinal error consumed less than 0.657 of its computed bound. These are development examples. They do not test a sparse substitution or establish a full wave certificate.

The [implemented spatial kernel](../kernel/KERNEL.md) checks the two parts of the complex residual before converting to $r_C,r_U$ bounds. In that implementation the conversion pays $1/v$ and the admitted domain has $v\ge0.01$. Directly checking the real block is the alternative above for much smaller imaginary parts. The [fast repeated-pair transform](FAST.md) keeps the same split budget as the full Arb reference.
