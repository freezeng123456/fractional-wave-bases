# A binary64 certificate for the conservative wave cells

## Working brief

Can the rounded coefficient transform be certified for every signed scalar forcing history, even when its projected solution nearly cancels? For the unmodified [C kernel](../../cycle80/apply/apply80.c), orthogonality limits error accumulation to the grid depth. [The setup function](cells81.py) returns a relative defect below $2.78\,10^{-12}$ before charging the forcing-to-solution gain. A second bound uses two tridiagonal endpoint tests for that gain. The exact small controls include nonzero subnormals and rounded zeros. This covers one scalar channel. Perturbing the spatial columns, combining channels and reconstructing the fields require separate allowances.

## Contract and result

Take $1\le N\le256$, $1\le M\le512$, binary64 halfsteps $H_j,p_i\in[2^{-14},2^{-3}]$ of combined ratio at most 64, and a positive reference $h$ used only in the analysis. Each real retained source component $c_j$ is zero or satisfies $2^{-700}\le|c_j|\le1$. Charge one correctly rounded conversion to binary64 and the multiplication by $2H_j$. This includes already represented inputs. Any deliberately dropped source entries must be charged outside this bound. Use nearest-even binary64 with gradual underflow, correctly rounded basic operations, square root and FMA, nontrapping exceptions, intact arrays and no reassociation or contracted operations beyond the explicit FMAs.

Let $y_j=2H_jc_j$, and compare the returned $\widehat d_{ij}$ against [the exact recurrence](../../cycle80/apply/APPLY.md) on these real retained data. For every $s\le M$ and $t\le N$, the float $A_N=$ `cells81.defect(steps,poles)` satisfies

$$
\boxed{
  \sum_{i\le s}\frac{|\widehat d_{it}-d_{it}|^2}{p_i}
  \le A_N^2 \sum_{j\le t}\frac{|y_j|^2}{H_j}.}
$$

For the exact entries the same inequality holds with $A_N$ replaced by one. The cost is one pass over the two schedules, constant extra space and no work per history.

## Proof by disjoint wavefronts

Set $u=2^{-53}$ and $w=2^{-1022}$. One rounding error is at most $u$ times the exact magnitude plus $w$. For one cell with incoming values $(a,d)$ use the scaled vector $(a/\sqrt H,d/\sqrt p)$, of norm $R$. In these coordinates its exact scattering matrix is

$$
 \begin{pmatrix} q & k \\ k & -q\end{pmatrix},\quad
 q=\frac{H-p}{H+p},\qquad k=\frac{2\sqrt{Hp}}{H+p}.
$$

It is orthogonal. All operations for the stored $\widehat q$ are normal or exact zero, since the smallest nonzero difference is at least $2^{-66}$. With $\gamma_k=ku/(1-ku)$, this gives $|\widehat q-q|\le\gamma_3|q|$ and $|\widehat q|<1$. For the rounded sum $s=\mathrm{fl}(a+d)$ the pre-FMA product deviation is at most

$$
 |\widehat q s-q(a+d)|\le \gamma_4|q|\,|a+d|+w .
$$

The product enters both outputs with opposite signs. In the scaled vector, multiply its absolute error by $\sqrt{1/H+1/p}\le2^8$. Since $|a+d|\le\sqrt{H+p}\,R$, the exact FMA arguments differ in norm from the ideal outputs by at most $\gamma_4 D R + 2^8 w$, where $D=|H-p|/\sqrt{Hp}$. Rounding the two FMAs therefore costs a total local error, including the preceding terms, of at most

$$
 [u+(1+u)\gamma_4 D]R + 2^{10}w .
$$

If $H=p$ the outputs are the input scalars permuted exactly. Caching $\widehat q$ across a group does not require independence of the errors.

Fix a rectangle ending at $(s,t)$. On each diagonal $i+j=\text{constant}$, cells act on disjoint pairs of edge values. Unused inputs and completed outputs are carried unchanged. The complete boundary update is an isometry in the exact calculation. In the computed calculation it differs from that isometry applied to the computed inputs by at most $\epsilon R_{\rm front}+2^{14}w$ since a diagonal has at most 256 cells. Here $R_{\rm front}$ is the scaled norm on the current boundary and $\epsilon$ is the largest local relative allowance, set to zero for all-matched steps. There are at most $K=N+M-1$ diagonals. This is an accounting order for the dependencies of the row-major kernel.

Write $Y^2=\sum_{j\le t}|y_j|^2/H_j$. The exact boundary has norm $Y$. The first two rounding operations give initial error at most $((1+u)^2-1)Y$, since nonzero chart conversions and the input products are normal. If boundary error is $E$, the next error is at most $(1+\epsilon)E+\epsilon Y+2^{14}w$. Induction gives

$$
 E\le [(1+u)^2(1+\epsilon)^K-1]Y + K(1+\epsilon)^K2^{14}w .
$$

All calculations have ample upper exponent range. Indeed $Y\le\sqrt{128}$ and the displayed recurrence keeps the computed scaled norm below 16, so incoming scalars are below 6 in magnitude, and their sum is below 12. This also proves the range inductively at each cell. A zero input prefix produces zero exactly. Otherwise $Y\ge2\sqrt{2^{-14}}\,2^{-700}=2^{-706}$. The accumulated absolute floor divided by $Y$ is below $2^{-290}$. The emitted column lies on the outgoing time boundary. Discarding the remaining edges proves the claimed bound.

### Scalar evaluation

The maximum $D$ occurs among the two opposite pairs of extrema of $H$ and $p$, because $D=|\sqrt{H/p}-\sqrt{p/H}|$. It is at most $63/8$. The implementation uses

$$
 (1+2^{-32}) u [2.01+K f],\qquad
 f=1+4.01\widehat D
$$

with $f=0$ when every pair matches. Each nonzero $\widehat D$ is accurate to $8u$ relatively by the product, square root, subtraction and division, and the zero test is exact. Thus $u f\ge\epsilon$ in real arithmetic with the computed spread. For $B=2u+K\epsilon<2.8\,10^{-12}$ the product in the last bound minus one is at most $B/(1-B)$, by bounding each factor $1+x\le 1/(1-x)$ and using $\prod(1-x)\ge1-\sum x$. Rounding the constants and the final positive operations costs less than $32u$ in relative terms. Even allowing a relative loss of $32u$ in the padded result, $(1+2^{-32})(1-32u)B$ exceeds $B/(1-B)+2^{-290}$ for the entire range $2u\le B<2.8\,10^{-12}$.

## From coefficient error to the exact solution

Take $\tau_j=2H_j$, $r_j=H_j/h$ and $T_j=\sum_{t=j}^N\tau_t$. Summing the boundary estimate over an arbitrary time prefix $m$ gives

$$
 \sum_{t\le m}\tau_t \sum_i\frac h{p_i}|\widehat d_{it}-d_{it}|^2
 \le A_N^2\sum_{j\le m}\frac{T_j}{r_j}|y_j|^2 .
$$

Take real SPD stiffness $A$, $L(u,v)=(v,-Au)$ and $\|(u,v)\|_E^2=u^TAu+v^Tv$. For one velocity column $B=(0,b)^T$ and $Q_h=(I-hL)^{-1}B$, write $X$ for the exact zero-start midpoint solution. Define

$$
 g(w)^2=\max_{v\ne0}
 \frac{\sum_{j=1}^N w_j |v_j+v_{j-1}|^2}{\sum_{j=1}^N \tau_j|v_j|^2},\quad v_0=0,\qquad
 C=\max\big(g(T/r),g(Tr)\big).
$$

Then the [two endpoint argument](../../../outputs/WaveRank/TRANSFER.md) gives the requested all-prefix bound

$$
 \boxed{\quad
 \|Q_h\|_E\left(\sum_{t\le m}\tau_t\sum_i\frac h{p_i}|\widehat d_{it}-d_{it}|^2\right)^{1/2}
 \le A_N C\left(\sum_{t\le m}\tau_t\|X_t\|_E^2\right)^{1/2}.\quad}
$$

Indeed, at any energy frequency $\omega$ the product of $y_j$ and the modal component of $Q_h$ has magnitude bounded by $(|X_j|+|X_{j-1}|)\sqrt{(1+\omega^2 H_j^2)/(1+\omega^2 h^2)}$ in that mode. The squared factor is a convex combination of $1$ and $r_j^2$ with the same weights for all times. Extend the nonnegative modal magnitudes by zero beyond the prefix, apply the two bounds and sum over modes. No estimate on stiffness or the number of sites enters. Exact emitted coefficients obey the same bound with $A_N=1$. A simple computable upper bound for $g(w)^2$ is the maximum of $[(1+\mathbf1_{j>1})w_j+2w_{j+1}]/\tau_j$ with $w_{N+1}=0$ by nonnegative row sums. Floating-point evaluation of the endpoint gain needs its own outward guard. The scalar function above returns only $A_N$.

## Small controls

Run `python3 -B test_cells81.py` from this directory. The [control script](test_cells81.py) compiles the original C source and compares against exact rational arithmetic on every leading rectangle, then checks the physical inequality via rational midpoint marches at three frequencies and two references. In the [log](test.log) the largest boundary error divided by its allowance is 0.498, rounded up. The one-step case with $p/H=1+2^{-50}$ yields a nonzero subnormal and four emitted zeros with nonzero exact values. All are enclosed. No data from held-out problems enter these checks.
