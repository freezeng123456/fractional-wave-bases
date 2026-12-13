# A checked spatial recurrence for conjugate pairs

## Working brief

Can one complex substitution and one correction supply both real columns of a pole pair, with usable error bounds even when a mode lies at a spectral endpoint? Assume the C81 integer CSR contract tightened to $512I\le A\le2048I$ and absolute row sums at most 2048. A direct complex equation check bounds every local defect. The two-column state rotates on each mode, so these defects can be propagated without multiplying worst-case inverse norms. On one sixteen-site example, two almost identical inputs and 49 pairs, the largest error was $8.30\,10^{-17}$ before adding extreme poles and $2.11\,10^{-13}$ or less over the full sequence. This checks only spatial columns. The cost and accuracy of a complete history still depend on the interpolation, source representation and evaluation stages. Compare the full certificate and cold setup cost with a single repeated real pole.

## Interface

Call [kernel84.prepare()](kernel84.py) once before timing, then
`out,stats=kernel84.pair(A,V,p)`. The caller supplies a validated symmetric integer CSR in canonical zero-free float64 storage with int32 indices, order at most 8192, one to five entries in each row and the bounds above. The code assumes the C81 validation has already run. The spectral enclosure is a caller obligation. The two real binary64 sources have entries of magnitude at most one. There are 1 to 256 complex128 upper-half-plane parameters $p_i=u_i+iv_i$, both coordinates in $[0.01,16]$. Stored bits define the exact input. Consecutive equal parameters share one complex factorization. Counts of solves include corrections and count each complex right-hand side separately. The factor byte estimate counts complex values, int32 indices and linear overhead using the C82 convention. It excludes library workspaces and does not measure peak process memory.

For source $j$, `out[j].C` contains $B,V_1,Z_1,\ldots,V_m,Z_m$. Each `out[j].radius` entry bounds the absolute Euclidean error of its column. These are the unscaled columns used by the default [pair transform](../pair/sites84.py), which folds $\sqrt{4u}$ and $\sqrt{4u}\,|p|$ into its weights. The first column is exact. A failure of a numerical check or a library exception produces no certificate. A large finite bound must still pass the downstream acceptance test.

## One solve and the two outputs

Write $N=(A-512I)/1536$, $W=I-N$. Start with $C=B,U=0$. For each pair put $K=2u$, $h=|p|$, $E=W-h^2N$, $S=W+p^2 N$. Solve
$$
 S z=U+p C,\qquad y=\Im(z)/v,\qquad x=\Re(z)+u y .
$$
In particular $z=x-\bar p y$. Since $p^2=Kp-h^2$, the equation is precisely
$$
 \begin{pmatrix} E & -K W\\ K N & E \end{pmatrix}
 \binom{x}{y}=\binom{U}{C}.
$$
Form
$$
 V=y-Z,\qquad Z=Nx+Ny,\qquad
 C'=C-2K Nx,\qquad U'=U+2K Wy .
$$
All formulas below act on a single eigenmode, with the same letters denoting eigenvalues. Define $t=\sqrt{N/W}$ and $\Delta=E^2+K^2NW=|S|^2$. The matrix for the update of $(C,tU)$ is the rotation $Q$ with complex multiplier
$$
 \frac{E+iK\sqrt{NW}}{E-iK\sqrt{NW}} .
$$
In fact $x=(EU+KWC)/\Delta,\ y=(EC-KNU)/\Delta$. Substitution gives
$$
 V+iZ/t=\frac{(1+it)(C+itU)}{1-h^2 t^2-iK t}.
$$
This identifies the outputs with the two real basis functions. The endpoint values follow by continuity of the rational real formulas for $C',U',V,Z$. No square root of a matrix or division by $W$ is implemented.

## Error transfer

For any proposal $z$ let $R+iI=U+pC-Sz=r_U+p r_C$. If the norms of the real and imaginary residual are bounded by $R_*,I_*$, then
$$
 c=I_*/v\ge\|r_C\|,\qquad a=R_*+uc\ge\|r_U\| .
$$
The exact output of this proposal equals the output for input $(C-r_C,U-r_U)$. Its update injects $(I_2-Q)(r_C,t r_U)$ in the energy coordinates. Because
$$
 |S|^2=(W+h^2 N)^2-4v^2 N W\ \ge (u/h)^2(W+h^2 N)^2 ,
$$
the two gains satisfy $\|I_2-Q\|=2K\sqrt{NW}/|S|\le2$ and $t\|I_2-Q\|\le4/h$. The injected norm is at most $2c+4a/h$. Here and below modewise bounds extend to spatial Euclidean norms by orthogonal diagonalization and the triangle inequality.

For an incoming error measured in $(C,tU)$, the row gains of $V,Z$ are $\sqrt W/|S|,\sqrt N/|S|$ by the displayed complex identity. They are at most $G,G/h$ with $G=\max(h,1)/u$. For example $W+h^2N$ is at least both $W$ and $\min(1,h^2)$, hence at least $\sqrt{W}\min(1,h)$. The second estimate uses $h^2 N$ in place of $W$. For an unweighted $U$ error the two coefficients are $-N(E+KW)/\Delta$ and $N(E-KN)/\Delta$. Their absolute values are at most
$$
 1/(hu)+1/(2u),\qquad 1/(hu)+2/(h^2u)
$$
respectively, using $4h^2NW\le(W+h^2N)^2$. Use $H=(1+2/h)/u$ and $H/h$ as bounds.

An additive update error in $U$ propagates through later rotations with net angle $\gamma$ to $(-t\sin\gamma,\cos\gamma)$ per unit in the raw state $(C,U)$. Since $|\sin(\xi+\eta)|\le|\sin\xi|+|\sin\eta|$ and $t|\sin\xi|\le4/h$ for each intervening pair, the first gain is bounded by the sum of those $4/h$ values. This removes the endpoint singularity. Every bound on the raw state and outputs extends to $N=0,1$ by a limit of continuous real formulas for a finite number of pairs.

Denote local state roundoff bounds by $d_C,d_U$ and local output bounds, including final storage, by $f_V,f_Z$. Before pair $i$ put
$$
 D_i=\sum_{j<i}d_{U,j},\qquad
 P_i=\sum_{j<i}(2c_j+4a_j/h_j+d_{C,j}+4 D_j/h_j).
$$
Contributions from old energy perturbations and the first component of old raw $U$ perturbations cost at most $G_iP_i$ for $V$. The direct raw $U$ contribution costs at most $H_i D_i$. With $T_i=G_i(P_i+c_i)+H_i(D_i+a_i)$, the bounds are $f_{V,i}+T_i$ and $f_{Z,i}+T_i/h_i$. Final output rounding is never fed back into the recurrence.

## Floating-point checks

The [C pass](kernel84.c) assumes nearest-even IEEE binary64, gradual underflow, correctly rounded square root and FMA, nontrapping exceptions, no reassociation or implicit contraction, and valid unmodified, disjoint array storage including during library calls. Arithmetic in the nonnegative Python reductions has the same binary64 assumptions. Only the substitutions, their right-hand sides and the factorization are untrusted numerical proposals. The second pass treats the two separately stored vectors as an exact sum, and all corrections are charged through its residual. No condition estimate for the complex LU is required.

Set $e=2^{-53}$, $w=2^{-1022}$ and bound a rounding by $e$ times the exact magnitude plus $w$. Let $X,Y,C_*,U_*$ denote componentwise maxima of the sums of the absolute high and low parts of $\Re z,\Im z,C,U$ on one column. Rounded maxima must be at most $2^{150}$. Accepted component arithmetic is below $2^{190}$, and squared norm sums below $2^{400}$. The sparse values $A-512I$ are formed exactly and have absolute row sums at most 1536, since every diagonal is at least 512.

Each compensated accumulator receives at most 16 terms, possibly products or triples, of total absolute exact magnitude $F$. For a product, TwoSum adds the rounded head and FMA supplies its tail. A triple $(ab)c$ also adds the rounded product of $c$ and the FMA tail of $ab$. Here the third factor is below $2^{170}$. The discrepancies of the product expansions cost at most $4e^2$ times the corresponding absolute term plus $8(1+|c|)w$, with $c=0$ for ordinary products. This follows by writing the first multiplication as head plus exact remainder and applying the rounding bound to both FMA remainders and the scaled first remainder. High partial sums are below $2F+2^{-810}$. TwoSum splits each addition exactly, and the sum of the absolute high-addition tails is below $48eF+2^{-800}$. The product tails contribute at most $4eF+2^{-800}$. At most 48 low additions cost less than $2600e^2 F+2^{-770}$ including propagation of earlier rounding. Thus the exact sum of the two stored parts has error at most $4096e^2 F+2^{-750}$ and low magnitude at most $54eF+2^{-740}$. Renormalization uses one exact TwoSum.

For division by $b>0$ the code uses $q_h=\mathrm{fl}(a_h/b)$ and $q_l=\mathrm{fl}(\mathrm{fl}(\mathrm{fma}(-q_h,b,a_h)+a_l)/b)$. When dividing the sparse accumulator by 1536 the true head remainder is below $2eF+2^{-730}$. The three low roundings add less than $200e^2 F/1536+2^{-720}$. Consequently each of $d_r=N\Re z,d_i=N\Im z$ has error at most $4500e^2$ times $X,Y$ respectively plus $2^{-710}$. The sums of absolute parts are at most $1.001$ times the corresponding maximum plus $2^{-710}$. For $y=\Im z/v$ and $Ny=d_i/v$, one exact TwoSum normalizes each numerator before division. Its low part is then bounded by $2e$ times the respective maximum plus $2^{-700}$. The same division estimate gives errors bounded by $4800e^2 D+2^{-675}$ with $D=Y/v$, and sums of absolute parts at most $1.001 D+2^{-675}$.

The residual is evaluated as $U+pC-z+(1-p^2)(d_r+i d_i)$, expanding both components into separate products and triples. With $g=2uv$, use the following weights.
$$
\begin{array}{c|l}
 R & U_*+u C_*+(2+h^2)X+gY\\
 I & v C_*+(2+h^2)Y+gX\\
 C' & C_*+4u(X+uD)\\
 U' & U_*+8uD\\
 Z & X+(1+u)D\\
 V & X+(2+u)D
\end{array}
$$
For each accumulator the absolute term sum is bounded by 1.002 times its weight plus $2^{-640}$. This includes the normalized $Z$ used by $V$. Propagated sparse and division errors cost at most $4800e^2$ times the weight plus $2^{-630}$. For $V$ allow a second accumulator error from $Z$. Since $4800+2(1.002)4096<16384$, each component error before terminal rounding is bounded by $2^{14} e^2$ times its weight plus $2^{-600}$. These are forward errors of the update and output for the exact proposed $z$, and of its equation residual.

The residual's terminal sum adds at most $2e$ times its rounded magnitude plus $2w$. The state stores both parts. The norm of the discarded low part of each $V,Z$ is charged separately. The local guards use $2^{-92}\sqrt n=2^{14}e^2\sqrt n$ times the rounded weights. Each norm accumulation and local guard takes fewer than $n+128$ rounded operations on any path. Underflow in the squared sums costs less than $2^{-490}$ after taking the square root. Adding $2^{-400}$ then inflating by $1+2^{-26}$ covers these terms, the rounded maxima, the terminal residual rounding, and the weight arithmetic. The final nonnegative reductions use fewer than $4m+128$ operations along a path, including the square roots for $h$. All $h,u,v$ are bounded away from zero, and any additional underflow is negligible compared with the final $2^{-380}$ pad. They receive another factor $1+2^{-26}$.

## Development check

From this directory run `../../venv/bin/python -B check84.py`. The [log](check84.log) compares two almost identical dyadic sources against a 100-digit decimal modal calculation on eight coupled two-site blocks including both exact endpoints. The first 42 pairs are two ordinary repeated shifts, then seven pairs test extreme parameters. Every observed column error lies within its own radius. The largest ratio was about 0.999999970, as expected when the explicitly measured discarded low parts dominate. This single experiment is neither a performance comparison nor the basis of the mathematical guarantee.
