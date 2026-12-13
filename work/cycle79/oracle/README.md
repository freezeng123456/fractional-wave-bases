# Independent midpoint wave reference

Use `PYTHONPATH=work/cycle63/deps:work/cycle79/oracle` from the project root.

~~~python
from ref79 import Oracle
o = Oracle(w0, w1, B, h, bits=192)
upper = o.check(c, u, v)
lower = o.last_interval[:, 0]
~~~

For two positive integer path-weight vectors, set $m=1+|w_0|$, $r=1+|w_1|$, $n=mr$ and $N=|h|$. Use the row-major tensor ordering of $A=17I+X\otimes I+I\otimes Y$, with weighted path Laplacians $X,Y$. An empty integer vector gives a single vertex. The real binary64 arrays $B,h,c$ have shapes $(n,)$, $(N,)$, $(N,)$ respectively and $u,v$ have shape $(n,N)$. All values must be finite, with $N\ge1$ and halfsteps $h_j>0$. Results bound the relative error of the supplied fields for the given history at every weighted prefix in [C77 nodal energy](../../cycle77/wave/WAVE.md). They do not certify other histories or solver internals.

## Transform and propagation error

The [C74 independent path routines](../../cycle74/reference/ref74.py) used by [C76](../../cycle76/oracle/ref76.py) supply dyadic candidate path transforms $Q_x,Q_y$ and eigenvalues with verified residual bounds $d_x,d_y$ for $I-Q_i Q_i^T$ and $p_x,p_y$ for $X_i Q_i-Q_i S_i$ in Frobenius norm. With $Q=Q_x\otimes Q_y$ and the corresponding diagonal $S$ of shifted sums, the code verifies $S\succeq I$ and uses

$$
 \|I-QQ^T\|_2\le d=d_x+d_y+d_x d_y,
 \quad \|AQ-QS\|_2\le p=p_x\sqrt{r(1+d_y)}+p_y\sqrt{m(1+d_x)} .
$$

The second bound follows by expanding the tensor residual and using $\|Q_i\|_F\le\sqrt{n_i(1+d_i)}$. In particular $\|Q\|_2\le\sqrt{1+d}$. Neither an eigenvalue gap nor the accuracy of a floating-point eigensolver is assumed.

Denote the exact physical history by $z=(u_*,v_*)$ and the exact solution for $(S,Q^TB)$ by $w=(a,b)$. At each modal value $s$ and halfstep $t$, take $f=(Q^TB)_i c_j$, $D=(1-t^2s)/(1+t^2s)$, $F=2t/(1+t^2s)$. The Arb update from the previous pair is

$$
 a'=Da+F(b+tf),\qquad b'=Db+F(f-sa).
$$

This is the scalar midpoint solution, using no shifts or tables from the tested methods. Write $\|\cdot\|_{A,k}$ for the prefix norm with physical stiffness $A$ and weights $\tau_j=2h_j$. Use the same notation with $S$ for diagonal energy. The history $w-Q^T z$, with $Q^T$ applied to both fields, has zero initial condition and follows the diagonal wave equation with additional forcing $(Q^TA-SQ^T)\bar u_{*,j}$. Homogeneous modal updates are orthogonal in scaled coordinates $(\sqrt{s}a,b)$. A force adds at most $\tau_j |f|$ in this energy since $F\sqrt{1+t^2s}\le 2t$. For each prefix, put

$$
 T_k=\sum_{j\le k}\tau_j,\qquad
 C_k=\max\left(1,\max_{2\le j\le k}(1+h_j/h_{j-1})/2\right).
$$

Convexity bounds $\sum_{j\le k}\tau_j\|\bar u_{*,j}\|^2$ by $C_k\sum_{j\le k}\tau_j\|u_{*,j}\|^2$. Thus Cauchy–Schwarz in time, followed by the prefix norm, gives

$$
 \|w-Q^Tz\|_{S,k}\le p T_k\sqrt{C_k/17}\,\|z\|_{A,k}.
$$

For $R=AQ-QS$, the positive semidefinite matrix $S^{-1/2}Q^TAQS^{-1/2}$ is similar to $Q^TAQS^{-1}=Q^TQ+Q^TRS^{-1}$. Its largest eigenvalue is bounded by the spectral norm of the latter, at most $1+d+p\sqrt{1+d}$. Consequently $Q$ maps diagonal to physical energy with norm at most $\sqrt{1+d+p\sqrt{1+d}}$. Finally $17I\preceq A\preceq LI$ with $L=17+4(\max w_0+\max w_1)$, using zero for an empty maximum. The combined error is

$$
 \|Qw-z\|_{A,k}\le \epsilon_k\|z\|_{A,k},
 \qquad
 \epsilon_k=d\sqrt{L/17}+pT_k\sqrt{C_k(1+d+p\sqrt{1+d})/17}.
$$

## Comparisons and costs

Arb reconstructs $y=Qw$ once per history. Energy is computed by summing $17\|u\|^2+\|v\|^2$ and weighted squares of edge differences in the physical grid. The common factor two in the time weights cancels. For submitted fields $x$ put $D_k=\|x-y\|_{A,k}/\|y\|_{A,k}$. The triangle inequalities enclose the requested error between

$$
 \max(0,(1-\epsilon_k)D_k-\epsilon_k)
 \quad\text{and}\quad
 (1+\epsilon_k)D_k+\epsilon_k.
$$

Endpoint conversion uses the C76 outward binary64 checks. Overflow gives a vacuous upper endpoint. A prefix vanishes exactly iff all its loads vanish. In that case both endpoints are zero for exactly matching fields and infinite otherwise. Any mismatch contributes to all later numerators. The oracle refuses if the spatial checks fail, $\epsilon_k\ge1$, a known nonzero candidate energy cannot be resolved or an enclosure cannot be converted safely. Arb precision is process-global. Run one check at a time per process.

The cache key is the exact byte string of $c$ with immutable input data captured at construction. A new history costs $O(nN(m+r))$ arithmetic and stores $O(nN)$ balls. Further comparisons take $O(nN)$ arithmetic. Call `clear_cache()` to discard it. The wall times `setup_seconds` and `last_seconds` include all work. The latter includes `last_target_seconds`, which is zero on cache hits. Keep these reference costs separate from solver certification costs.

Run from the project root

~~~sh
PYTHONPATH=work/cycle63/deps OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 work/venv/bin/python -B work/cycle79/oracle/test_ref79.py
~~~

The [tiny test](test_ref79.py) passed 1,092 exact rational prefix comparisons. The scalar case $s=17$, unit halfsteps, $B=1$, forcing $(9,16,9)$ returns to zero exactly at the last node. Other tests cover step jumps, subnormals, mismatched zero prefixes and heterogeneous paths. A $16\times20$ grid with 32 steps and a constant spatial mode also distinguished both sides of $10^{-6}$ in three runs, checking 288 more prefixes. The [raw log](test_ref79.log) shows substantial timing variability. These checks do not use held-out inputs.
