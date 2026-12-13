# Independent audit for two velocity sources

Run from the project root with `PYTHONPATH=work/cycle81/audit work/venv/bin/python -B`. Import `check` or `intervals` from [ref81.py](ref81.py). The audit imports no modules from the solver. It uses Python integers for exact dyadic computations and requires only NumPy and SciPy.

```python
worst_upper, count = check(A, B, steps, C, u, v, prec=192)
# To inspect individual bounds instead
lower, upper = intervals(A, B, steps, C, u, v, prec=192).T
```

Supply the **full** positive binary64 steps $\tau_j$, an integer $n\times2$ array $B$, and real or complex binary64 arrays $C,u,v$ of sizes $N\times2,n\times N,n\times N$. Use zero initial state and velocity forcing $B C_{j,:}^T$. An integer or integral binary64 CSR stiffness $A$ must be symmetric, diagonally dominant and positive definite. Diagonal slack and edges give a sum of squares. A null vector would be zero at each strict row and satisfy $x_i=-\operatorname{sgn}(A_{ij})x_j$ on each edge. The code rejects any connected component where a nonzero vector could satisfy these constraints.

### Enclosure

Write $z$ for the supplied field and $z_*$ for the exact discrete trajectory. In physical energy $|z|_A^2=u^*Au+v^*v$ the generator $G(u,v)=(v,-Au)$ is skew-adjoint. With $h_j=\tau_j/2$ define
$$
  (Lz)_j=(I-h_jG)z_j-(I+h_jG)z_{j-1},\qquad
  r_j=(Lz)_j-(0,\tau_j B C_{j,:}^T).
$$
Form $r_j$ exactly, including cancellation between integer columns and all time differencing. A fresh binary64 sparse march proposes $e\approx L^{-1}r$. For $r_j=(a,b)$ and previous proposal $(x,y)$, solve for midpoint velocity
$$
 (I+h_j^2 A)w=y+b/2-h_j A(x+a/2)
$$
and propose $(x+a+\tau_j w,2w-y)$. A failed solve can propose zero. The proof holds for **any** finite proposal, including a poor one or a truncated dyadic.

Let $X=z-e$. Compute the second residual $d=r-Le=L(X-z_*)$ exactly. Each homogeneous Cayley step is an isometry and $\|(I-h_jG)^{-1}\|_A\le1$, giving $|X_j-z_{*,j}|_A\le\sum_{i\le j}|d_i|_A$. For every prefix $k$, take
$$
 \|X\|_k^2=\sum_{j\le k}\tau_j |X_j|_A^2,\qquad
 T_k^2=\sum_{j\le k}\tau_j\left(\sum_{i\le j}|d_i|_A\right)^2.
$$
Triangle inequalities give
$$
 \frac{(\|e\|_k-T_k)_+}{\|X\|_k+T_k}
 \le \frac{\|z-z_*\|_k}{\|z_*\|_k}
 \le \frac{\|e\|_k+T_k}{\|X\|_k-T_k}.
$$
A nonpositive lower denominator yields an infinite upper endpoint. For a zero forcing prefix, a zero returned prefix gives zero error and any mismatch gives infinity. The bound concerns each supplied trajectory separately. It makes no uniform assertion about other coefficients.

### Rounding and cost

All real and imaginary components use a common exact input scale $2^p$ and integer halfsteps $H_j=2^s h_j$. The trial correction is quantized on the $2^{-(p+P)}$ grid with $P=$ `prec`. Both $X$ and $e$ have that scale. Their residual has scale $2^{p+P+s}$. Compute its energy root with an extra $P$ fractional bits using upward integer square roots and sum those upper roots. All prefix squared norms use integer weights $H_j$ in place of $\tau_j$, a common factor that cancels. Shift the field energies by $2(s+P)$ bits to match the squared residual bound. Final roots use integer floor or ceiling by direction. Conversion of each rational endpoint to binary64 compares exact integers and steps outward if needed.

The audit streams one sparse LU at a time. In addition to the input and its real/imaginary parts it needs a constant number of spatial vectors, a factor and $N$ endpoint pairs. The leading work is at most one independent factorization per step and $O(N\,\mathrm{nnz}(A))$ integer arithmetic operations. A wide interval is inconclusive. Larger `prec` improves integer root resolution but cannot guarantee a good floating proposal.

### Developer tests

```sh
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 work/venv/bin/python -B work/cycle81/audit/test_ref81.py
```

[Tests](test_ref81.py) use a separate dense rational midpoint solve for seven prefixes, with a delayed start, near-dependent 60-bit columns, real and complex histories, and three injected perturbations. Extreme scalar cases include the smallest positive binary64 value and the largest finite value. The [timing log](test_ref81.log) concerns a synthetic $36\times36$ grid with 96 distinct steps, independent power-of-two edge weights up to $2^{22}$ and two nearly identical loads. No held-out arrays are used.
