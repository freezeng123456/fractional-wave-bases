# Time-block parallel C87 decoding without resets

Call [scan89.py](scan89.py) `prepare()` once and `decode(plan,Y,pool,workers)` per field. Use an intact original [C87 plan](../../cycle87/codec/CODEC.md) without resets, $1\le N\le 768$, $2^{-14}\le h_j\le1/64$, $1\le b\le16384$, aligned C-order binary64 array $Y$ of shape $(n,N)$, $1\le n\le8192$, $|Y_{ij}|\le 2^{200}$. Pass a positive Python integer and an available caller-owned ThreadPoolExecutor. No simultaneous array mutation is allowed. C87's floating-point assumptions apply on each participating thread, including nearest-even, gradual underflow, ordinary untrapped exceptions and correctly rounded FMA. The [kernel](scan89.c) uses C87's compile flags and checks the mode and code cap. It rejects unsupported data. Returned fields are read-only. Check the cap after restoring scale when applicable.

Let $E_b$ be the sum of $2h_j(|v_j|^2+b^2|u_j|^2)$ over a chosen prefix and subset of real histories. For the exact C87 decoder on the submitted code, with $\epsilon=2^{-53}$, the bound returned by `coeff(N)` is
$$
 E_b(\widehat u-u,\widehat v-v)^{1/2}
 \le 24N\epsilon\,\|Y\|_2+2^{-970}.
$$
The same prefix and subset apply on both sides. The coefficient is at most $2.047\cdot10^{-12}$. An all-zero prefix is exactly zero. Independent upstream code errors cost their own norm once by the exact C87 isometry.

## Parallel schedule

Put $B=\min(N,\text{workers})$. The state row of the C87 isometry is $q_j=d_jY_j+c_jq_{j-1}$ with scaled incoming state zero at the beginning. Its Euclidean row norm is at most one. Use consecutive time blocks with boundaries $\lfloor rN/B\rfloor$.

1. Dispatch each block independently. For all but the final block, form $\alpha=\prod c_j$ and weights $w_j=d_j\prod_{k>j}c_k$ within the block by a single reverse scan. Compute $\beta=\sum_j w_jY_j$ for every history. Check all code values including the final block.
2. A single C loop folds the boundary states by $q_{r+1}=\operatorname{fma}(\alpha_r,q_r,\beta_r)$. This pass is sequential in blocks and vectorized across histories.
3. Dispatch the blocks again, decoding physical fields by C87's multiply and FMA in each block from its supplied state. Discard the resulting terminal states. Block jobs write disjoint time slices. The Python caller waits at each phase barrier.

The arithmetic work is $O(nN)$ with $O(nB+B)$ extra stored scalars and one fixed 768-double work array per active terminal worker. The serial part includes an $O(nB)$ fold and Python dispatch. The implementation does not promise speedup. Raw thread-pool startup and any first compilation belong to the caller. Statistics report CPU and wall nanoseconds for the call, wall nanoseconds per phase and counted array bytes including an upper allowance for those C work arrays. Pool overhead, stack bookkeeping, compiler memory and plan storage are separate.

## Prefix proof

Take one history and write $\mu=2^{-1074}$. Use $\operatorname{fl}(t)=t(1+\delta)+\zeta$ with $|\delta|\le\epsilon$, $|\zeta|\le\mu$. By C87's factor proof $|\widehat d-d|\le1.01\epsilon|d|$ and $|\widehat c-c|\le(1.01|c|+0.01)\epsilon$. No relative accuracy of a near-zero feedback or product is assumed.

**A block of length $m$.** Temporarily ignore the absolute terms in the backward multiplication of the weights. This is exactly the terminal row of a perturbed recurrence using $c'_j=\widehat c_j(1+\delta_j)$ and $d'_j=\widehat d_j(1+\delta'_j)$. Each such row differs in Euclidean norm by at most $3\epsilon$, since the two component bounds are $2.03\epsilon$ and $2.02\epsilon$. Extend each to act on the state and consumed input, leaving remaining inputs unchanged. A telescoping product difference bounds the terminal row error by $(1+3\epsilon)^m-1<3.1m\epsilon$. Restoring absolute terms changes each partial product by at most $2m\mu$ by iteration, and each stored weight by at most $4m\mu$. These are **coefficient** errors charged against the input norm. Including them keeps the row error below $3.2m\epsilon$ since $m\le768$.

For the terminal dot product the longest input path through FMAs and additions is at most $m$. The eight NEON accumulators have path length $\lfloor m/8\rfloor+3+(m\bmod 8)$ for $m\ge8$, with just scalar updates for shorter blocks. Include the boundary FMA and each weight coefficient changes relatively by at most $(1+\epsilon)^{m+1}-1\le2.01m\epsilon$, with the same bound on the multiplier of the incoming state. Fewer than $m+9$ roundings contribute absolute terms, each propagated only through additions and final rounding. Thus on input $(q,Y_{\rm block})$ the computed boundary differs from the exact block terminal applied to that input by at most
$$
 8m\epsilon\,(|q|^2+\|Y_{\rm block}\|^2)^{1/2}+2^{12}\mu.
$$
This includes the fold, with generous slack. Zero and sign-changing feedback need no special rule.

**Physical row.** From the C87 multiply and FMA proof the local defect in the scaled two physical outputs and outgoing state together is bounded by
$$
 5\epsilon\,(|q|^2+|Y_j|^2)^{1/2}+2^{16}\mu.
$$
Indeed the C87 coefficients on $|Y_j|,|q|$ are $3.02\epsilon,2.03\epsilon$, and each of the three underflow terms is at most $3\mu$ before physical scaling, with scales at most $8192$. The NEON implementation transposes pairs for contiguous access while keeping these arithmetic operations unchanged.

**Combining blocks and rows.** Fix a prefix with norm $U$ on this history. Only completed blocks before its endpoint can affect it through the fold. For any local input in the two bounds above, include the untouched code through the prefix in the state norm. Exact block contractions and exact row isometries have norm at most one. Any path computing a local state uses completed block folds followed by at most the current block's physical recurrence. Its successive norm multipliers have product at most $\exp(13N\epsilon)$. The absolute terms along the path are below $2^{28}\mu$ after propagation. Thus all needed local input norms are at most $1.001U+2^{28}\mu$.

First compare exact row decoding from the computed starts with ordinary exact decoding. Inject at each completed boundary just the fold defect evaluated on its computed start. Each injection affects the remaining physical outputs with gain at most one by the C87 isometry. Next replace exact within-block row decoding from these fixed starts by actual row arithmetic. Each joint row defect propagates isometrically up to the block end or prefix end, with its terminal state then discarded. The triangle inequality on all these defects gives at most $14N\epsilon U+2^{29}\mu$. Summing by the Euclidean norm across $n\le8192$ histories gives the stated looser bound. This proof uses no future codes in a partial block for the prefix being charged.

The magnitude cap and $N\le768$ give $U<2^{205}$ for each full history. The same state induction can be taken up to a putative first overflow. Partial products and stored weights have magnitude below two, partial dots below $2^{212}$, and every physical coefficient is below $2^7$ by C87. All accepted arithmetic is far from overflow. Array dimensions keep signed C indices below $2^{24}$.

## Development check

Run `../../venv/bin/python -Bu smoke89.py` in this directory. The [small controls](smoke89.py) compare against 100-digit Decimal arithmetic on the original unscaled displacement recurrence, with direct Schur subtraction for the factors. [Results](smoke89.jsonl) cover 8,232 history-prefixes, delayed and subnormal codes, alternating steps, uneven blocks and feedback near zero. The largest observed relative error on prefixes with norm above $10^{-260}$ was below $2.01\cdot10^{-16}$. All one-block runs agreed bitwise with C87, and four unsupported calls were refused. These are empirical checks, separate from the bound above.
