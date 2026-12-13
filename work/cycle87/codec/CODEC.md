# A variable-step midpoint codec with checked prefix bounds

Use [codec87.py](codec87.py) and [codec87.c](codec87.c). All numerical costs and experiments below are synthetic. No PDE benchmark entered the kernel design.

## Contract

For a set of real histories, let $L_a(u,v)$ denote the square root of
$$
 E_a=\sum_j 2h_j(\|v_j\|^2+a^2\|u_j\|^2).
$$
Norms of codes include each main coordinate and the extra coordinates at reset times in the same prefix. The following statements hold on **every prefix** of the submitted histories, including every subset of spatial rows.

- Run `prepare()` to compile once. Construct `p=fit(h,b,reset)` from a real binary64 vector of half-steps $2^{-14}\le h_j\le1/8$, a binary64 upper frequency $1\le b\le16384$ and a matching Boolean reset vector. $1\le N\le2048$. Small integer frequencies are accepted as well. Interpret the inputs as exact.
- `p.encode(u,v,start=0)` handles an arbitrary contiguous time interval beginning at the zero-based offset `start`. Arrays have matching shape with time last. The output is C contiguous, main columns first and extras in chronological order **inside that interval**. For any supported $1\le a\le b$, $G=\texttt{p.amp(a)}$ bounds the absolute-coefficient map from $L_a$. With $\epsilon=2^{-53}$ and $f_0=2^{-1022}$,
$$
 \|\widehat Y-Y\|\le\texttt{p.encode_rel}\ G L_a(u,v)+f_0,\qquad
 \texttt{p.encode_rel}=\operatorname{RN}(3.1\epsilon).
$$
Here $Y$ is the exact code. Both bounds on the encoder allow arbitrary fields, including inconsistent midpoint inputs and arbitrary cancellation.
- `p.decode(Y)` accepts any real code of length $N+\texttt{p.nr}$. It returns read-only physical fields `.u,.v` and `.stats,.rel,.floor`. Writing $(u,v)$ for exact decoding of that same code,
$$
 L_b(\widehat u-u,\widehat v-v)
 \le\texttt{p.decode_rel}\ \|Y\|+f_0,\qquad
 \texttt{p.decode_rel}\simeq\epsilon\sqrt{1+H}(3.1+2.1\sqrt H)<4.95\cdot10^{-13}.
$$
The code evaluates the expression in binary64. A separate upstream code perturbation costs its own prefix norm by exact contraction. A zero code prefix gives exact zeros. $\texttt{p.floor}=f_0$ for both kernels. No relative guarantee with respect to a cancelled signal is needed.
- Each call allows 1 to 8192 histories across all leading dimensions, real binary64 data of absolute value at most $2^{200}$, and no masked arrays. Test the decoder's input cap separately after any upstream processing. Invalid data are refused. The contract assumes intact supported arrays, lengths, code and plan, no concurrent mutation, IEEE binary64 round-to-nearest-even with gradual underflow, exact FMA before one rounding including SIMD, correctly rounded square roots, no contraction except explicit FMA, no reassociation and no excess precision. The C code screens data bits, rounding mode and gradual underflow. Use ordinary native binary64 NumPy arrays and the supplied compiler flags.

## Exact equations and scaling

Write $h=h_j$, $k=h_{j+1}$, $h_{N+1}=0$, $s=h+k$, $x=u-hv$, $z=u+kv$. Under the zero-start midpoint relation $x$ equals the previous $z$. Put $F=2h/s$, $f=F/s$, $A=f(1+b^2 k^2)$, $B=f(b^2hk-1)$, $C=f(1+b^2h^2)$ and $D=F^2 b^2=AC-B^2$. From $P_{N+1}=0$ run backward
$$
 p=P_{j+1},\qquad R=C+p,\qquad T=(D+Ap)/R,\qquad
 P_j=\begin{cases}0&\text{on a reset},\\T&\text{otherwise}.\end{cases}
$$
The main coordinate $y=\sqrt R\,z+Bx/\sqrt R=L v+J u$ uses
$$
 L=(F+kp)/\sqrt R,\qquad J=(F b^2 h+p)/\sqrt R.
$$
The extra coordinate on a reset is $w=\sqrt T\,(u-hv)$. `p.enc[j]` contains the rounded row $(L,J,-h\sqrt T,\sqrt T)$, last two entries zero without a reset. Consequently
$$
 G\ \ge\ \max_j \sqrt{\frac{L^2+(J/a)^2+\mathbf1_{\rm reset}\, T(h^2+a^{-2})}{2h}}
$$
bounds even the entrywise absolute encoder by the row-block Frobenius norm.

Use $q=\sqrt T x$ as incoming state, initialized to zero or replaced by $w$ at a reset. With $m=1/(s\sqrt R)$ the exact decoder is
$$
 \begin{pmatrix}v\\u\\q'\end{pmatrix}=
 \begin{pmatrix}
 m&-Jm/\sqrt T\\
 hm&Lm/\sqrt T\\
 \sqrt{p/R}&c
 \end{pmatrix}\binom yq,\qquad
 c=\frac{\sqrt p\,f}{R\sqrt T}(1-b^2hk).
$$
The actual queries only need these stored physical coefficients, in row-major order in `p.dec[j]`. In exact arithmetic $q'=\sqrt p\,z$. Completing the square gives
$$
 y^2+q^2=2h(v^2+b^2 u^2)+(q')^2.
$$
This holds for all $y,q$ by invertibility, so the decoder columns scaled by $(\sqrt{2h},b\sqrt{2h},1)$ are orthonormal. The preceding state output is zero immediately before a reset. The local identities therefore telescope on arbitrary codes, including codes assembled from several spatial tables. On a midpoint trajectory exact encoding followed by exact decoding recovers the source fields by induction.

## Accuracy of the one-time factors

The positive formulas avoid subtracting a small Schur complement. The inequalities
$$
 2^{-9}\le f\le2^{15},\quad f\le A,C<2^{27},\quad
 2^{-9}\le R<2^{28},\quad
 2^{-14}<D/C=2hb^2/(1+b^2h^2)\le T\le A
$$
follow from $s\ge h,k$, $s\le1/4$ and $D=AC-B^2$. Thus no formation step divides by a vanishing Riccati coefficient. All nonzero leading operands and results in the positive formulas lie between $2^{-120}$ and $2^{120}$, with slack for the rounding bounds below. In particular $F\ge2^{-11}$, $p$ is zero or in the stated range for $T$, and factors with zero numerator from $p=0$ or $k=0$ vanish exactly.

Here are details of the double-double arithmetic used only in `factors87`. They apply to arbitrary supported binary64 frequencies and grids. Put $\mu=2^{-1074}$. Each nonnegative operand has value $a=a_h+a_l$ and $|a_l|\le2\epsilon a_h$, likewise for $b$. The functions `both` and `quick` are the error-free TwoSum and FastTwoSum identities. Gradual underflow preserves their residuals under the stated range bounds. For `quick` the leading input dominates the correction as detailed next. The exact sums returned by these transforms satisfy the low-part invariant. For any positive operation the represented result differs from the operation on its represented inputs by less than $100\epsilon^2$ relatively. In these estimates every ordinary rounding error is bounded by $\epsilon|t|+\mu$. Underflow terms in the following local estimates together cost less than $\epsilon^2$ relatively, since even $2^{500}\mu<\epsilon^2$.

1. In `add`, the low operands total at most $2\epsilon(a_h+b_h)$ in absolute sum. The exact high sum's residual is bounded by $\epsilon(a_h+b_h)$. The two rounded low additions cost less than $6\epsilon^2(a_h+b_h)$, before the exact normalization.
2. In `mul`, the high product residual from FMA is exact in this range. It has magnitude at most $\epsilon a_h b_h$. The two cross terms are at most $2\epsilon a_h b_h$ each. Their FMA errors and the omitted low product cost less than $14\epsilon^2 a_h b_h$.
3. In `quo`, $q=\operatorname{RN}(a_h/b_h)$ gives $|a_h-qb_h|\le\epsilon a_h$. The two FMAs and the intervening sum compute $a-qb$ to within $12\epsilon^2 a_h$ since the unrounded residual terms have absolute sum at most $5.01\epsilon a_h$. Dividing the correction by $b_h$ costs less than $7\epsilon^2 a_h/b_h$, and replacing $b$ by $b_h$ there costs less than $12\epsilon^2 a_h/b_h$.
4. In `root`, $q=\operatorname{RN}(\sqrt{a_h})$ gives $|a_h-q^2|\le2.01\epsilon a_h$. Computing $(a-q^2)/(2q)$ by the FMA, sum and division costs less than $10\epsilon^2 q$. The exact Newton correction leaves error $(q-\sqrt a)^2/(2q)\le5\epsilon^2q$. Zero is explicit.

Each correction above is below $10\epsilon$ times the leading term in absolute value. These bounds justify FastTwoSum and the stated common local bound. To propagate it, measure errors as absolute log ratios for positive quantities. Addition takes the maximum of its two input errors, multiplication and division take their sum, square root halves the error, and each local operation adds at most $101\epsilon^2$. At a fixed next state $p$ each expression for $T$ has fewer than 100 operations even after expanding shared intermediates. The exact Riccati map is nonexpansive in log ratio. For $p'\ge p>0$, the numerator and denominator ratios both lie in $[1,p'/p]$. The case of a zero state is exact at a reset and at the right boundary. Hence the log error of any $T$ is bounded by $N 2^{15}\epsilon^2\le2^{26}\epsilon^2$. Substitution in the positive final expressions uses at most four such terms and fewer than 256 additional operations. All represented positive factors, including $g=\sqrt p f/(R\sqrt T)$ and $t=b^2hk$, are accurate within $2^{30}\epsilon^2$ relatively. Their leading parts alone cost at most $1.01\epsilon$ relatively, since the last normalization rounds the represented sum once.

The only cancellation in setup is $c=g(1-t)$. By $T\ge Ap/R$ and Cauchy,
$$
 g(1+t)\le f(1+b^2hk)/\sqrt{AC}\le1.
$$
In `muldiff`, TwoSum forms $z_h+z_l=1-t_h$ exactly. The low difference $z_l-t_l$ has magnitude at most $4\epsilon(1+t)$ up to the negligible represented-input errors. Rounding that difference, the two low products and the low sum, and dropping $g_l(z_l-t_l)$ together cost less than $64\epsilon^2g(1+t)+32\mu$. The final FMA rounds the leading product plus this correction once. Including both represented-input errors gives
$$
 |\widehat c-c|\le(1.01|c|+0.01)\epsilon.
$$
The absolute term covers cancellation even at zero. The sum of squares in `amp87` uses nonnegative terms with at most ten roundings per path including coefficient errors and the root. The final factor $1+2^{-43}$ more than covers those errors. Main and active extra coefficients and their squared terms in this computation remain normal.

## Prefix rounding analysis

Let $H$ bound the maximum absolute row sum of the $(N+1)$-by-$(N+1)$ matrix on time boundaries $0,\ldots,N$ whose diagonal is one and whose entry for $i<j$ is $\prod_{l=i+1}^j |c_l|$, with symmetric reflection. Use one-based time indices in the proof. A prefix restricts this matrix to a principal submatrix. The code takes $\rho_l=\min(1,|\widehat c_l|+2^{-49})$, rounded as implemented, which dominates $|c_l|$ by the bound above and orthonormality. Forward and backward scans $s\gets1+\rho_l s$ from $s=1$ give left and right sums including the diagonal. Adding and subtracting one gives the full row sum. Before subtracting one, the relative rounding error is at most $\gamma_{2N+1}$ with $\gamma_m=m\epsilon/(1-m\epsilon)$. Subtraction amplifies this by at most two since the sum is at least two. The final $1+2^{-37}$ factor covers the remaining rounding. The wrapper checks $1\le H\le2050$.

Write $Q$ for the vector of all incoming states on the prefix and $Y$ for its code. The exact gain from $Y$ to $Q$ is at most $\sqrt H$. Indeed each state as a linear functional of previous code coordinates has norm at most one by the local isometry, and at a reset it is a new unit coordinate. Inner products of two state functionals are bounded by the corresponding product of feedback magnitudes, since all intervening new coordinates are orthogonal to the earlier functional. A reset disconnects the two states because the preceding feedback coefficient is zero. The Gram matrix row-sum bound proves the claim.

Inject additive defects $\delta_j$ into state outputs, with any defect before a reset discarded. Their gain to the stacked incoming states is at most $H$ by the triangular product kernel's row and column sums. Their gain to the stacked scaled physical outputs is at most $\sqrt H$. Each unit state injection has future output norm at most one by telescoping the unforced isometry. Two such impulse responses overlap only after the later injection, when the earlier one is scaled by the intervening feedback product. Thus their Gram matrix obeys the same row-sum bound. Combining direct output defects with state defects gives gain $\sqrt{1+H}$ on their joint norm. All arguments extend to arbitrary subsets of histories by direct sums.

For the actual kernel let $E$ denote the joint norm of **local** output and state defects measured on the computed incoming states $\widehat Q$. Each component uses a rounded main product and one FMA for the incoming state. Including factor errors, on a single row the main contribution costs at most $3.02\epsilon$ times the magnitude of the exact main coefficient times $|y|$. The feedback contribution costs at most $2.02\epsilon$ times the magnitude of its coefficient times $|\widehat q|$, plus $0.01(1+\epsilon)\epsilon|\widehat q|$ only in the state component. Keeping the unrounded constants $2.01+O(\epsilon)$ in the first term puts the combined coefficient below $2.03$. Each physical output incurs at most $(2+\epsilon)\mu$ additionally before scaling. Both scaled columns have unit norm. Since $b\sqrt{2h}\le8192$ and $nN\le2^{24}$,
$$
 E\le\epsilon(3.02\|Y\|+2.03\|\widehat Q\|)+2^{27}\mu,
 \qquad \|\widehat Q\|\le\sqrt H\|Y\|+H E .
$$
Eliminate $\widehat Q$ and multiply by $\sqrt{1+H}$. The slack to the reported $3.1,2.1$ covers the denominator $1-2.03\epsilon H$ and final scalar evaluation. The absolute term is below $2^{34}\mu<f_0$. The encoder needs only the same main-product and FMA bound against the absolute row blocks, with additive underflow below $2^{15}\mu$.

These inequalities do not assume an overflow check after the fact. Encoder coefficients are below $2^{34}$ by the setup bounds. In decoding both stored state coefficients have magnitude at most $1+2\epsilon$. Iterating at most 2048 steps with inputs capped at $2^{200}$ keeps states below $2^{214}$; the physical coefficients are below $2^7$ by orthonormality and the half-step lower bound. All arithmetic is therefore far from overflow.

## Synthetic falsification tests and costs

Run `../../venv/bin/python -B check87.py` and `../../venv/bin/python -B cost87.py` in this directory. [The numerical checks](checks.jsonl) used 112-digit Decimal, direct Schur subtraction, the unscaled physical state recurrence and direct evaluation of the original square-completion formula. These empirical checks supplement the uniform proof. All 189,333 row prefixes on 21 grids passed. The maximum observed ratio to the square root of the sum of squared relative and absolute allowances was 0.451 for encoding and 0.193 for decoding, rounded up. The sample maximum ordinary coefficient relative error was $0.995\epsilon$ rounded up, with feedback absolute error below $0.5\epsilon$. NEON and scalar paths agreed bitwise, and 30 unsupported calls were refused. Cases include arbitrary codes with severe cancellation, subnormal rows, delayed inputs, adjacent frequencies around an exact feedback zero and the legal endpoints.

For $N=2048$, alternating $h=2^{-14},1/8$, $a=4096,b=8192$, placement has a substantial effect on independent field errors. A single reset in the middle gave $G=45.313$ to three decimals. Resetting before each large step gave $G=2.23644$, while resetting before each small step gave $G=45.3101$. All three decoder coefficients were below $8.25\cdot10^{-16}$. A constant smallest-step grid with $b=1$ and no reset gave $H=1528.85$ and the much larger decoder coefficient $3.71\cdot10^{-13}$ rounded up.

[Raw timing records](cost.jsonl) cover 15 calls per shape including first use in a shared arm64 Darwin VM with other processes running. The data below are process CPU milliseconds. Wall time to compile and load once was 2.531 seconds. Timings include allocation, screening and Python calls, and exclude data generation and downstream use.

| Alternating grid | Setup median | Amp median | Encode 192 histories median | Decode 800 histories median | Decode first | Decode range |
|---|---:|---:|---:|---:|---:|---:|
| One reset | 1.064 | 0.058 | 1.879 | 9.604 | 74.344 | 5.704–74.344 |
| Reset each rise | 0.912 | 0.034 | 2.038 | 14.529 | 16.414 | 10.455–33.612 |

Plan array storage is $93N+4r$ bytes for $r$ resets. Contiguous input and output arrays together require $8n(3N+r)$ bytes for either kernel. This excludes caller-owned originals if contiguous copies are needed, plan storage, Python and allocator overhead. The construction has one fixed array of 2049 doubles for its forward scan. Both dense kernels require only a constant amount of additional working storage. SIMD is across histories for decoding and across time for encoding. The state recurrence remains serial in time.
