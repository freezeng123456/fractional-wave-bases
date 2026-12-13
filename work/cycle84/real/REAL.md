# Checked real polynomial and repeated-pole controls

Call `real84.prepare()` before timing compilation separately. For a constant binary64 vector of scales $1\le p<2$ of length $1\le m\le512$, use `s=real84.prepare_sites(p)`, `orbits,stats=real84.pair(A,V,p)` and `real84.make_table(o,s)` for each orbit. The caller supplies a validated canonical symmetric integer-valued binary64 CSR with int32 indices, at most five entries per row, absolute row sums at most 2048, order $1\le n\le8192$, and certified $512I\preceq A\preceq2048I$. The two input columns are binary64 with absolute entries at most one. Use intact distinct storage, nearest-even IEEE binary64 with gradual underflow, nontrapping arithmetic, correctly rounded FMA and square root, and serial access to the Arb precision context. Failures raise exceptions. The returned radii bound spatial columns. Downstream interpolation, temporal calculations, synthesis and cancellation still require separate checks.

## Polynomial branch

For $p=1$, set $D=(1280I-A)/768$. The cosine at index $i$ is $T_i(D)V$, with $T_i$ the Chebyshev polynomial of the first kind. [poly84.c](poly84.c) forms $x_0$ by truncating $2^{94}V$ toward zero. It uses the exact integer recurrence componentwise
$$
 x_1=\lfloor D x_0\rfloor,\qquad
 x_i=\lfloor 2D x_{i-1}\rfloor-x_{i-2}.
$$
Each step adds a vector with norm at most $\sqrt n\,2^{-94}$ in scaled physical units. Its effect $j$ steps later is multiplied by $U_j(D)$, with $U_j$ the Chebyshev polynomial of the second kind. Since $\|D\|_2\le1$, the initial error has gain at most one and $\|U_j(D)\|_2\le j+1$ by the sine addition formula including endpoint limits. Hence
$$
 \|2^{-94}x_i-T_i(D)V\|_2
 \le \sqrt n\,2^{-94}(1+i(i+1)/2)
$$
for each column separately. The initial output is the original $V$ exactly.

The kernel checks $|x_i|<2^{101}$ per entry. The prescribed norm bound implies this is feasible since $\sqrt n<91$. With row sums of $|1280I-A|$ at most 3328, all signed partial products and sums fit below $2^{113}$ in magnitude. To divide a signed numerator $v$ by $3\,2^s$ for $s=7,8$, arithmetic right shift gives $\lfloor v/2^s\rfloor$. Adding $3\,2^{108}$ puts it in $[0,2^{110})$. Divide the upper limb in base $2^{56}$ by 3 and combine its remainder with the low limb for one further unsigned division. The combined limb is below $3\,2^{56}$. Subtract $2^{108}$ from the quotient. This computes the mathematical floor even on negative inputs. All signed operations fit in 128 bits including the subtraction of $x_{i-2}$.

The arithmetic shift of $x_i$ by 49 and its nonnegative low 49 bits give two exactly representable parts after rescaling by $2^{-45}$ and $2^{-94}$ respectively. TwoSum returns the rounded output and its exact discarded tail. Casting never feeds back into the recurrence. Nonzero tails have magnitude at least $2^{-94}$ and the FMA accumulated square sum is free of underflow. A square root gives the tail norm. The bound adds this to the displayed truncation estimate and multiplies by $1+2^{-26}$. This covers fewer than $n+16$ binary64 roundings on nonnegative quantities with unit roundoff $2^{-53}$. The two integer work vectors and adjusted stencil take $32n+4\,\mathrm{nnz}(A)$ bytes on the test machine. The fused computation and checking time is charged to `cert_ns` once.

For $k=m+1$, the nodes are $1280-768\cos\theta_j$ with $\theta_j=(2j+1)\pi/(2k)$, $0\le j<k$. The inverse cosine transform has row zero $1/k$ and remaining entries $2\cos(i\theta_j)/k$. Exact reduction modulo $4k$ and reflections require only $k$ Arb cosine evaluations. Each split coefficient is checked to absolute error below $2^{-96}$ with [sites82.split](../../../outputs/FracWave/sites82.py). Every integer index product here is below $2^{20}$.

## Repeated real scale

For $1<p<2$ use the C82 [checked recurrence](../../cycle82/basis/BASIS.md) and one factorization for both sources and all iterations. The [Q192 site verification](../../cycle82/bank/BANK.md) in $t$ and the cardinal coefficients do not depend on spectral endpoints. An Arb affine remapping of each verified C82 node produces the new interval enclosure and the code checks strict separation again.

Here $a=512$, $b=2048$, $\tau=1536$. With the notation of the C82 proof the compensated product includes $-a x$ separately. Therefore $F/\tau\le (2048+512)X/1536=5X/3$. The $d$ error after division is at most $(2048+160)(5/3)e^2 X+2^{-710}\le4000e^2 X+2^{-710}$, where $e=2^{-53}$. The exact normalized matrix $(A-512I)/1536$ has absolute row sums at most one by $A_{ii}\ge512$. The low part of $d$ is bounded by $50eF/\tau+2^{-710}$ from the FMA remainder and low accumulator estimate. Thus $|d_h|+|d_l|\le1.002X+2^{-700}$ and the C82 absolute term budgets remain $U_*+pC_*+3.01p^2X$, $C_*+2.01pX$, $U_*+4.01X$ up to $2^{-675}$. The worst coefficient from the accumulator and the changed $d$ error is bounded by $2048\cdot4.01+2\cdot4000<2^{16}$. Consequently [check82](../../cycle82/basis/basis82.c) retains its original scalar guard for this interval. The final injection and propagation proof is unchanged.

## Public checks

[check84.py](check84.py) compares every orbit column against 100-digit modal arithmetic, including exact spectral endpoints, nearly identical inputs and adjacent scales at 1 and 2. It also compares every polynomial output bitwise with a Python integer replay and checks selected split map columns with 384-bit root bracketing. [Results](check84.log) give maximum observed error divided by radius below 0.999999986. The near equality comes from measuring the actual discarded bits.

[cost84.py](cost84.py) times the sites, both orbits and both checked transforms on a public weighted five-point grid. [Three alternating observations](cost84.log) at $n=4096$, $m=80$ gave median orbit times of 16.0 ms for the polynomial and 148.4 ms at $p=4/3$. Corresponding combined setup medians were 55.2 and 209.7 ms. These are same-degree development costs only. They omit wave certification and queries and establish no equal-accuracy crossover. To reproduce, run each script with `OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 ../../venv/bin/python -B` from this directory.
