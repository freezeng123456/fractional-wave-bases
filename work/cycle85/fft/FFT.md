# Checked two-source convolution

[Python API](fft85.py) and [C kernel](fft85.c). For $n$ sites and $N$ times, define the exact causal convolution
$$
 Z_{ift}=\sum_{a=0}^1\sum_{s=0}^t Y_{ifa,t-s} C_{as}.
$$
Tables are real binary64 with axes site, field, source, time. The field index distinguishes displacement and velocity. Inputs are real binary64 with axes source, time. Use two calls for complex histories and combine squared error bounds. Require $1\le n\le8192$, $128\le N\le4096$ a power of two, and $|Y|,|C|\le2^{200}$ componentwise. A query has no state. In particular any common zero forcing prefix gives an exactly zero output prefix.

~~~python
import fft85
lib = fft85.prepare()
plan = fft85.fit(Y)
out = plan.apply(C)
bounds = plan.err(fnorms)
~~~

Here `fnorms[a]` is a supplied nonnegative **upper** bound for $\|C_{a,:}\|_2$, at most $2^{240}$. Use valid aligned binary64 arrays and intact plans. Strided inputs are copied if necessary. The API requires nearest-even IEEE binary64 with gradual underflow, correctly rounded square root and FMA, nontrapping operations and no reassociation or unintended contractions. It assumes correct library array operations, Arb enclosures and single-threaded precision contexts. The C entry points check rounding mode and a subnormal round trip. Violating a checked condition raises an exception.

**Scope.** Each returned bound encloses $\|\widehat Z_{:f:}-Z_{:f:}\|_F$ over the whole supplied block relative to the exact convolution of the supplied binary64 data, in absolute units. It covers every choice of real source coefficients satisfying the contract, including nearly cancelled directions. Rounding upstream of these arrays, the choice of a relative denominator, and histories extending beyond this block require separate arguments. In particular a small prefix cannot be charged using only the corresponding input prefix if the FFT also sees future data.

## Layout and arithmetic

Use length $L=2N$, $d=\log_2 L$, $t=\lfloor(d-1)/2\rfloor$ and $u=2^{-53}$. Two adjacent sites of the same field form the real and imaginary parts of one complex row. An odd final row is paired with zero. The packed norm is exactly the joint norm. Inputs are scalar real, so the same complex multiplication applies each real convolution to both packed sites. Both transforms use an appended zero half. Truncating the circular convolution to its first $N$ entries gives the required result. Dropping the unused imaginary row and setting any leading simultaneous zero prefix to zero cannot increase the error.

Use an unnormalized decimation-in-frequency forward transform. With $a,b,c,e$ the four consecutive quarter-block entries, the four pre-twiddle outputs are
$$
 (a+c)+(b+e),\quad (a-c)-i(b-e),\quad
 (a+c)-(b+e),\quad (a-c)+i(b-e).
$$
The last three are multiplied by the appropriate first, second and third powers of the local root. At the first stage $c=e=0$ and one layer of additions disappears. At the last stage use an untwiddled length four or two butterfly. Final pairs of groups are transposed for vector lanes. All cached and query transforms use the same permutation. The inverse decimation-in-time algorithm reverses it and uses adjoint butterflies with conjugate twiddles. Its final stage retains only the first half and scales by $1/L$. Two-lane NEON evaluates independent frequencies. The fallback uses explicit scalar FMA.

For each length the code verifies one octant of the twiddles with 128-bit Arb and checks absolute coordinate errors below $2^{-54}$. Reflections and sign exchanges cover the rest. Hence the complex error of any twiddle is at most $u/\sqrt{2}$. This cost is incurred on first use of each length within a process.

## Uniform error bound

First separate relative rounding from additive underflow. An addition of complex numbers has Euclidean error at most $u$ times the exact result norm. A complex product computes the two contributions involving the first operand's imaginary part by separate rounded multiplications, then uses one FMA per coordinate. The first errors jointly have norm at most $u |\Im a||b|$, and the FMA errors at most $u(1+u)|a||b|$. The combined allowance is $((1+u)^2-1)|a||b|$. Including a twiddle's own uncertainty therefore costs a factor at most $1+2.708u$ per twiddle layer.

Every normalized layer of pair sums and differences is unitary. Exact rotations by $i$ and permutations preserve its norm. Multiplying the layer factors, with a triangle inequality at each step, gives relative normwise error allowances $D-1$ forward and $R-1$ inverse, where
$$
 D=(1+u)^{d-1}(1+2.708u)^t,\qquad
 R=(1+u)^d(1+2.708u)^t.
$$
The reference scales are $\sqrt L$ and $1/\sqrt L$ times the corresponding operand norms. The omitted first forward layer still has its exact normalization in this accounting. One can equivalently insert the exact omitted operations with zero rounding charge. For the scalar input transform the same forward factor bounds the error at a **single frequency** against $\sum_s|C_{as}|\le\sqrt N\|C_{a,:}\|_2$. Indeed the inputs to each butterfly at any frequency come from disjoint original supports. Apply the triangle inequality at each addition, propagate twiddle errors multiplicatively, and sum each leaf magnitude once.

Write $y_{fa}=\|Y_{:fa:}\|_F$, $c_a=\|C_{a,:}\|_2$. The product of a cached transform and a scalar input transform has norm bounded by $\sqrt{LN}\,y_{fa} c_a$ in exact arithmetic. For the spectral product error use the forward Euclidean bound on the cache and the forward maximum bound on the query. Expanding the difference contributes at most $D^2-1$ times the same scale. The two rounded complex products followed by the rounded source sum cost another factor $(1+u)^3$ against the sum of the individual scales. Applying the inverse bound gives
$$
 \|\widehat Z_{:f:}-Z_{:f:}\|_F
 \le \left[(1+u)^{3d+1}(1+2.708u)^{3t}-1\right]\sqrt N\sum_a y_{fa}c_a
       +\text{absolute remainder}.
$$
No product or source sum has to be well conditioned. The certificate does become relatively less useful when a combined output is tiny compared with this sum.

The public quantities are the following, evaluated in binary64.

* `ynorm[f,a]` is an upper bound $\overline y_{fa}$. The sum of squares uses two FMA lanes per row, then a row sum and a site reduction. Each path has at most $N/2+n+1$ roundings with $\gamma_{N/2+n+1}<2^{-39}$. At most $2^{26}$ rounded values contribute, so additive underflows contribute less than $2^{-995}$ to the sum. The code uses $(1+2^{-36})\sqrt{\widehat s}+2^{-470}$, covering also square-root and final rounding.
* `spectral_err[f,a]` encloses forward Frobenius error for the packed complex spectra of this source and field. It uses $(d-.99+2.71t)u\sqrt L\,\overline y_{fa}+2^{-900}$.
* `coeff[f,a]` uses $(3d+1.1+8.13t)u\sqrt N\,\overline y_{fa}$. The whole-block upper is $\sum_a\mathrm{coeff}_{fa} c_a+2^{-460}$. The supplied `err` method evaluates this and multiplies by $1+2^{-40}$. The standalone `coefficients(N,ynorm)` also accepts externally supplied true upper bounds in $[0,2^{240}]$.

For $d\le13$ each product of factors above has total first-order coefficient under $90$. The higher-order terms are bounded by $(90u)^2/(1-90u)$ by the geometric series. Fewer than 16 additional binary64 operations per nonnegative path for the scalar coefficients and square roots contribute much less than $0.001u$ on the original scales. Thus the strict slack in each displayed coefficient covers the evaluation. A final positive sum and multiplication in `err` use fewer than eight operations. Their relative errors fit the last multiplier.

**Range and floors.** One may always add $w=2^{-1022}$ per rounded real operation. Each complex addition, product or twiddle operation uses at most $8w$ as its local Euclidean floor by the same FMA accounting. A layer has at most $2^{26}$ complex entries per field and source. A transform has at most 20 layers, with amplification below $2^7$ from any layer through the unscaled transform. Their total floor is below $2^{-980}$ in Euclidean norm. This also covers inverse scaling by a binary power. Individual transformed components are bounded by $2^{215}$, full transform norms by $2^{222}$. Hence propagation of either forward floor through pointwise multiplication, source addition and inverse gives less than $2^{-745}$ in total at output. All unscaled transform intermediates, product intermediates, sums of squares and bound arithmetic remain below $2^{500}$ in magnitude for valid inputs. Even rounding an externally supplied coefficient to the subnormal grid costs less than $2^{-770}$ after multiplication by a norm upper of $2^{240}$. The final floors cover these effects with slack.

## Cost and diagnostics

Retained spectra use $128\lceil n/2\rceil N$ bytes. The numeric working buffer uses $96N$ and a real output $16nN$ bytes. `stats` includes twiddles, scalar matrices, an estimate of peak numeric array payload, process CPU setup time, and the one-time compiler wall cost. Numeric estimates exclude Python and allocator overhead, compilation, unrelated cached sizes and original backing storage behind strided views. Timings of `apply` include validation and allocation. Use external process RSS for a peak memory measurement.

[Development regression](check85.py) uses exact polynomial multiplication in balanced radix $2^{128}$ for dyadic data, with all ordinary and near-cancelled histories delayed. Coefficients stay below $2^{120}$ in magnitude. It compares the delivered arrays and the bound by exact integer squared norms. All supported lengths passed. Cases at lengths 128 and 256 also exercise large values and subnormals. The largest observed error/bound ratio was 0.002004 or less. An independent recursive radix-two natural-order Arb calculation at 200 bits checked every cached frequency for two ordinary cases. The largest ratio was below 0.101. Eight invalid arrays were refused. [Raw checks](check85.jsonl) include ratios rounded to binary64, which can underflow to zero after squaring even when the exact integer error is nonzero. [Synthetic timing script](bench85.py) and [first process](devperf85.jsonl) report raw measurements under concurrent load. These observations are diagnostic and establish no PDE performance claim.
