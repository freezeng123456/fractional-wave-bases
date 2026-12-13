# Prefix certificate for forced midpoint rotations

`temporal82.solve(h,omega,c)` returns physical fields `u,v` indexed by
forcing row, frequency, and time step, plus process CPU and array-byte
statistics. `prepare()` compiles and caches the C kernel. Compilation is
external to timings if called in advance. Peak bytes count dense data
arrays including contiguous inputs and one finite-check mask. They omit
Python objects, stack, compiler, allocator and runtime overhead.

Let \(w\) be one **true** frequency in \([1,2^{15}]\). The caller certifies
that the exact sum of the two frequency words differs from \(w\) by at
most \(2^{-96}w\). The solver screens the normalized high word only.
A legal sum cannot involve a word larger than \(2^{70}\) in magnitude,
since even its nearest distinct neighbor on the side of zero would be
at distance at least \(2^{17}\). Every halfstep and forcing entry is an
exact binary64 number, with \(2^{-14}\le h_i\le 2^{-3}\) and each
\(|c_i|\) either zero or in \([2^{-392},1]\). Counts obey \(1\le N\le128\),
\(1\le K\le513\), \(r\in\{2,4\}\). Set \(e=2^{-53}\), \(E=e^2\). For each
row, frequency and prefix, starting from zero, the claim is

\[
  \sqrt{w^2(\widehat u_i-u_i)^2+(\widehat v_i-v_i)^2}
    \le 4e S_i,\qquad
  S_i=\sum_{j\le i}\ell_j,\qquad
  \ell_j=\frac{2h_j|c_j|}{\sqrt{1+h_j^2 w^2}} .
\]

Here \(u_i,v_i\) are exact midpoint outputs for this input. There is no
spatial, interpolation or time-discretization error in this statement.
It applies to every supported row, including a signed combination supplied
as an exact binary64 row. Combining returned rows afterwards requires
propagating their separate absolute bounds and the combination's own
roundoff. A small difference of large rows can have large relative error.

## Arithmetic

Assume binary64 round-to-nearest ties-to-even with gradual underflow,
correctly rounded operations including fused multiply-add, no reassociation
or unintended contraction, and no concurrent mutation of input arrays.
The wrapper sets the compile options. The kernel screens the rounding
mode and tiny products. Write \(D=2^{-1000}\), \(m=2^{-1074}\). Each ordinary
rounding error is at most \(e|x|+m\) for real result \(x\). All intermediates
are finite by the bounds below.

The routine `pair` is Knuth TwoSum, exact as a pair in this arithmetic.
Gradual underflow preserves its sum and difference identities since
subnormal-range sums of binary64 values are exactly representable.
Thus a normalized pair with sum \(X\) has high magnitude at most
\((1+e)|X|\) and low magnitude at most \(e|X|\), even for cancellation.
Exact negation and doubling preserve normalization. Bounds for
`add`, `mul`, `inv` refer to the sum of the two output words.

* For `add(X,Y)` the absolute error is at most
  \(64E(|X|+|Y|)+D\). The TwoSum residual of the highs is at most
  \(2e(|X|+|Y|)+m\). Summing the lows and adding that residual each
  costs at most \(8E(|X|+|Y|)+2m\). Renormalization is exact.
* For `mul(X,Y)` the absolute error is at most \(64E|XY|+D\).
  The high product's exact residual is at most \(2e|XY|+m\).
  Each cross term has magnitude at most \(2e|XY|\). Hence the three
  successive fused operations, first recovering the residual and then
  adding the cross terms, each round by at most \(10E|XY|+2m\).
  The omitted low-low term is at most \(E|XY|\).
* For `inv(X)`, \(1/2\le X\le 2^{26}\), the relative error is at most
  \(64E\). Let \(H,L\) be its input words and \(q=\mathrm{RN}(1/H)\).
  We have \(|1-Hq|\le e\), \(|Lq|<2e\).
  The two fused operations compute \(1-Xq\) within \(6E\) absolutely,
  including the negligible subnormal floor. Dividing by \(H\) gives
  \((1-Xq)/H\) within \(10E/H\). Replacing \(H\) by \(X\) in this exact
  correction changes it by at most \(3E/H\). TwoSum then adds it to
  \(q\) exactly as a pair.

## Propagation

In coordinates \(Z=(wu,v)\) one exact step is
\[
   Z'=RZ+c(p,q),\quad R=\begin{pmatrix}a&b\\-b&a\end{pmatrix},
   \quad t=hw,\quad d=1+t^2,\quad z=1/d,\quad
   a=2z-1,\quad b=2tz,\quad p=hb,\quad q=2hz .
\]
This follows by eliminating the new midpoint variables.
\(R\) is orthogonal and \(\|c(p,q)\|_2=\ell\), so \(\|Z_i\|_2\le S_i\le32\).

Relative errors in computed coefficients are bounded as follows.
The entry for \(a\) is absolute to cover \(t=1\).

| Quantity | Bound in units of \(E\) |
|---|---:|
| supplied frequency | 1024 |
| \(t\) | 2048 |
| \(t^2\) computed with the previous bound | 4352 |
| \(d\) | 4608 |
| \(z\) | 8192 |
| \(a\) absolute | 32768 |
| \(b\) | 16384 |
| \(p,q\) | 32768 |
| \(1/w\) | 4096 |

For clarity, `mul` combines bounds \(A,B\) into at most
\(A+B+66\) for these nonzero coefficient products. Use
\((1+AE)(1+BE)(1+64E)-1\) plus the floor divided by the true product,
which exceeds \(2^{-55}\) since \(2^{-14}\le t\le2^{12}\),
\(1\le d<2^{25}\). The positive addition for \(d\) costs at most
another \(66E\) relatively. Reciprocals with prior relative error \(AE\)
use \((A+64)E/(1-AE)\). Finally \(a\) costs at most
\(2\cdot8192E+64E(2(1+8192E)+1)+D\) absolutely.
Consequently the rotation matrix perturbation in spectral norm and the
load perturbation in Euclidean norm are bounded by \(2^{16}E\) and
\(2^{16}E\ell\), respectively.

Let \(X\) denote the stored two-word state before a step. In either
component let \(M\) be the sum of the absolute three products with the
computed coefficients. Then \(M\le2(\|X\|_2+\ell)\) by Cauchy-Schwarz.
For the three products and two additions the total local arithmetic error
per component is at most \(1024E M+8D\). Indeed, the absolute values of
the product outputs sum to at most \((1+64E)M+3D\). For each addition
the sum of the absolute inputs is at most \(2M+5D\) by the same bounds.
Including coefficient errors, the stored update differs from
\(RX+c(p,q)\) in norm by at most
\[
    2^{20} E (\|X\|_2+\ell) + 2^{10}D .
\]

A zero prefix gives exactly zero. Otherwise \(S_i>2^{-418}\).
Inductively, if the previous stored norm is at most \(2S_{i-1}\), local
error is bounded by \(2^{22}E S_i\), absorbing the floor. Orthogonal
propagation therefore bounds the accumulated error by
\(i\,2^{22}E S_i\le 2^{29}E S_i\) and proves the norm hypothesis.
This also bounds state magnitudes by 64, so neither coefficient formation
nor state arithmetic approaches overflow.

The output conversion alone divides the first coordinate by \(w\).
Its two-word product with `inv(om)` costs at most
\(2^{13}E|X_1|+2^{15}D\) in energy units for the updated state.
Thus pre-cast energy error is at most \(2^{30}E S_i\).
Keeping only normalized high words costs at most \(e\) times the
pre-cast energy norm. The total is at most
\((e+2^{31}E)S_i<4e S_i\) for nonzero prefixes.

## Independent controls

Run `../../venv/bin/python -B check82.py` in this directory.
The test eliminates the new displacement directly in the physical
midpoint equations. The first 36 comparisons use exact fractions and the
lower bound \(2h|c|/(1+hw)\) on each load. The others use 230-digit
decimal arithmetic. The 30,208 decimal comparisons gave a maximum
observed error of \(0.95584725eS_i\). Inputs include frequency perturbations
at both signs of the allowed limit, exact quarter turns, cancellation,
tiny impulses, signed near-identical rows and their exact differences.
These checks are diagnostics. The guarantee uses the bounds above.

A separate exact failure control uses \(w=1\), all \(h_i=1/8\),
\(c_1=1\), and \(c_2=\cdots=c_{128}=0\). Its exact squared final energy
and squared prefix budget are both \(4/65\). Rounding each operation in
the same rotation to ordinary binary64 incurs final error
\(132.62288eS_{128}\), more than 33 times the allowance.
The protected result incurs \(0.13141eS_{128}\). Both comparisons use
exact rational final states and squared errors before decimal display.

Synthetic wrapper timings in \(\mathrm{cost82.log}\) use eleven repetitions
with input creation and compilation separated. For \((N,K)=(96,200)\)
median process CPU times were 2.572 ms for two rows and 3.651 ms for
four. For \((128,513)\) they were 6.758 ms and 10.594 ms respectively.
The one-time compile and load took 0.578 s wall time on this machine.
These measurements do not include constructing or certifying frequencies.
