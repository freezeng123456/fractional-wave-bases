# Certified recurrence for repeated-pair cardinal weights

[fastsites84.py](fastsites84.py) uses the same [pair map](PAIR.md), ordering, arithmetic assumptions and $2^{-96}$ absolute entrywise error budget as [sites84.py](sites84.py). Call `prepare()` once for the C compilation, then `prepare_sites(P)`. The fast path requires a single repeated pair $p=u+iv$ with $g=|p|^2\le4$, unnormalized columns, and the earlier parameter bounds. Other supported menus and the normalized transform use the full Arb reference. Failed checks return no certificate.

## Starting coefficients

The root verification uses the same positive brackets and exact phase argument as the reference. Let $m$ be the multiplicity and $K=2u$. At each site $t$ define
$$
 d=1-gt^2-iKt,\qquad r=\overline d/d,\qquad
 w=\frac{1}{1+mK(1+t^2)(1+gt^2)/|d|^2},
 \qquad A=2Kw\frac{1+it}{d},\qquad B=gt A .
$$
The column of the inverse evaluation matrix consists of $w$ followed by
$$
 \Re(Ar^k),\quad \Im(Br^k),\qquad k=0,\ldots,m-1.
$$
Two complex recurrences avoid dividing by a possibly small trigonometric factor. Since $K^2\le4g$ gives $|d|\le1+gt^2$,
$$
 m|A|\le\frac{2|d|}{\sqrt{1+t^2}(1+gt^2)}\le\frac{2}{\sqrt{1+t^2}},
 \qquad m|B|\le2g\le8.
$$
This decay permits a fixed error allowance independent of $m$. Put $e=2^{-53}$. Arb checks the split of $w$ to absolute $2^{-96}$. It checks each real and imaginary part of $r$ to $2e^2$ and each part of $A,B$ to $16e^2/m$. These checks include the entire site enclosure. The resulting complex errors are bounded by $3e^2$ for the multiplier and $23e^2/m$ for each starting value.

## Local rounding bound

The [C implementation](fastsites84.c) requires nearest-even binary64, gradual underflow, no excess precision or reassociation, explicitly rounded FMA, no unintended contraction, intact ordinary storage and the same serial Arb context as the reference. A double-double variable denotes the exact sum of its two binary64 components. TwoSum normalizes the seeds and each real result. Thus for a represented value $x$ the high part is the rounded value of $x$, and the low part is bounded by $e|x|+w_0$ with $w_0=2^{-1022}$. Use the same absolute allowance $e|x|+w_0$ for any rounding. The bounds below assume all represented complex magnitudes are at most 16, as verified by induction.

For the C function `dot(a,b,c,d)`, write $P=|ab|+|cd|$ for the sum of absolute products of the represented values. The two high products are rounded and added with TwoSum. The exact FMA residuals before rounding have absolute sum at most $(1+3e)eP+2^{10}w_0$. The high-addition tail is at most $(1+5e)eP+2^{10}w_0$. The four high-low cross products have absolute sum at most $(2+3e)eP+2^{10}w_0$. The omitted low-low products cost at most $e^2P+2^{10}w_0$. These follow by expanding the high/low bounds above, using $|x|\le16$.

Rounding the two FMA residuals costs at most $2e^2P+2^{12}w_0$. The low accumulator then makes two additions and four FMAs. Each partial sum before its rounding is bounded by $(4+64e)eP+2^{16}w_0$ using the preceding bounds and at most six rounding factors. Thus these six roundings together cost less than $25e^2P+2^{20}w_0$. The final normalization is an exact TwoSum. A conservative total error for the real dot product is $32e^2 P+2^{-990}$. In a complex multiplication each of the two $P$ values is bounded by the product of complex moduli, by Cauchy–Schwarz. The complex local error is therefore at most
$$
 64 e^2 |z|\,|\widehat r|+2^{-980}.
$$

## Accumulation

For either recurrence let $E_k$ be the complex error and let $z_k$ be the ideal value, with $|z_k|\le8/m$. The stored multiplier has modulus at most $1+3e^2$. Consequently
$$
 E_{k+1}\le (1+68e^2)E_k+68e^2(8/m)+2^{-980},
 \qquad E_0\le23e^2/m.
$$
For $k\le m\le256$ this gives $E_k<600e^2<2^{-96}$. It also verifies the assumed magnitude bound of 16 for every represented value, including the unused final rotation. Each output coefficient uses the stored parts of one real component without a further addition. The C82 split matrix product therefore applies unchanged.

## Development checks

Run `OPENBLAS_NUM_THREADS=1 ../../venv/bin/python -B checkfast84.py`. The [check](checkfast84.py) verifies the bracket signs and each coefficient from separate complex Cayley factors at 352-bit precision for five repeated menus. It exercises the two cases delegated to the reference. The [log](checkfast84.log) records a largest upper bound under $2.82\times10^{-32}$ and seven process-CPU measurements of both transforms for $m=137$, $p=1.0487591+0.7167706i$. Median site setup took 19.23 ms for the recurrence and 289.94 ms for the reference. The one-time compiler invocation took 649 ms wall time in this run. These figures concern site setup only. No held-out systems were used.
