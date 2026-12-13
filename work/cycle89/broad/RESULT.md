# Broad-band, variable-step midpoint compression

## Uniform conclusion

Keep the fixed-in-time C82 cardinal table and the C87 causal codec. For every fixed order, every supported schedule and every reset pattern, temporal, encoding and product noise costs at most **$\sqrt2 F$** times the usual arithmetic coefficient. Here $F$ is the **existing C82 gain on stored column norms**, including its spectral ratio. There is no extra factor for spectral width or jumps between adjacent steps. A tighter replacement with the same setup complexity is given below. Errors fixed in the spatial columns and ideal interpolation keep their separate original physical charges. This result concerns the discrete physical fields, with the same conditional arithmetic assumptions as [C82](../../../outputs/FracWave/TRANSFER.md) and [C87](../../../outputs/WaveReset/README.md).

### Trace identity and prefix argument

Take real paths separately. At time $t$ put $h=h_t$, $k=h_{t+1}$ with $h_{N+1}=0$. Use $b$ at or above the physical upper frequency, within the [codec contract](../../cycle87/codec/CODEC.md). With incoming $x=u-hv$ and outgoing $z=u+kv$, the square completion says
$$
 |y_t|^2+|w_t|^2=2h(|v|^2+b^2|u|^2)+P_{t+1}|z|^2-P_t|x|^2.
$$
This is an identity on **arbitrary** $u,v$. At a reset $w_t=\sqrt{T_t}x$ and $P_t=0$, otherwise $w_t=0$ and $P_t=T_t$. All $P_t\ge0$, $P_{N+1}=0$.

For any frequency $d>0$ define $g_t(d)$ as the Frobenius norm of the exact local map from $\sqrt{2h}(v,du)$ to $(y_t,w_t)$. This also bounds the corresponding entrywise absolute matrix. Insert $(v,u)=(1,0),(0,1/d)$ in the identity and add. With $Q_t(d)=P_t(h_t^2+d^{-2})$ and $r(d)=\sqrt{1+b^2/d^2}$,
$$
 2h_t g_t(d)^2=2h_t r(d)^2+Q_{t+1}(d)-Q_t(d).
$$
For nonnegative nondecreasing $s_t$ the boundary contribution summed over all times is
$$
 -Q_1s_1^2-\sum_{t=2}^N Q_t(s_t^2-s_{t-1}^2)\le0.
$$
In particular $\sum h_t g_t(b)^2 s_t^2\le 2\sum h_t s_t^2$.

For a prefix ending at $m$, set $x_j$ equal to the norm of the true combined state for $j\le m$, then **extend $x$ by zeros to $N$**. Use $s=J\operatorname{diag}(\theta)P_{\rm adj}x$ from the C82 stored-norm transfer. The factors $J,P_{\rm adj}$ take prefix sums and adjacent sums, respectively. It is essential to extend the input to this positive operator, without truncating its output at $m$. The output is nondecreasing and bounds all needed errors up to $m$. Taking $W=\operatorname{diag}(h)$ gives
$$
 \sum_{t\le m} h_t g_t(b)^2 s_t^2
 \le\sum_{t\le N} h_t g_t(b)^2 s_t^2
 \le2\|W^{1/2}s\|_2^2\le 2 F^2 \sum_{j\le m}h_j x_j^2 .
$$
The common factor two in physical time weights cancels. The local gain already divides by $\sqrt{2h_t}$, so the left hand side times two controls the unweighted code norm, including extras at all reset rows in the prefix. The same rule holds for each real and imaginary path and for every combination of the two source columns. A cancellation does not require a bound relative to an individual signal.

A direct prefix summation by parts would leave $+Q_{m+1}s_m^2$ and is false in general. For $b=d=1$, $h=(2^{-14},1/64)$ and no resets, the first-prefix independent displacement perturbation alone has gain $3.89396858$ as checked in [the two-step control](../../cycle87/skeptic/REVIEW.md). This exceeds $\sqrt2$.

### Sharper sitewise version

Index source and site together by $i$. Let $d_i$ be the exact scalar site frequency. With stored spatial norm $f_i$, denominator $D_{ij}=\sqrt{1+h_j^2d_i^2}$ and the valid C82 dual $\rho_{ji}$ for that source, put
$$
 s_i(t)=f_i\sum_{j\le t}\rho_{ji}(x_j+x_{j-1})/D_{ij}.
$$
Each $s_i$ is nonnegative and nondecreasing, and so is each product $s_i s_l$. The scalar time solver in site energy, followed by encoding and the final product, contributes at most its common error coefficient times $\sqrt{2h_t}\sum_i g_t(d_i)s_i(t)$ in code norm. This follows directly from the two-component local rounding bound and triangle inequality on columns, also with entrywise absolute values for the product errors. For the common coefficient one may use $(T+3.3+\text{path})2^{-53}$ with C87's stated path limits. The compensated path uses $T=5.1$. Ordinary rotations require their own valid step and range hypotheses. The public var87 kernel rejects $h>1/64$.

Set $r_i=r(d_i)$. For each pair apply
$$
 2g_t(d_i)g_t(d_l)/(r_i r_l)
 \le g_t(d_i)^2/r_i^2+g_t(d_l)^2/r_l^2
$$
against $h_t s_i(t)s_l(t)$. Both boundary terms are nonpositive on summing over $t=1,\dots,N$. Expanding the square and summing over ordered pairs proves
$$
 \sum_t h_t\Big(\sum_i g_t(d_i)s_i(t)\Big)^2
 \le \sum_t h_t\Big(\sum_i r_i s_i(t)\Big)^2 .
$$
Consequently the sharper $F_*$ uses the C82 positive gain with **only the stored-norm multiplier** changed from $\max(1,b/d_i)$ to $\sqrt{1+(b/d_i)^2}$. The physical column error transfer $E$ retains its original multiplier. For an order bin $[\beta,\eta]$, a verified lower site $X_i$, integral upper stiffness bound $H$, and $H^{\alpha/2}\le b\le(1+\delta)H^{\alpha/2}$, take
$$
 r_i\le \sqrt{1+(1+\delta)^2 (H/X_i)^{\nu_i}},
 \qquad \nu_i=\begin{cases}\eta & H\ge X_i,\\ \beta & H<X_i.\end{cases}
$$
Use the original left endpoint for the denominator. A particularly simple implementation only needs the original upper multiplier $M_i^2=\max(1,H/X_i)^\eta$ in transfer82.envelope and uses $\sqrt{1+(1+\delta)^2 M_i^2}$ before dividing by the lower denominator. Or use $\sqrt2(1+\delta)F$ directly. Keep the C82 positive-evaluation padding and outward rounding, e.g. $\delta=2^{-40}$ if verified. These bounds are valid for all requests in the bin despite a changing codec.

### Decoder and arithmetic

Let $D_{\rm arith}$ be the full arithmetic coefficient times $F_*$ including padding. In exact arithmetic the assembled trajectory on the fixed stored table obeys the midpoint kinematics even with inaccurate spatial columns. Decode its exact code first conceptually. Charge its physical discrepancy as $\epsilon+E$, with $\epsilon$ the interpolation bound. An arbitrary additional code perturbation costs its own prefix norm through contraction. The decoder's rounding term needs a bound on the code of the exact stored trajectory, which need not have a monotone pointwise amplitude. Use $G(a)(1+\epsilon+E)$, where $a$ is a verified lower physical frequency. Equally valid is $F_*$ itself by the sitewise proof applied to exact modal amplitudes. Use the smaller bound if both are available. A valid pre-padding total is
$$
 \epsilon+E+D_{\rm arith}
 +\text{decode_rel}\big(\min\{G(a)(1+\epsilon+E),F_*\}+D_{\rm arith}\big)+10^{-12}.
$$
The $10^{-12}$ reserve assumes the C82 chart and cap and C87 floor arguments. The ideal code from a variable table spliced between time indices need not decode to those physical fields. This proof requires the same table throughout.

For a schedule-independent decoder cap, choose future $u$ constant and $v$ alternating on successive rows. The first incoming $x=u-h_jv_j$ is prescribed. Minimizing $v_j^2+b^2u^2$ over these choices yields $P_j\le 2\sum_{t\ge j}h_t/(h_j^2+b^{-2})$ by Riccati minimality up to the next reset. Hence
$$
 G(a)^2\le 1+(b/a)^2\left(1+\sum_t h_t/\min h_t\right)
$$
for the exact row maximum. For C82 with $a=1$, $b\le2^{14}$ and $\sum h_t\le16$, even this cap gives $G(a)<2^{24}$. Per real part $\|Bc_j\|<2^{171}$ in original units, hence the physical norm through the end is below $32^{3/2}2^{171}<2^{179}$. Use actual code screening if restoring scale before decoding, since this coarse cap alone need not prove the $2^{200}$ bound. Alternatively use $a\ge 17^{\alpha/2}/(1+2^{-40})$ and tight $b$, giving $b/a<2^{12}$, $G(a)<2^{22}$, and sharpen the forcing bound directly to $2^{170.5}$ from $2\cdot2^{63}\cdot2^{100}\sqrt{8192}$. As $G(a)\le \sqrt{1+2^{24}(1+2^{18})}<1.01\cdot 2^{21}$ this yields a code norm below $2^{200}$ on a passing check. The codec also checks magnitudes. In normalized units $S_i\le32$ and the unchanged spatial cap, term count, encoder factors and underflow padding have ample headroom. Keep exact zero prefixes and refuse on every failed range, coefficient or final accuracy check.

### Public-grid diagnostics

[probe.py](probe.py) and [the retained raw rows](probe.jsonl) are exploratory evaluations, without new PDE timing or held-out evidence. They use the published C82 A/B grids, $K=198$, $N=96$, full width and the nominal ordinary-rotation coefficient. They use dense singular values and nearest floating-point endpoints, so these figures alone are **not certificates**. At order one the estimated total using the old $G(a)F$ was $5.01\cdot10^{-4}$ and $4.31\cdot10^{-4}$. Merely replacing the worst row by $G(b)$ still gave $3.37\cdot10^{-6}$ and $1.82\cdot10^{-6}$. Moving the row gain inside the weighted operator gave $3.68\cdot10^{-7}$ and $2.74\cdot10^{-7}$. The new summation bound $\sqrt2 F$ using the same old $F$ is below $3.76\cdot10^{-7}$ and $2.82\cdot10^{-7}$ respectively, with no row-dependent online gain evaluation. The identities above, independently of those empirical figures, are the uniform result.
