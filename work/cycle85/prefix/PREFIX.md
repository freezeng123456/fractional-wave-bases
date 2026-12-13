# Checking every prefix of a cached wave convolution

[Implementation](prefix85.py) · [exact arithmetic controls](check.py) · [records](check.jsonl)

## Scope

Use the C81 dyadic source chart $B=VD$, fixed order and uniform halfstep $h$ of C84. Let $c'$ be the exact chart history after normalization and $C$ its correctly rounded binary64 array. The checked convolution kernel contains the full $2h$ load factor. Let $X$ denote the true normalized solution. All norms below omit the common time factor $\sqrt{2h}$. For $w\ge\|A^{\alpha/2}\|_2$ physical energy is bounded above by the product norm with weights $(w,1)$ on displacement and velocity. The first active time is detected exactly since every nonzero chart component has magnitude at least $2^{-392}$.

The number returned by the planner bounds **only the FFT arithmetic error** relative to $X$ at every prefix. The caller must separately charge the causal error of the cached impulse table, the conversion from $c'$ to $C$ in the convolution and any final scaling error. Allowance for $c'$ versus $C$ in the denominator is part of this proof. A refusal means the caller needs a checked fallback or must withhold the result.

## A lower bound from disjoint increments

Number the active suffix starting at 1. Let $x_j=\|X_j\|_E$ and $d_j$ equal the energy norm of the true forcing increment. Unitarity gives $d_j\le x_{j-1}+x_j$, $x_0=0$. With $r=|V_1^TV_2|/(\|V_1\|\|V_2\|)\le 1/2$, the source Gram matrix obeys $V^TV\succeq(1-r)\operatorname{diag}(V^TV)$. Thus
$$
 d_j^2=(2h)^2(c'_j)^*V^T(I+h^2 A^\alpha)^{-1}V c'_j
 \ge \frac{(2h)^2(1-r)}{1+h^2w^2}
       \sum_a\|V_a\|^2|c'_{ja}|^2.
$$
Use downward enclosures of the right side, replacing $|c'|^2$ by $|C|^2/(1+u)^2$, $u=2^{-53}$. Call these $q_j$. Define $z_1=q_1$ and $z_j=q_j/2$ for $j>1$. Each parity separately uses disjoint adjacent states. Consequently
$$
 L_i=\max_{p=0,1}\sum_{j\le i,\ j\equiv p\bmod 2}z_j
 \le\sum_{j\le i}x_j^2.
$$
This computation avoids forming a signed spatial history. It retains the full lower bound at the first active time, even after an arbitrarily long initial run of exact zeros.

## A bound on one prefix call

The [FFT kernel](../fft/fft85.py) supplies nonnegative per-field, per-source coefficients $p_{fa}$ and a per-real-path absolute allowance $f_0$. Let
$$
 S_{ai}^2=\sum_{j\le i}|C_{ja}|^2,\qquad
 g_{fi}=\sum_a p_{fa} S_{ai}+2f_0,\qquad
 E_i=w^2 g_{ui}^2+g_{vi}^2.
$$
For complex requests one call here means running both real paths. The Euclidean triangle inequality across real and imaginary parts justifies $S$ and $2 f_0\ge\sqrt{2}f_0$. The field bounds obtained this way include the small scalar padding in the FFT library through the final outward factor below. The squared norm of FFT arithmetic error on any subset of the output of a call through $i$ is bounded by $E_i$, including all cached Fourier storage errors charged in $p$.

For a block of output rows $s+1,\ldots,i$, FFT the **entire prefix through $i$**, with zeros to the right. Copy only these output rows. No block outputs are added. Exact zero-padded convolution on these rows agrees with the exact causal convolution of the whole supplied history. Leading zero rows are explicitly set to zero. The full arithmetic charge squared through any row of this block is at most the sum of $E$ over all block ends so far, including $i$. Given a target $b$, it suffices that
$$
 \sum_{\text{ends through }i} E_{\rm end}\le T_{s+1},\qquad T_j=b^2 L_j.
$$
This condition is sharp if only an error ball of radius $\sqrt{E_i}$ per call is available and $L$ is the only lower bound on squared solution norms. All of a call's unknown error can lie on its first retained row. A proof using the correlation of actual FFT errors or additional solution information could improve it.

## Exact optimum in linear work

Use the positive, nondecreasing sequences $E,T$ after outward rounding. Write $F_i$ for the least cumulative squared charge over feasible partitions of the first $i$ rows, and $M_i$ for the fewest calls. Both quantities are nondecreasing. Indeed, cutting any partition earlier reduces the last charge, keeps its start fixed or discards it entirely, and removes later intervals. Initialize $F_0=M_0=0$. For each successive $i$ choose the **smallest** $s<i$ with
$$
 F_s+E_i\le T_{s+1}.
$$
Set $F_i=F_s+E_i$, $M_i=M_s+1$ and store $s$. Inductively the stored path through $s$ minimizes both objectives there. Every feasible last interval must start after some prefix $t\ge s$, so its previous charge is at least $F_s$ and its previous count is at least $M_s$. This proves both optima are attained simultaneously. If no $s$ works, no extension is feasible. The same applies to a violated call cap. Since $E_i$ increases weakly, the pointer $s$ never needs to move left. Backtrace yields the full partition. The test takes $O(N)$ operations and storage with bounded binary64 exponent range. In the usual one-call case the initial comparison $E_N\le T_1$ suffices. After it fails, all comparisons and sums in this algorithm are exact integers in a shared dyadic unit.

Taking the longest affordable first interval can waste a call. At $E=(2,8,9,29)$ and $T=4E$ that rule takes three calls. Splitting after the first row takes two since $2+29\le 32$.

## Sharp dynamic-range model

For perspective suppose $E_i=\delta^2 R_i$, $T_i=b^2R_i$ for one nondecreasing positive sequence $R$. Set $c=(b/\delta)^2\ge4$. Define $t_0=1,t_1=c$ and
$$
 t_{j+1}=c(t_j-t_{j-1}).
$$
These thresholds grow by at least a factor of two by induction. A range $R_N/R_1\le t_m$ needs at most $m$ calls. Use the bins $(t_{j-1},t_j]$ of $R_i/R_1$, including 1 in the first. The accumulated normalized charge through bin $j$ is at most $\sum_{l=1}^j t_l=c t_{j-1}$.

This threshold is sharp over arbitrarily fine sequences. For a mesh whose successive ratios are at most $1+\eta$, write $v_j$ for the normalized last value in interval $j$, and $v_0=1$. Feasibility implies $\sum_{l=1}^j v_l\le a v_{j-1}$ with $a=c(1+\eta)$. Let $b_j$ be each inequality's nonnegative slack. Subtraction or induction gives
$$
 v_j=t_j(a)-\sum_{l=1}^j q_{j-l} b_l,\qquad
 q_0=1,\quad q_1=a-1,\quad q_{n+1}=a(q_n-q_{n-1}).
$$
Here $t_j(a)$ denotes the threshold with $a$ in place of $c$. All $q_n$ are positive since $q_n\ge2q_{n-1}$ for $a\ge4$. For any range above $t_m(c)$ take $\eta$ sufficiently small that $t_m(a)$ is still below the range. Such a grid requires more than $m$ calls. For fixed $N$ or the actual unequal envelopes, the exact linear algorithm above is the relevant result.

The model also exhibits a genuine obstruction. At $1\le c<4$ a fine grid of sufficiently large range admits no partition at all under this budget. Choose $a=c(1+\eta)<4$. Put $s_j=\sum_{l\le j}v_l/v_j$. Starting with $s_1=1$, a further interval requires $v_{j+1}/v_j\le a-s_j$ and therefore $s_{j+1}\ge1+s_j/(a-s_j)$. This update exceeds $s_j$ by $(s_j^2-a s_j+a)/(a-s_j)$, uniformly positive while $1\le s_j<a$. Only finitely many intervals can fit, each increasing the endpoint by at most $a$. A different error estimate or a checked fallback is necessary.

## Arithmetic details

Require intact C81 chart data with both column norms at least $1/2$, cosine at most $1/2$ and entries at most one in magnitude. Use nearest-even binary64 with gradual underflow and ordinary dot products without reduced precision. For $n\le8192$, the Gram off-diagonal dot error divided by the product of the column norms is at most $\gamma_{2n}<2^{-38}$ by Cauchy–Schwarz. The two squared norms obey the same relative bound. Padding the computed cosine by $2^{-30}$ and using the known upper $1/2$ covers the dot errors and subsequent scalar operations. The returned two weights divide by $P=1+2^{-27}$.

In the implementation $1\le N\le1536$, $2^{-14}\le h\le1/64$, $1\le w\le 2^{15}$, $0\le p_{fa}\le2^{220}$, $2^{-460}\le f_0\le 1$, and $2^{-60}\le b\le1$ on a nonzero accepted call. All nonzero squared chart components are at least $2^{-784}$. $E\ge 2^{-918}$ from the absolute allowance, and the first lower envelope exceeds $2^{-836}$ under the checked weight floor 0.12. Thus the threshold stays above $2^{-957}$. The largest $E$ is below $2^{490}$. Tiny coefficient products may underflow but their lost absolute error per term is below $2^{-1022}$ before adding at least $2^{-459}$ to each field. All other active reductions are nonnegative with fewer than $2^{15}$ elementary roundings per path, including the square root, small products, complex combination and scalar operations. Their ordinary relative charges, the chart's $(1+u)^2$ factor and FFT scalar padding $1+2^{-40}$ together are below $2^{-34}$. The code multiplies $E$ by $P$ and divides the lower squared increment by another $P$. Prefix maxima preserve valid bounds. It uses $T=L b^2/P^3$ to leave room for reporting the upward-padded square root of the summed ratio. The ratio is evaluated only on accepted paths and stays normally scaled. Padding is deliberately larger than the rounding estimates. Inputs outside the stated assumptions, altered arrays or uncertified kernel coefficients supply no bound.

## Controls

Run `work/venv/bin/python -B work/cycle85/prefix/check.py` from the workspace. The checker enumerates all feasible covers on 2,400 seeded small problems, includes a comparison that loses the smaller summand in binary64 and exercises the greedy trap. It also computes exact rational midpoint fields using the original nearly dependent integer loads at $A=1024I_2$, $N=128$, $h=1/64$, $\alpha=1$. The comparison numerator uses the exact causal convolution of the rounded kernel and chart input, isolating FFT arithmetic. A first load $(2^{-100},-2^{-100})$ followed at row 66 by $(2^{100},2^{100})$ yields a worst prefix ratio $2.27\cdot10^{58}$ from the ungated FFT. Two calls give $2.34\cdot10^{-16}$ below the bound $9.95\cdot10^{-13}$. Complex and leading-zero controls also pass. An ordinary history takes one call. The final synthetic envelopes at $N=1024$ illustrate the need to cap repeated calls on extreme growth. They do not measure PDE runtimes.
