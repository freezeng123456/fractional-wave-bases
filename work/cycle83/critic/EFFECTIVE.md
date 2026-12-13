# The effective length when all supported orders are small

The audited [lower bound](../rank/RANK.md), [extrapolation](../rank/ACCURACY.md) and [upper bound](../fourier/UPPER.md) give additive $o(N)$, which can exceed the whole predicted rank. In their exact-arithmetic model let $\beta=\max_{\mathcal P_N}\alpha$ and $n=N\beta$. For $n\to\infty$ and $\varepsilon\to0$ one has
$$
 r_N\sim V\quad\Longleftrightarrow\quad \log(1/\varepsilon)=o(n).
$$
The rank on the left can cover all histories and prefixes of one spatial source, and use the same subspace for both fields. The lower bound still needs only velocity of one first impulse at the final prefix. The assertion concerns the supremum over finite real SPD spectra and loads for each family. Constants depend on the compact spectral interval and positive fixed step bounds. The proof uses no integer spectral restriction.

## Lower bound and necessity

For $n\ge1$ use $F=\max P'$ without changing variables. Each $P'$ and its first two derivatives have absolute values at most $n,n/2,n$ respectively. At any fixed distance from the spectral interval, $F\ge c_0 n$ for a constant $c_0>0$, by choosing a pair attaining $\beta$ and using the compact bounds on the arguments of $\operatorname{sech}$. Hence $V\asymp n$. Replace $N$ by $n$ in the shell count, convex tangent bound and leakage proof. The original time weights and number of steps stay unchanged. The time sum in $B^2$ cancels against the matched diagonal exactly as before, so $B^2=O(qn)$ for $1\le q\le n$. Thus
$$
 r_N\ge V-O(n/q^2+q\log(2n)+qn\varepsilon^2).
$$
Choose $q$ of order $(\log(2n)/n+\varepsilon^2)^{-1/3}$.

For the necessity argument use a fixed ellipse in log-spectrum with $|\Im z|\le1/2$. The first impulse factor is at most two. Every homogeneous factor has log modulus at most $\alpha|\Im z|+\alpha^3|\Im z|^3\le\beta$. Thus $2e^n$ replaces $2^N$ in the [Chebyshev extrapolation](../rank/ACCURACY.md). Use $K=\lceil C n\rceil$, $C>\max(1,2/\rho)$, $0<\tau<\min(\rho/2,c/(2C))$ for $\varepsilon\le e^{-cn}$. The interval need only have positive length, so no restriction $\delta<a$ is required. With $m$ extrapolated phase nodes the unweighted velocity error is
$$
 O\left(\sqrt{mN}\,[e^{n-K(\rho-\tau)}+K\varepsilon e^{K\tau}]\right).
$$
It is the **relative** error after division by $\sqrt{mN}$ that is exponentially small in $n$, even if $N$ grows much faster. Indeed, the normalized true energy per mode and step is bounded below on the enlarged interval. The lower bound applied there yields $r_N\ge V+\gamma n$ for some fixed $\gamma>0$ on every subsequence where $\varepsilon\le e^{-cn}$. Since $V\asymp n$, relative convergence fails on that subsequence.

## Upper bound without a factor of $N$ in the error

Use the joint-family construction in [UPPER](../fourier/UPPER.md), now with $S=F/n$, $L=\log(Cn^2/\varepsilon)$, $d=L/n$, $\sigma=d^{1/3}$. Clip the speed samples on $[a-1,b+1]$ to $[c_0,1]$ with $c_0$ from the preceding compact bound. Then $p\ge c_0$ on the real axis and $\Re p\ge c_0$ on the deformation region. The semiconvexity and smoothing estimates apply unchanged. Set $K=\lfloor nT/(2\pi)\rfloor$ and $M=2K+1$.

Fix a real target $x_*\in[a,b]$ and any prefix. Regard the whole trajectory $U(z)=(u_j(z),v_j(z))$ as an analytic vector in the target prefix norm, using frequency $e^{\alpha z}$ and **the same combined integrated modal forcing** at every $z$. Subtracting the two midpoint equations shows that $U(z)-U(x_*)$ solves the $z$ problem with integrated forcing
$$
 -h_j(e^{2\alpha z}-e^{2\alpha x_*})(u_j(x_*)+u_{j-1}(x_*)).
$$
The coefficient difference has modulus at most $C_1\beta(1+|x|)e^{2\max(x,0)}$ for $z=x+iy$, $|y|\le1/2$, by integration on the straight segment. Each impulse response in the target energy has norm at most
$$
 C_2\max(1,e^{-x})\exp\{n S(x)|y|+n|y|^3\}
$$
since the cubic log-modulus remainder per step is at most $\alpha^3|y|^3$. The adjacent sum costs at most two and prefix summation at most $N$ in unweighted norm. Passing to weighted time costs at most $\sqrt{h_+/h_-}$. Consequently
$$
 \|U(z)\|_*\le C_3(1+n)e^{3|x|}\exp\{nS(x)|y|+n|y|^3\}\|U(x_*)\|_* .
$$
The factor $\beta$ in the difference forcing compensates for the $N$ from prefix summation. If the true prefix vanishes the same identity gives zero for every sample.

Apply the Fourier interpolation proof directly to this vector-valued function, using the triangle inequality for integrals. In the window estimate $e^{3|x|}$ changes only the constant, since $\int_0^\infty e^{3r-r^2/2}dr$ is finite. For omitted period copies at distance $r\ge d$ outside the window use $3r-Lr^2/d^2\le 3-L-(r-d)$ for $d\le1$ and $L\ge2$, by differentiation. The remaining sum is geometric with constants independent of $N$ since $T\ge c_0(b-a)$. The relative error is therefore at most
$$
 C_4(1+n)(1+M+1/d)e^{-L}\le C_5 n^2 e^{-L}.
$$
The optional polynomial and transform stages work with $n$ in place of $N$ too. Their uniform scalar multiplier error $e^{-L}/M$ per site costs at most $C_6(1+n)e^{-L}$ by the same trajectory bound on the bounded real sample interval. Take $C$ sufficiently large. Summing squared bounds in the eigenbasis proves
$$
 r_N\le V+O(n^{1/3} L^{2/3}).
$$
Exact inverse-site evaluations can also be avoided. Keep the ideal coordinate grid $s_i=iT/M$ in the cardinal kernels and take the real sites used in the windows and time solves within $e^{-L}/n$ of $t_i$ in $[a-2d,b+2d]$. Repeating the difference-forcing argument between two such real arguments bounds the relative trajectory change by $C_7 n|\Delta t|$ in either site's energy. On this fixed compact interval the site and target energies are uniformly equivalent, and the exact-site trajectory costs at most $C_8(1+n)$ times the target norm. Since $|w'|=O(\sqrt L/d)=O(n)$, the additional relative error over $M$ columns is $O(M n^2 |\Delta t|)=O(n^2e^{-L})$. This requires $O(L+\log n)$ bisections per site in exact arithmetic.

The count concerns spatial dimension only. The time sweep still has $N$ steps. An arbitrary compact family requires access to sufficiently accurate envelope samples. None of these estimates certify rounded arithmetic.
