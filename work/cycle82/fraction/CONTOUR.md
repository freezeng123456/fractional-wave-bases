# An all-order interpolation certificate for nonuniform midpoint waves

## Working brief

Can one real rational basis approximate the displacement and velocity fields for every fractional order and every forced history? For an SPD spectrum in $[a,b]$, zero initial data and midpoint steps $2h_j$, both fields have the same relative error operator. Rational Chebyshev sites let a contour estimate charge the wave growth and pole attenuation at the same frequency. For 96 logarithmically spaced halfsteps from .0006 to .03, 197 poles in 14 groups plus one constant certify a relative error below $7.34\,10^{-8}$ through every prefix for $0\le\alpha\le1$. The [checker](contour82.c) uses binary64 pole parameters and takes about 15 ms here. A different step profile can invalidate the design even at the same degree. The certificate concerns exact interpolation. Rounded synthesis of the spatial basis and time histories needs additional bounds. The next test is to add those charges and measure the end-to-end cost.

## Contract and reproduction

Use [contour82.py](contour82.py) with strict IEEE binary64, round to nearest, gradual underflow, correctly rounded square roots and elementary arithmetic, no reassociation or contraction. Inputs are unmodified ordinary binary64 arrays, $1\le a<b\le2^{29}$, $1\le N\le128$, $2^{-14}\le h_j\le1/8$, $1\le k\le512$. Each of the $k$ real parameters $p_i$ is greater than one and satisfies $a p_i^2<b$. The check enforces the latter with a small margin. Repeats are allowed. The exact pole is $-s_i$, where $s_i=(b-a p_i^2)/(p_i^2-1)$. The extra polynomial factor uses $p=1$ internally. Do not supply it. A nonfinite result gives no certificate.

~~~python
import contour82
contour82.build()
h,p=contour82.demo()
err=contour82.verify(h,p,17.,2.**29)
~~~

The example takes $h=$ `np.geomspace(.0006,.03,96)`, $a=17$, $b=2^{29}$, $s_i^{\rm prop}=\exp(1+1.5 i)$ for $i=0,\ldots,13$, with multiplicities
$(3,2,5,3,15,27,20,27,18,18,16,15,9,19)$.
The actual binary64 $p_i=\mathrm{fl}(\sqrt{(b+s_i^{\rm prop})/(a+s_i^{\rm prop})})$ define the design. See [binary parameters and result](demo.log). Changing these parameters or the step profile requires a fresh check. [Controls](controls.log) show rejection when all halfsteps are .03 or all poles use one central shift. Such refusals concern the bound alone. [design.py](design.py) is an untrusted heuristic based on a sampled covering linear program. It can be run with different values of $b$, angle, margin and log spacing. Its computations do not enter the proof.

## A common relative operator

For a scalar eigenvalue $\lambda\in[a,b]$, write $S$ for the strict backward shift on a time prefix, $D=(I+S)^{-1}\operatorname{diag}(1/h)(I-S)$, $H=D^2$. For arbitrary complex $c$, the midpoint solution of $u'=v$, $v'=-\lambda^\alpha u+c$ starting from zero satisfies
$$
u=(H+\lambda^\alpha I)^{-1}2(I+S)^{-1}c,\qquad v=Du.
$$
Here $c_j$ is the prescribed force during step $j$. Both fields are of the form $f(\lambda)=(H+\lambda^\alpha I)^{-1}g$ with $g$ independent of $\lambda$. Take the principal branch and use $z^0=1$.

For $a\le\lambda\le b$ put $t=\sqrt{(\lambda-a)/(b-\lambda)}$. Use the $k+1$ simple roots of
$$
P(\lambda)=\cos\big(2\arctan(t)+2\sum_i\arctan(p_i t)\big).
$$
The phase increases from zero to $(k+1)\pi$. Off $[a,b]$ define $U=\sqrt{(a-z)/(b-z)}$ with positive real part and
$$
B(z)=\frac{1+U}{1-U}\prod_i\frac{1+p_i U}{1-p_i U},
\qquad P(z)=\tfrac12(B+B^{-1}).
$$
The even rational expression in $U$ gives a polynomial of degree $k+1$ divided by $\prod_i(z+s_i)$ up to a constant. The two boundary values on $[a,b]$ agree with the cosine. In particular $|P(\lambda)|\le1$.

Interpolate each component at these sites with denominator $\prod_i(\lambda+s_i)$ and numerator degree at most $k$. The relative error operator $E$ satisfies $f(\lambda)-I_k f(\lambda)=E f(\lambda)$, where
$$
E=\frac1{2\pi i}\int_\Gamma
\frac{P(\lambda)}{P(z)}
\left[I+(\lambda^\alpha-z^\alpha)(H+z^\alpha I)^{-1}\right]
\frac{dz}{z-\lambda}.
$$
This follows by residues at $\lambda$ and the interpolation sites. At a site use continuity. The positive sector $|\arg z|\le\theta$ has $\theta=2\arctan 3<2.5$. The resolvent is analytic there away from the origin since $H$ has positive eigenvalues. The contour follows the two boundary rays, closed by circles around zero and infinity. The small circle vanishes by boundedness. The large one vanishes since $P$ grows linearly at infinity, even when $\alpha=0$.

Use the time norm $\|u\|_h^2=\sum_j h_j|u_j|^2$. A uniform bound $\|E\|_h\le\varepsilon$ therefore proves
$$
\sum_{j\le m} 2h_j (\lambda^\alpha |e_{u,j}|^2+|e_{v,j}|^2)
\le\varepsilon^2
\sum_{j\le m} 2h_j (\lambda^\alpha |u_j|^2+|v_j|^2)
$$
simultaneously for every prefix $m$. Summing in an orthonormal eigenbasis yields the same bound for physical energy with arbitrary complex spatial forcing at every step. This includes cancellations and exactly vanishing prefixes in exact interpolation.

## Matching wave growth to the pole inventory

Write $z=\rho e^{i\theta}$, $x=\log\rho$, $w=-i z^{\alpha/2}$, $d=|w|$. The lower ray gives the conjugate bound. Define the full-schedule quantities
$$
T(x,\alpha)=\sum_j\operatorname{atanh}\frac{2h_j d\sin(\alpha\theta/2)}{1+h_j^2 d^2},
\qquad C=\sqrt{\sum h_j\sum h_j^{-1}}.
$$
Solving $(D-w I)y=f$ gives $(1-h_j w)y_j=(1+h_j w)y_{j-1}+h_j(f_j+f_{j-1})$. The diagonal of $w(D-wI)^{-1}$ is $w h_j/(1-h_jw)$. Its entry with $j>l$ equals
$$
\frac{w(h_l+h_{l+1})}{(1-h_lw)(1-h_{l+1}w)}
\prod_{r=l+2}^j\frac{1+h_rw}{1-h_rw}.
$$
Each product factor has modulus equal to the exponential of the corresponding term of $T$. Also
$|1-hw|^{-1}\le |(1+hw)/(1-hw)|/\sqrt{1+h^2d^2}$.
The two denominator factors suffice because
$(1+h_l^2d^2)(1+h_{l+1}^2d^2)-d^2(h_l+h_{l+1})^2=(1-d^2h_lh_{l+1})^2$.
For $d<1$ also use $h_l+h_{l+1}\le1$. Thus every entry is bounded by $e^T\min(1,d)$. For $-w$ the products are contractions and the denominators have modulus at least $\sqrt{1+h^2d^2}$. Applying the weighted Frobenius bound on any prefix and partial fractions gives
$$
\rho^\alpha\|(H+z^\alpha I)^{-1}\|_h
\le C e^T\min(1,d).
$$

For $v_i=1/p_i$ let
$$
G(x)=\sum_i\log\left|\frac{U+v_i}{U-v_i}\right|
=\sum_i\operatorname{atanh}\frac{2v_i\Re U}{|U|^2+v_i^2}.
$$
The additional polynomial factor contributes
$G_\infty=\log|(1+U)/(1-U)|\ge\max(0,x-\log b)$
since $|1+U|^2|b-z|/(b-a)\ge\rho/b$.
It follows that $|P(z)|\ge\sinh(G+G_\infty)$.
Let $\eta$ bound $\sup_{x,\alpha} e^{T-G}$ and assume $\eta<.01$. Then
$|P(z)|^{-1}\le 2\eta e^{-T}\min(1,b/\rho)/(1-\eta^2)$.

In the Cauchy integral use $|z-\lambda|\ge\sin(\theta/2)(\rho+\lambda)$. The factor
$\rho(1+(\lambda/\rho)^\alpha)/(\rho+\lambda)$
is at most two. When $\rho\le1$, multiplying this factor by $d$ bounds it by $2\sqrt\rho$ since $\lambda\ge1$. The identity term then has weight at most $\rho$. Integrating over $x$ gives
$$
\|E\|_h\le \frac{2(1+2C)\eta}{\pi\sin(\theta/2)(1-\eta^2)}
(2+\log b+1) <17(1+2C)\eta.
$$
The cancellation of the resolvent scale by the Cauchy factor removes a potentially large extreme-eigenvalue penalty.

## Certifying the continuum with a finite grid

Sample $x_i=i\log(2)/16$, $0\le i\le640$, and $\alpha_j=j/256$, $0\le j\le256$. For $0\le x\le X=40\log 2<28$ the function $T-G$ is bounded above by its grid maximum plus
$$
r=\frac{(5k+2.5N)(.044)^2}{8}+
\frac{2.5\cdot791 N}{8\cdot256^2}.
$$
Indeed, a function with second derivative bounded in modulus by $L$ exceeds its linear interpolant by at most $L\Delta^2/8$. Apply this twice. For a wave term put $q=h_jw$. Its second derivative in $x$ is the real part of
$\alpha^2 q(1+q^2)/(2(1-q^2)^2)$.
For differentiation in $\alpha$ replace $\alpha^2$ by $(x+i\theta)^2$. Since $|1-q^2|^2\ge.1(1+|q|^2)^2$, these are bounded by $2.5$ and $2.5\cdot791$ respectively. A Green term equals $2\log|L|-\log|s_i+z|-\log(1-v_i^2)$ with
$L=\sqrt{a-z}+v_i\sqrt{b-z}$.
Write $W$ for the sum of the moduli in $L$. The root angles have cosine at least $\sqrt{.9}>.94$. Hence $|L|\ge.94W$, $|L'|\le W/2$, $|L''|\le3W/4$ using $|z|\le|a-z|,|b-z|$. Also $|s_i z/(s_i+z)^2|\le2.5$. These imply $|G''|\le5k$.

For $x\le0$ use $T(x,\alpha)\le T(0,1)$. For $x\ge X$ set $y=\alpha x$. If $y\le X$, then $T(x,\alpha)\le T(X,y/X)$ by increasing the angle at fixed $d$. Otherwise $T(x,\alpha)\le T(X,1)$ since $h_j e^{X/2}\ge1$ for all steps. Thus both tails use the sampled endpoint maxima plus the same interpolation allowance. For $G$, $R=|U|$ is increasing in $\rho$ by the explicit quotient
$R^4=(a^2+1.6a\rho+\rho^2)/(b^2+1.6b\rho+\rho^2)$.
The magnitude of $\arg U$ is largest at $\rho=\sqrt{ab}$, as follows from the tangent of twice that angle in modulus,
$.6(b-a)\rho/(ab+.8(a+b)\rho+\rho^2)$.
Thus $\cos\arg U$ has its tail minimum at the finite grid endpoint. Multiply this lower bound by the lesser of $2Rv_i/(R^2+v_i^2)$ at that endpoint and the limiting value $R=\sqrt{a/b}$ or $1$ respectively. The function of $R$ has only an interior maximum. This gives a lower bound for each argument of atanh throughout each tail.

## Floating-point enclosure for the scalar check

[The implementation](contour82.c) evaluates products for $e^{-2G}$ and $e^{2T}$ without evaluating logarithms or inverse hyperbolic functions. Set $u_0=2^{-53}$. The base `0x1.00058ba01fba0p+0` is within $u_0$ relatively of $2^{1/8192}$ by exact integer powering in [controls.py](controls.py). The recurrence for $d_{ij}=2^{ij/8192}$ forms at most 256 sequential products for each factor and applies it at most 640 times. Including base rounding, the maximum relative error is less than $2^{-34}$ since $(1+u_0)^{640(512+1)}-1<2^{-34}$. Hence the computed $\rho=d_{i,256}^2$ has relative error below $2^{-33}$. All these powers lie in $[1,2^{41}]$.

Use $\theta/2=\arctan 3<1.25$, verified for instance by the seventh-degree Taylor lower bound for $\sin(1.25)>3/\sqrt{10}$. The ninth-degree Taylor polynomial at $1.25\alpha$ bounds the desired sine from above. The sum of its absolute terms is below two. Fewer than 32 rounding factors along each expanded term give error below $2^{-45}$. The code adds $2^{-38}$. The upper sine is below .95. The positive expression $2h d\sin/(1+h^2d^2)$ is increased by $2^{-26}$. The error before this padding is bounded by $4\cdot2^{-34}+32u_0$ when the stored sine is treated as an upper input. Consequently each computed argument remains in $[0,.96]$ and upper bounds its target.

For the Green terms the constants $1.6,.8$ are rounded from exact real numbers. All intermediate sums through the unpadded argument are positive. To make the error allowance explicit, write $\delta=2^{-33}$ for the relative input bound on $\rho$. In the notation of the code, the relative errors in $n,d$ and the numerator $ab+\rho(\rho+.8(a+b))$ are below $3\delta$ each. Squaring, multiplying or dividing two such quantities costs at most $7\delta$, taking a positive square root at most $4\delta$ from that bound. Thus $r^2,r$ and $\sqrt{nd}$ are accurate within $4\delta$, the cosine within $6\delta$ and $2rv_i/(r^2+v_i^2)$ within $11\delta$. The limiting versions cost less. The minimum preserves a common relative bound. Before subtracting $2^{-26}$ the argument has error below $20\delta$, using the exact argument bound of one. Rounding the subtraction and clipping to zero therefore preserve the lower bound. No denominator vanishes.

The separate products use at most $4k+4N$ relative rounding factors, so the total relative allowance on normal results is below $2^{-40}$. A Green product may underflow. Each multiplier before the final multiplication is at most one, and adding $2^{-960}$ to the product covers at most 512 additive underflow errors of size $2^{-1022}$. The wave product is bounded by $49^{128}<2^{720}$, and no other product overflows. The largest sampled product including the tails is square rooted, then multiplied by $(1-r/32)^{-32}\ge e^r$. Here $r<1.4$ and the subtraction leaves a number above .95. The powers cost at most 32 first-order factors per input rounding, with fewer than 32 preliminary operations in $r$. Using $2^{-20}$ relative padding covers the resulting loss and the product and root allowances. The $2^{-460}$ absolute floor is conservative. Finally the two positive sums for $C$ have relative error below $2^{-44}$. An additional factor $1+2^{-20}$ covers their rounding and the final arithmetic. Returned finite values bound exact interpolation for the specified binary64 parameters. The implementation does not evaluate the sites and does not account for rounding in any later use of those sites.
