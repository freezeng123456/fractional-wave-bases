# An exact causal extension with minimum ranks across every cut

Use [the scalar codec and notation](../../cycle87/reset/RESULT.md). Keep a feasible placement fixed. The code must agree exactly on every valid history, and the new upper bound must hold even for arbitrary independent fields. A single state suffices. In fact each required link can be identified in one backward pass.

Write $A,B,C$ for **budget** row entries. Let $R_i\ge0$ be the squared scaling of a stored state $q_i=\sqrt{R_i}z_i$. A sufficient local test on every row after the first is
$$
\begin{pmatrix}A+P_j+R_{j-1}& B\\B&C-P_{j+1}-R_j\end{pmatrix}\succeq0.
$$
At row one require just the lower right entry nonnegative. Indeed, the code identity makes these conditions equivalent to
$$
\|Y_j\|^2+R_j|z_j|^2\le 2hD(|v|^2+a^2|u|^2)+R_{j-1}|x|^2.
$$
Using $R_i=F_i-P_{i+1}$ passes by the defining prefix minimum. On the subspace $q_{j-1}=\sqrt{R_{j-1}}(u-hv)$ the mapping from $(\sqrt{2hD}v,\sqrt{2hD}a u,q_{j-1})$ to $(Y_j,q_j)$ is therefore contractive. At row one impose $u=hv,q_0=0$. Orthogonally project onto this subspace before applying the map. The resulting contraction agrees with the exact trajectory by induction, and telescopes on arbitrary inputs. If the weight is zero, the constraint is just $q_{j-1}=0$. No division by a slack is needed.

For any raw output row $l v+m u$, including the outgoing state $(l,m)=\sqrt{R_j}(k,1)$, precompute
$$
Q=\sqrt{R_{j-1}},\qquad c=\frac{Q(m-a^2h l)}{2hDa^2+Q^2(1+a^2h^2)}.
$$
Then use $(l+hQ c)v+(m-Q c)u+c q_{j-1}$. At row one use $(l+h m)(v+a^2h u)/(1+a^2h^2)$. These are rank-one projection formulas. If both weights vanish, an interior row needs no change.

## Exactly when memory is necessary

Initialize $R_N=0$. Going backward for $j=N,\ldots,2$, let $d=C-P_{j+1}-R_j$. Put
$$
 R_{j-1}=\max(0,B^2/d-A-P_j)
$$
when $d>0$. For $d=0$ require $B=0$ and replace $B^2/d$ by zero. A negative $d$ or failed zero test is infeasible. This picks the smallest nonnegative incoming weight. Monotonicity and feasibility of the forward weights show that every check including row one passes, and that these are the componentwise least such weights.

More strongly, for any cut $i\ge1$, $R_i|x|^2$ is the maximum of $\|Y_{i+1:t}\|^2-D E_a(i+1:t)$ over all valid suffixes with incoming state $x$ and all $t\ge i$, including the empty prefix of that suffix. This follows by backward maximization over the next outgoing state, exactly the displayed Schur complement with a maximum against zero. Every incoming state is reachable by a valid past. If $R_i>0$, any linear extension ignoring all past fields beyond that cut could have its past erased while preserving the violating future code. This contradicts its gain guarantee. The lifted implementation has past-to-future rank at most one, zero at every zero weight. Thus it simultaneously minimizes every cut rank among causal linear extensions of this fixed codec.

These are exact results. Rounded implementations need verified local coefficients, a state accumulation allowance and guarded cut decisions. A conservative route is to certify dyadic weights by the displayed PSD inequalities, enclose the projected factors, then apply [the decoder Gram argument](../../cycle87/codec/CODEC.md) with contractive local columns. No machine or speed claim is made here.
