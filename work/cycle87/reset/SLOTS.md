# Arbitrary mixing across equal components and row storage limits

Use the [same all-prefix contract](RESULT.md) for $d$ components, replacing the scalar squared magnitudes in both endpoint energies by Euclidean norms. At row $j$ the encoder emits $d+m_j$ scalars, with $0\le m_j\le c_j$ integer, and any causal linear mixing is permitted. This requires the **same isotropic endpoint bounds** on all components. A fixed spatial operator having a known mixture of distinct frequencies could have weaker requirements.

After the scalar budget check, a proposed profile is feasible if and only if
$$
 \sum_{j=i+1}^t m_j\ge d
 \quad\text{whenever}\quad
 T_{i+1}\circ\cdots\circ T_t(0)>F_i .
$$
Thus with unrestricted capacity or whole-row eligibility the minimum is $d$ times the scalar minimum. Individual capacities can make the optimum larger.

**Necessity.** For a violating interval take a scalar prefix attaining $F_i$ at $z_i=1$. Multiply each input on it by the same free vector $w\in\mathbb F^d$. Allow arbitrary inputs on rows $i+1,\ldots,t$ and impose zero output on those rows. There are $d+(t-i)d$ unknowns and $(t-i)d+\sum m_j$ homogeneous equations. If $\sum m_j<d$, a nonzero solution exists. It must have $w\ne0$, since otherwise the lower energy bound through $t$ would force all the inputs to vanish. Its energy from row $i+1$ to $t$ is at least $T_{i+1}\circ\cdots\circ T_t(0)\|w\|^2$, by minimizing independently in each physical component. This exceeds the available budget $F_i\|w\|^2$, a contradiction.

**Sufficiency.** Order all extra slots by time. Label them cyclically $1,\ldots,d,1,\ldots,d,\ldots$. Every mandatory interval includes at least one slot of each label. Apply the scalar code to component $l$ with resets wherever label $l$ occurs. Sum the scalar inequalities. Duplicate labels on a row can be discarded. Each row needs at most $d$ extra slots.

## Linear planning for arbitrary capacities

Process left endpoints $j=N,\ldots,2$. At each $j$ it suffices to consider the smallest $t\ge j$ making $[j,t]$ mandatory. If the current interval contains fewer than $d$ selected slots, add the missing number at its earliest available slots. Declare infeasibility if there is insufficient capacity. To prove optimality maintain an optimal solution containing all picks so far. It must have enough as-yet-uncommitted slots inside the current interval. Exchange those for the earliest available choices, moving only to the left inside this interval. Past requirements are covered by committed picks alone. Any future interval containing a moved slot also contains its replacement because its left endpoint is smaller. The invariant therefore persists.

The earliest right endpoint among processed requirements can only decrease as new requirements are added. Initialize $t=N$. On adding the new left endpoint $j$, test $[j,t]$. If the test passes (interval is not mandatory), skip this $j$. Longer mandatory intervals already contain a previously filled requirement ending at $t$, or are beyond the grid. Otherwise, while $[j,t-1]$ remains mandatory shrink $t$ by one, then fill the deficit on $[j,t]$. Use a deque of row capacities and a running count of selected slots in the active interval. Consume capacities in batches, so every row enters and leaves at most once and at most one batch is partial per left endpoint.

For the nonlinear compositions use the matrix
$$
 M_j=\begin{pmatrix} A_j&\Delta_j\\1&C_j\end{pmatrix}.
$$
The second column of $M_j\cdots M_t$ gives the numerator and denominator at zero. A two-stack queue storing cumulative products supports prepend, remove last, and query with or without the last matrix in amortized constant arithmetic work. No inverses are needed, even when $B_j=0$. This gives $O(N)$ arithmetic for the compressed counts, independent of $d$, and $O(N)$ storage. Materializing all $d$ streams naturally costs $O(Nd)$.

## Small example

Take $h=1/2,a=b=1,D=19/10,N=7,d=3$. Unrestricted placement costs six slots, three at each of rows 4 and 6. With capacities $(0,1,2,1,2,1,2)$ the optimum increases to eight, with counts $(0,0,2,1,2,1,2)$. Indeed $T_j(0)=4/5$, $T_j(T_{j+1}(0))=40/41$ and $F_i\le F_2=369/400$ for $2\le i<7$. All adjacent pairs from $[3,4]$ to $[6,7]$ are mandatory, so every slot in rows 3 through 7 is forced. No pair starting earlier is mandatory because $F_1=9/8$ and the backward costs are at most one.

[slots.py](slots.py) implements the planner. [check_slots.py](check_slots.py) independently enumerates tiny capacity profiles against dense Gramian obstructions and checks the cyclic assignment. [slots.log](slots.log) records 24 rational instances and 655 capacity profiles.
