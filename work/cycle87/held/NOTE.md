# C87 held-out variable steps

The CSR arrays define a square matrix of order len(B). An oblique conducting ring with insulating edges and a patchy background sits on a rectangular grid. Internal edge weights are positive integers in [1,190]. Adding 512 times the identity bounds the spectrum between 512 and 2032 by row sums and diagonal dominance.

The two int64 columns are u and u+d. Reflection about the load center gives exact orthogonality of u and d. Thus the integer lattice reduction can use d and u with a unimodular change of variables. Their entries and power-of-two scalings are exactly representable.

Row i of h supplies the halfsteps for C[i]. The first real input leaves a small nonzero residue on an ascending staircase. The complex chirps use physical midpoint time on its reversal. The final input has an initial zero segment and exact opposing coefficients, jumping from magnitude 2^-95 to 2^95. The low and high halfstep clusters alternate there, with no period in the actual values. Use the archived binary64 values directly. The manifest binds the generator, this note and the archive. Generation and checks require no solver or fitted parameters.
