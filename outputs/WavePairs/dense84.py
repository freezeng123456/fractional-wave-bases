"""Independent nonseparable integer graph audit for C82 midpoint histories.

All approximate eigensolver steps make proposals only. The exact integer
stiffness and the final dyadic modal data determine the rigorous bounds.
See README.md for assumptions and cost.
"""
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from numbers import Integral
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, issparse
from flint import arb, arb_mat, fmpz_mat


_spec = spec_from_file_location('_ref82', Path(__file__).resolve().parents[2]
                                / 'work/cycle82/oracle/ref82.py')
_temporal = module_from_spec(_spec)
_spec.loader.exec_module(_temporal)
_precision = _temporal._precision


def _matrix(A):
    if not (issparse(A) and A.format == 'csr' and A.ndim == 2
            and A.shape[0] == A.shape[1] and A.shape[0]
            and A.dtype.kind in 'iuf'):
        raise ValueError('Expected square real CSR stiffness')
    # Do not let CSR duplicate summation or integer overflow change the target.
    A = A.copy()
    A.check_format(full_check=True)
    if (A.nnz >= 2**32 or not np.all(np.isfinite(A.data))
            or not np.all(np.abs(A.data.astype(float)) <= 2.**28)
            or np.any(A.data != A.data.astype(np.int64))):
        raise ValueError('Expected integer-valued CSR with bounded entries')
    # Duplicate sums have magnitude at most 2^60. Rebuild the canonical
    # flags even if the caller modified raw CSR arrays.
    A = csr_matrix((A.data.astype(np.int64), A.indices, A.indptr), shape=A.shape)
    A.sum_duplicates()
    A.eliminate_zeros()
    if (np.any(np.abs(A.data) > 2**28)
            or np.any(np.diff(A.indptr)>5) or np.any(A.diagonal()<17)
            or (A != A.T).nnz or np.any(np.asarray(A.sum(axis=1)).ravel()<17)
            or np.count_nonzero(A.data>0) != A.shape[0]):
        raise ValueError('Expected >=17 I plus a five-point weighted graph Laplacian')
    return A


def _fixed(v, bits):
    return np.frompyfunc(int, 1, 1)(np.ldexp(v, bits))


def _residual(A, Q, S, bits):
    U = np.empty_like(Q)
    for i, (start, end) in enumerate(zip(A.indptr, A.indptr[1:])):
        U[i] = sum(int(A.data[j])*Q[A.indices[j]] for j in range(start,end))
    return (U << bits) - Q*S


def _clusters(s, threshold):
    perm = np.argsort(s)
    starts = np.flatnonzero(np.diff(s[perm]) > threshold)+1
    return [I for I in np.split(perm, starts) if len(I)>1]


def _proposal(A, bits):
    """Iterative refinement in a fixed-point representation. No roundoff
    assumptions enter the final check. Handle unresolved gaps in small blocks.
    """
    n = A.shape[0]
    scale, scale2 = 1 << bits, 1 << (2*bits)
    lam, q = eigh(A.toarray().astype(float), driver='evd')
    Q, S = _fixed(q,bits), _fixed(lam,bits)
    trace = []
    for it in range(12):
        R = _residual(A,Q,S,bits)
        abs_max = max(abs(R.max()),abs(R.min()))
        bound = n * abs_max
        trace.append((it,float(Fraction(bound,scale2))))
        if bound <= (scale2 >> 110):
            return Q,S,R,trace
        # Rayleigh corrections and first-order off-diagonal updates.
        q = np.ldexp(Q.astype(float), -bits)
        r = np.ldexp(R.astype(float), -2*bits)
        F = q.T @ r
        T = S + _fixed(F.diagonal(), bits)
        gaps = np.ldexp((T[None,:]-T[:,None]).astype(float), -bits)
        threshold = 16*np.linalg.norm(r)
        blocks = _clusters(T, int(np.ldexp(threshold,bits)))
        # Reorthogonalization and Rayleigh-Ritz in unresolved blocks.
        X = np.zeros_like(q)
        np.divide(F,gaps,out=X,where=np.abs(gaps)>threshold)
        norms = (Q*Q).sum(axis=0)
        np.fill_diagonal(X,np.ldexp((scale2-norms).astype(float), -2*bits-1))
        rotations = []
        for I in blocks:
            if len(I)>64:
                raise ArithmeticError('Unresolved cluster too large')
            J = np.ix_(I,I)
            C = Q[:,I]
            X[J] = np.ldexp((scale2*np.eye(len(I),dtype=object)-C.T@C).astype(float),
                            -2*bits-1)
            anchor = S[I[0]]
            H = (F[J]+F[J].T)*.5
            H[np.diag_indices_from(H)] += np.ldexp((S[I]-anchor).astype(float),-bits)
            d, W = eigh(H,driver='evd')
            T[I] = anchor + _fixed(d,bits)
            W = _fixed(W,bits)
            identity = scale2*np.eye(len(I), dtype=object)
            for _ in range(2):
                W += (W@(identity-W.T@W)) >> (2*bits+1)
            rotations.append((I,W))
        # Tiny resolved gaps can make X far larger than r/||A||.
        # Apply their corrections without binary64 mixing into distant modes.
        small = (np.abs(gaps)<.01) & (np.abs(gaps)>threshold) & (X!=0)
        close = list(zip(*np.nonzero(small)))
        coeff = _fixed(X[small],bits)
        X[small] = 0.
        P = Q + _fixed(q@X, bits)
        for (i,j),w in zip(close,coeff):
            P[:,j] += (Q[:,i]*w) >> bits
        for I,W in rotations:
            P[:,I] = (P[:,I]@W) >> bits
        Q,S = P,T
    raise ArithmeticError(f'Unresolved eigensystem, proposal bounds {trace}')


def _verified(A,bits):
    # Both checks are integer identities followed by outward Arb square roots.
    Q,S,R,trace = _proposal(A,bits)
    n=A.shape[0]
    scale2=1 << (2*bits)
    # An exact eigenpair can still have a binary64 normalization error.
    # Apply a dyadic Newton polar correction if necessary and recheck both.
    for trial in range(3):
        L=fmpz_mat(Q.tolist())
        gram=L.transpose()*L
        for i in range(n):
            gram[i,i] -= scale2
        delta=arb((sum(int(v)**2 for v in gram.entries()),-4*bits)).sqrt().upper()
        if delta < arb((1,-100)) or trial==2:
            break
        repair = np.array([int(v)>>(2*bits+1) for v in (L*gram).entries()],
                          dtype=object).reshape(n,n)
        Q -= repair
        R = _residual(A,Q,S,bits)
    rho=arb((sum(v*v for v in R.flat),-4*bits)).sqrt().upper()
    if (not delta < arb((1,-100)) or not rho < arb((1,-100))
            or min(S) < (1 << bits)):
        raise ArithmeticError(f'Unresolved transform ({delta}, {rho})')
    xt=arb_mat(n,n,[arb((v,-bits)) for v in Q.T.flat])
    s=[arb((v,-bits)) for v in S]
    return xt,s,delta,rho,trace


class Oracle(_temporal.Oracle):
    """Same check and last_interval interface as the tensor ref82.Oracle."""
    def __init__(self,A,B,h,bits=192):
        start=perf_counter()
        if not isinstance(bits,Integral) or not 192 <= bits <= 448:
            raise ValueError('Expected an integer bit count from 192 to 448')
        self.bits=int(bits)
        A=_matrix(A)
        n=self.n=A.shape[0]
        B=np.asarray(B)
        if B.shape!=(n,2) or B.dtype.kind not in 'iu':
            raise ValueError('Expected integer loads of shape (n,2)')
        h=np.asarray(h)
        self.N=N=h.size
        h=_temporal._c76._float64(h,(N,))
        if not N or np.any(h<=0):
            raise ValueError('Expected a nonempty vector of positive halfsteps')
        with _precision(self.bits):
            self._xt,self._s,self.delta,self.rho,self.proposal_trace=_verified(A,self.bits)
            a,b=B.T.tolist()
            j=max(range(n),key=lambda i:abs(a[i]))
            self._q=q=Fraction(b[j],a[j]) if a[j] else Fraction(0)
            residual=[q.denominator*y-q.numerator*x for x,y in zip(a,b)]
            self._nonzero=any(a),any(residual)
            cols=[arb_mat(n,1,col) for col in (a,residual)]
            self._original=[col.entries() for col in cols]
            self._modal=[(self._xt*col).entries() for col in cols]
            self._h=list(map(arb,h.tolist()))
            self._distortion=(self.delta+self.rho).upper()
            self._transfer=(self.rho/(1-self.delta).sqrt()).upper()
            if not (self._distortion<1 and self._transfer<1):
                raise ArithmeticError('Unresolved spatial transform')
        self.last_interval=self.last_seconds=self.last_target_seconds=None
        self.clear_cache()
        self._columns=None
        self.setup_seconds=perf_counter()-start

    def _project(self,x,alpha):
        if not alpha:
            return list(map(arb,x.tolist()))
        if self._columns is not None:
            # Real and imaginary parts are finite native float64 vectors.
            column=self._columns.get(x.tobytes())
            if column is not None:
                return column
        return (self._xt*arb_mat(self.n,1,x.tolist())).entries()

    def check(self,alpha,c,u,v):
        """Outward upper bounds per prefix, with both ends in last_interval."""
        start=perf_counter()
        self.last_interval=self.last_seconds=self.last_target_seconds=None
        alpha=_temporal._frac(alpha)
        if not 0<=alpha<=1:
            raise ValueError('Expected 0 <= alpha <= 1')
        c=_temporal._array(c,(self.N,2))
        u=_temporal._array(u,(self.n,self.N))
        v=_temporal._array(v,(self.n,self.N))
        self._columns={}
        try:
            if alpha:
                # Use matrix products instead of O(N) matrix-vector products.
                # Cache by exact vector bytes for this call only. No rounding
                # assumptions or lossy fingerprints enter the lookup.
                with _precision(self.bits):
                    for field in (u.real,v.real,u.imag,v.imag):
                        if not np.any(field):
                            self._columns[np.zeros(self.n).tobytes()]=[arb(0)]*self.n
                            continue
                        P=self._xt*arb_mat(field.tolist())
                        for col,row in zip(field.T,P.transpose().tolist()):
                            self._columns[col.tobytes()]=row
            upper=super().check(alpha,c,u,v)
            self.last_seconds=perf_counter()-start
            return upper
        finally:
            self._columns=None
