"""Spatial construction by Chebyshev actions, DCT, local Taylor series and FFTs."""
import numpy as np
from scipy.fft import dct, fft, ifft
from fourier83 import Warp


def apply_columns(w, apply_scaled, V):
    # apply_scaled applies (2A - (A0+A1)I)/(A1-A0).
    M, L = w.M, w.L
    r = w.d*np.exp(2*(w.a-w.b))/8
    Q = int(np.ceil((12*L+np.log(8*M/np.expm1(r)))/r))
    orbit = np.empty((Q+1, len(V)))
    orbit[0] = V
    orbit[1] = apply_scaled(V)
    for j in range(2, Q+1):
        orbit[j] = 2*apply_scaled(orbit[j-1])-orbit[j-2]
    G = dct(orbit, axis=0, type=3)/(Q+1)
    theta = np.pi*(np.arange(Q+1)+.5)/(Q+1)
    lam = np.exp(2*w.a)*(1+np.expm1(2*(w.b-w.a))*(1+np.cos(theta))/2)
    xg = .5*np.log(lam)
    phase = M*w.s(xg)/w.T
    cell = np.rint(phase).astype(int)
    delta = 2*(phase-cell)
    cell %= M
    assert np.max(abs(delta)) <= 1
    modes = np.arange(M)
    modes[modes > M//2] -= M
    phase_factor = np.pi*1j*modes[:, None]/M
    factors = np.ones((M, 1), dtype=complex)
    accum = np.zeros((M, len(V)), complex)
    R, remainder = 0, 1.
    while remainder > np.exp(-L)/(2*M*(2*Q+1)):
        bucket = np.zeros((M, len(V)))
        np.add.at(bucket, cell, G)
        accum += factors*ifft(bucket, axis=0, norm='forward')
        R += 1
        factors *= phase_factor/R
        G *= delta[:, None]
        remainder *= np.pi/(2*R)
    out = fft(accum, axis=0, norm='forward')
    return out.real.T*w.w, (M, Q, R, np.max(abs(out.imag)))


def diagnostic():
    # The application sees only a scaled tridiagonal matrix action. A sine
    # transform diagonalizes this specific example for an independent test.
    a, b = 4., 4.1
    h = np.resize([1/16, 1/64, 1/128], 128)
    w = Warp(a, b, h, 1e-6)
    w.sample()
    V = np.arange(1, 11, dtype=float)/10
    idx = np.arange(1, len(V)+1)
    theta = np.pi*idx/(len(V)+1)
    U = np.sqrt(2/(len(V)+1))*np.sin(idx[:, None]*theta)
    x = a+.5*np.log1p(np.expm1(2*(b-a))*(1+np.cos(theta))/2)
    target = U@((U.T@V)[:, None]*w.cardinal(x))
    def tridiagonal(X):
        Y = np.zeros_like(X)
        Y[1:] += .5*X[:-1]
        Y[:-1] += .5*X[1:]
        return Y
    columns, info = apply_columns(w, tridiagonal, V)
    err = np.linalg.norm(columns-target)/np.linalg.norm(target)
    print('columns, actions, Taylor terms, max imaginary residue', info)
    print('relative table error vs analytic sine transform', err)
    print('Binary64 illustration only. Errors in matrix actions and transforms are unverified.')
    assert err < 1e-9


if __name__ == '__main__':
    diagnostic()
