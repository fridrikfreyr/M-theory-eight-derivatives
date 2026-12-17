"""fourd.py -- four-dimensional invariants at a point (Lorentzian, mostly plus, eps_{0123} = +1 lower).

Inputs are exact (Fraction object arrays): W_{abcd} (Weyl), F_{ab}, T_{rab} = nabla_r F_{ab}.
The basis at four derivatives (lambda^4 under W -> l^2 W, F -> l F, T -> l^2 T):
    even: W2 = W.W, WFF = W_{abcd}F^{ab}F^{cd}, F2sq = (F.F)^2, trF4 = F_a^b F_b^c F_c^d F_d^a, DF2 = T.T
    odd:  WWd, WFFd, F2FFd, DFDFd   (tilde = (1/2) eps on the first antisymmetric pair)
at two derivatives F2 = F.F and FFd = F.Ftilde.
"""
import itertools
from fractions import Fraction as Q
import numpy as np
from geometry import ETA4, X4, zeros, eps4, raise4, riemann4, ricci4

EVEN4 = ['W2', 'WFF', 'F2sq', 'trF4', 'DF2']
ODD4 = ['WWd', 'WFFd', 'F2FFd', 'DFDFd']
BASIS4 = EVEN4 + ODD4
BASIS2 = ['F2', 'FFd']


def dual2(X):
    """(1/2) eps_{ab cd} X^{cd} on the last two indices of X (any rank >= 2)."""
    e = eps4()
    Xu = X.copy()
    for ax in (-2, -1):
        sh = [1] * X.ndim
        sh[ax] = 4
        Xu = Xu * np.array(ETA4, dtype=object).reshape(sh)
    out = zeros(*X.shape)
    for idx in itertools.product(*[range(4)] * (X.ndim - 2)):
        for a, b in itertools.product(X4, repeat=2):
            out[idx + (a, b)] = Q(1, 2) * sum(e[a, b, c, d] * Xu[idx + (c, d)] for c in X4 for d in X4)
    return out


def full(A, B):
    """A_{...} B^{...}: contraction of all indices (B raised with eta)."""
    return sum(a * b for a, b in zip(A.flat, raise4(B).flat))


def invariants(W, F, T):
    Fd = dual2(F)
    Wd = np.transpose(dual2(np.transpose(W, (2, 3, 0, 1))), (2, 3, 0, 1))   # dual on the first pair
    Td = dual2(T)
    Fu = raise4(F)
    F2 = full(F, F)
    FFd = full(F, Fd)
    # F_a^b: mixed
    Fm = [[sum(F[a, c] * ETA4[c] * (1 if c == b else 0) for c in X4) for b in X4] for a in X4]
    Fm = np.array(Fm, dtype=object)
    trF4 = sum(np.diagonal(Fm.dot(Fm).dot(Fm).dot(Fm)))
    WFF = sum(W[a, b, c, d] * Fu[a, b] * Fu[c, d] for a, b, c, d in itertools.product(X4, repeat=4))
    Fdu = raise4(Fd)
    WFFd = sum(W[a, b, c, d] * Fu[a, b] * Fdu[c, d] for a, b, c, d in itertools.product(X4, repeat=4))
    return {'F2': F2, 'FFd': FFd, 'W2': full(W, W), 'WFF': WFF, 'F2sq': F2 * F2, 'trF4': trF4,
            'DF2': full(T, T), 'WWd': full(W, Wd), 'WFFd': WFFd, 'F2FFd': F2 * FFd, 'DFDFd': full(T, Td),
            'FFd2': FFd * FFd}


def euler(W, F):
    """Gauss-Bonnet density R_abcd^2 - 4 R_ab^2 + R^2 of the on-shell 4d curvature."""
    R = riemann4(W, F)
    Ric = ricci4(F)
    Rs = sum(ETA4[a] * Ric[a, a] for a in X4)
    return full(R, R) - 4 * full(Ric, Ric) + Rs * Rs


def ibp_rhs(W, F):
    """R_abcd F^ab F^cd - 2 R_ab F^a_c F^bc, which equals (nabla F)^2 up to a divergence when
    F obeys the Maxwell equation and the Bianchi identity (checked in check_fourd.py)."""
    R = riemann4(W, F)
    Ric = ricci4(F)
    Fu = raise4(F)
    RFF = sum(R[a, b, c, d] * Fu[a, b] * Fu[c, d] for a, b, c, d in itertools.product(X4, repeat=4))
    # (F^2)^{ab} = F^{ac} F^b_c
    F2ab = [[sum(Fu[a, c] * Fu[b, c] * ETA4[c] for c in X4) for b in X4] for a in X4]
    RicF2 = sum(Ric[a, b] * F2ab[a][b] for a in X4 for b in X4)
    return RFF - 2 * RicF2
