"""branes.py -- brane backgrounds of eleven-dimensional supergravity at one point, exactly.

Smeared M2 _|_ M2 (harmonic function rule), coordinates X = (t, x1..x4, y1..y6):
    ds^2 = -(H1 H2)^(-2/3) dt^2 + H1^(-2/3) H2^(1/3) (dx1^2+dx2^2) + H1^(1/3) H2^(-2/3) (dx3^2+dx4^2)
           + (H1 H2)^(1/3) dy.dy,
    C    = s1 H1^-1 dt^dx1^dx2 + s2 H2^-1 dt^dx3^dx4,
with H1, H2 harmonic on flat R^6 (y).  At the point y = 0 we set H1 = H2 = 1 (the dependence on the values of
H1, H2 is fixed by the scaling weights, see structures.py), and the jets are u = dH1, v = dH2, A = ddH1, B = ddH2.
Isolated M2 (H harmonic on R^8) and M5 (H harmonic on R^5, G = *_5 dH) are given for the single-brane checks.

Output: Riemann tensor (all indices down, curvature convention of the paper), G and nabla G at X = 0, where the
coordinate basis is orthonormal (g = eta), as Fraction object arrays.  Curvature and nabla G are computed by
scripts/fourd/geometry.py (curvature, covariant_dG), which is checked against the field equations there.
"""
from fractions import Fraction as Q
import itertools, sys
from pathlib import Path
import numpy as np

import importlib.util
_spec = importlib.util.spec_from_file_location('fourd_geometry', Path(__file__).resolve().parents[1] / 'fourd' / 'geometry.py')
g4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g4)

D = 11


def zeros(*shape):
    return np.full(shape, Q(0), dtype=object)


def perm_sign(t):
    t = list(t)
    s = 1
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            if t[i] > t[j]:
                s = -s
    return s




def jets_diag(expo, U, A, transverse):
    """expo[M] = (e_M1, e_M2, ...) exponents of phi_M in log H_k; U[k] first derivatives (vector over D, nonzero on
    transverse), A[k] second derivatives (D x D).  sgn: -1 for M = 0."""
    c0 = zeros(D, D)
    c1 = zeros(D, D, D)
    c2 = zeros(D, D, D, D)
    nH = len(U)
    dL = [U[k] for k in range(nH)]
    ddL = [[[A[k][a][b] - U[k][a] * U[k][b] for b in range(D)] for a in range(D)] for k in range(nH)]
    for M in range(D):
        sg = -1 if M == 0 else 1
        c0[M, M] = Q(sg)
        dphi = [sum(expo[M][k] * dL[k][a] for k in range(nH)) for a in range(D)]
        ddphi = [[sum(expo[M][k] * ddL[k][a][b] for k in range(nH)) for b in range(D)] for a in range(D)]
        for a in transverse:
            c1[M, M, a] = sg * 2 * dphi[a]
            for b in transverse:
                c2[M, M, a, b] = sg * Q(1, 2) * (2 * ddphi[a][b] + 4 * dphi[a] * dphi[b])
    return c0, c1, c2


def put_form(T, idx, val):
    """Set all antisymmetric permutations of a 4-form component."""
    for p in itertools.permutations(range(4)):
        T[tuple(idx[i] for i in p)] = perm_sign(p) * val


def finish(c0, c1, c2, Gc, dGc):
    Gam, R = g4.curvature(c0, c1, c2)
    DG = g4.covariant_dG(Gam, Gc, dGc)
    return R, Gc, DG


Y6 = list(range(5, 11))


def m2m2(u, v, A, B, s1=1, s2=1):
    """u, v: 6-vectors; A, B: 6x6 symmetric (traceless for a solution).  Returns R, G, nabla G at the point."""
    U = [[Q(0)] * D for _ in range(2)]
    AA = [[[Q(0)] * D for _ in range(D)] for _ in range(2)]
    for i, a in enumerate(Y6):
        U[0][a], U[1][a] = Q(u[i]), Q(v[i])
        for j, b in enumerate(Y6):
            AA[0][a][b], AA[1][a][b] = Q(A[i][j]), Q(B[i][j])
    third, sixth = Q(1, 3), Q(1, 6)
    expo = [(-third, -third)] + [(-third, sixth)] * 2 + [(sixth, -third)] * 2 + [(sixth, sixth)] * 6
    c0, c1, c2 = jets_diag(expo, U, AA, Y6)
    # C_{t12} = s1/H1:  G_{y t 1 2} = d_y C_{t12} = -s1 u_y ;  d_z G_{y t12} = -s1 (A_yz - 2 u_y u_z)
    Gc = zeros(D, D, D, D)
    dGc = zeros(D, D, D, D, D)
    for k, (s, (p, q)) in enumerate([(s1, (1, 2)), (s2, (3, 4))]):
        for a in Y6:
            val = -s * U[k][a]
            put_form(Gc, (a, 0, p, q), val)
            for b in Y6:
                dv = -s * (AA[k][a][b] - 2 * U[k][a] * U[k][b])
                for pp in itertools.permutations(range(4)):
                    idx = (a, 0, p, q)
                    dGc[(b,) + tuple(idx[i] for i in pp)] = perm_sign(pp) * dv
    return finish(c0, c1, c2, Gc, dGc)


def m2(u, A, s=1):
    """Isolated M2 along t,x1,x2, H harmonic on R^8 (y = coordinates 3..10)."""
    tr = list(range(3, 11))
    U = [[Q(0)] * D]
    AA = [[[Q(0)] * D for _ in range(D)]]
    for i, a in enumerate(tr):
        U[0][a] = Q(u[i])
        for j, b in enumerate(tr):
            AA[0][a][b] = Q(A[i][j])
    expo = [(-Q(1, 3),)] * 3 + [(Q(1, 6),)] * 8
    c0, c1, c2 = jets_diag(expo, U, AA, tr)
    Gc = zeros(D, D, D, D)
    dGc = zeros(D, D, D, D, D)
    for a in tr:
        put_form(Gc, (a, 0, 1, 2), -s * U[0][a])
        for b in tr:
            dv = -s * (AA[0][a][b] - 2 * U[0][a] * U[0][b])
            for pp in itertools.permutations(range(4)):
                idx = (a, 0, 1, 2)
                dGc[(b,) + tuple(idx[i] for i in pp)] = perm_sign(pp) * dv
    return finish(c0, c1, c2, Gc, dGc)


def m5(u, A, s=1):
    """Isolated M5 along t,x1..x5, H harmonic on R^5 (y = coordinates 6..10); G_{ijkl} = s eps_{ijklm} d_m H
    (coordinate components, flat eps_5 with eps_{6789,10} = 1)."""
    tr = list(range(6, 11))
    U = [[Q(0)] * D]
    AA = [[[Q(0)] * D for _ in range(D)]]
    for i, a in enumerate(tr):
        U[0][a] = Q(u[i])
        for j, b in enumerate(tr):
            AA[0][a][b] = Q(A[i][j])
    expo = [(-Q(1, 6),)] * 6 + [(Q(1, 3),)] * 5
    c0, c1, c2 = jets_diag(expo, U, AA, tr)
    Gc = zeros(D, D, D, D)
    dGc = zeros(D, D, D, D, D)
    for p in itertools.permutations(tr):
        sg = perm_sign([tr.index(x) for x in p])
        Gc[p[:4]] = s * sg * U[0][p[4]]
        for b in tr:
            dGc[(b,) + p[:4]] = s * sg * AA[0][p[4]][b]
    return finish(c0, c1, c2, Gc, dGc)
