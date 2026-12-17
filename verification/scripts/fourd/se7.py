#!/usr/bin/env python3
"""se7.py -- the Bochner invariants, a_0 and the local Airy constant of regular Sasaki-Einstein X7, exactly.

Run from the verification directory, after python3 setup_action.py (exact Fractions; NumPy object arrays):
    OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/fourd/se7.py                         # fast part, about 4 min
    OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/fourd/se7.py --slow \
        --spaces S7,V52 --prime 699961                                                       # + the whole action
Spaces: S7 (base CP3), V52 (quadric Q3 = SO(5)/SO(2)xSO(3)), Q111 (CP1^3), M111 (CP2 x CP1),
N010 (flag SU(3)/T^2 with its Kahler-Einstein metric).

Method.  Every space is a homogeneous G/H.  The Levi-Civita curvature of a G-invariant metric on m (g = h + m,
Ad(H)-invariant) is computed by the Nomizu map (Kobayashi-Nomizu II, ch. X):
    Lambda(X)Y = [X,Y]_m/2 + U(X,Y),  2<U(X,Y),Z> = <[Z,X]_m,Y> + <X,[Z,Y]_m>,
    R(X,Y) = [Lambda(X),Lambda(Y)] - Lambda([X,Y]_m) - ad([X,Y]_h)|_m,
R_abcd = <R(e_c,e_d)e_b, e_a> in an orthonormal frame (R_abab > 0 on a sphere; the project convention).
(A) the Kahler-Einstein base G/K at Ric = 8 (unit Sasaki-Einstein X7), its Kahler structure (nabla J = 0), the
Bochner tensor B = R_K - R_CP3 (R_CP3 the constant-holomorphic-curvature tensor with Ric = 8, geometry.py), and
Chern-Weil numbers (chi from the Pfaffian gives Vol(K); c1^3 and c1 c2 = 24 are then integer tests);
(B) X7 = G/H itself with the metric a on the Reeb generator, the base metric on m6; a is fixed by
K(X, xi) = 1, and Ric = 6 g and R(X,Y)xi = eta(Y)X - eta(X)Y (Sasakian) are tested; W7 = R - I equals B
exactly (horizontal, no Reeb components);
(C) the base curvature fed to geometry.uplift (AdS4 x X7, F = 0, W4 = 0): the internal Weyl tensor at radius 2
equals B/4, the product formula eq:W2-FRdensity gives a_0, and with --slow the whole action
(evaluate.py, all classes, weights.txt) is evaluated at the point mod a prime and must equal a_0.
a_0 = 31104 - 54|B|^2 - (9/2) L3(B) + t8t8B^4/256 (eq:W2-a0SE), a_2 = 3456 + 3|B|^2,
nu = Vol(X7)/Vol(S7) = I c1^3/256 (I the Fano index of the base), b_1 = nu (1 + |B|^2/1152),
local Airy constant (1/2)(2 b_2 + pi b_0)_local = nu a_0 / 82944 (eq:W2-bSE).
(D) the M2-brane charge shift.  On a Calabi-Yau filling Y (holonomy SU(4)) X8 = -e/24 pointwise, so
-int_Y X8 = (chi(Y) - chi_bnd)/24 with chi_bnd the Chern-Gauss-Bonnet boundary term of the conical end, a local
integral over X7 (chi_bnd_density; = 1/k on S7/Z_k as in Bergman-Hirano 0902.1743).  Fillings: C^4, T*S^4
(V52, smoothing), Tot(O(-1,-1)^2 -> P1xP1) (Q111), Tot(K_{CP2xCP1}) (M111), T*CP2 (N010).  Their equivariant
Chern numbers (fixed zero section, Reeb charge of the (4,0)-form 2) give chi(Y), nu = c0/16 and the geometric Airy
constant B_X = (c2 - 2c3 + chi)/24 of 2603.19159 eq. (Bgeometry); for V52 the target is 2609.31829 eq. (V52CB).
The claim: local + (chi(Y) - chi_bnd)/24 = B_X.  Flux quantization on T*CP2 (p1/2 odd) is not included.
Cost: fast part 4 min, 0.1 GB; --slow adds 13-26 s per space (1.7 GB peak) for the whole action at one prime.
"""
import argparse, itertools, resource, sys, time
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'flux'))
import weyl96                                       # noqa: E402  (t8t8 from the action file, trace formula)
from geometry import zeros, bochner_basis, cp3_curvature, Config, uplift, nullspace  # noqa: E402

NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def ein(spec, *ops):
    return np.einsum(spec, *ops, optimize=('greedy', 2 ** 22))[()]


# ---------------------------------------------------------------- matrices of the Lie algebras
def unit(n, i, j):
    M = zeros(n, n)
    M[i, j] = Q(1)
    return M


def realify(A, B):
    """A + iB (n x n) -> the real 2n x 2n matrix [[A, -B], [B, A]] (brackets preserved)."""
    n = A.shape[0]
    M = zeros(2 * n, 2 * n)
    M[:n, :n], M[:n, n:], M[n:, :n], M[n:, n:] = A, -B, B, A
    return M


def su_X(n, i, j):        # E_ij - E_ji
    return realify(unit(n, i, j) - unit(n, j, i), zeros(n, n))


def su_Y(n, i, j):        # i (E_ij + E_ji)
    return realify(zeros(n, n), unit(n, i, j) + unit(n, j, i))


def su_H(h):              # i diag(h)
    n = len(h)
    D = zeros(n, n)
    for k, x in enumerate(h):
        D[k, k] = Q(x)
    return realify(zeros(n, n), D)


def so_E(n, i, j):
    return unit(n, i, j) - unit(n, j, i)


def blockdiag(*Ms):
    n = sum(M.shape[0] for M in Ms)
    out = zeros(n, n)
    k = 0
    for M in Ms:
        m = M.shape[0]
        out[k:k + m, k:k + m] = M
        k += m
    return out


def inner(A, B):          # -tr(AB): positive definite on a compact Lie algebra
    return -ein('ij,ji->', A, B)


def solve(A, b):
    """Exact solution of A x = b (A square, invertible)."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        M[c] = [x / piv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] for i in range(n)]


def structure(basis):
    """C[i, j, k]: [e_i, e_j] = sum_k C[i,j,k] e_k; asserts closure."""
    n = len(basis)
    G = [[inner(a, b) for b in basis] for a in basis]
    C = zeros(n, n, n)
    for i, j in itertools.combinations(range(n), 2):
        M = basis[i] @ basis[j] - basis[j] @ basis[i]
        c = solve(G, [inner(M, e) for e in basis])
        assert not np.any(sum((ck * e for ck, e in zip(c, basis)), zeros(*M.shape)) != M), 'not closed'
        C[i, j, :] = c
        C[j, i, :] = [-x for x in c]
    return C


# ---------------------------------------------------------------- the Nomizu curvature
def nomizu(C, hidx, midx, d):
    """Curvature R_abcd (orthonormal frame e_a / sqrt(d_a)) of the metric diag(d) on m; also Lambda."""
    n = len(midx)
    Cm = C[np.ix_(midx, midx, midx)]
    Ch = C[np.ix_(midx, midx, hidx)]
    assert not np.any(C[np.ix_(hidx, midx, hidx)] != 0), '[h, m] not in m'
    ad = [C[hidx[l]][np.ix_(midx, midx)].T for l in range(len(hidx))]      # ad(h_l)[k, b]
    d = [Q(x) for x in d]
    for A in ad:     # Ad(H)-invariance of the metric
        assert all(d[k] * A[k, b] + d[b] * A[b, k] == 0 for k in range(n) for b in range(n)), 'metric not H-inv'
    U = zeros(n, n, n)
    for a, b, c in itertools.product(range(n), repeat=3):
        U[a, b, c] = (Cm[c, a, b] * d[b] + d[a] * Cm[c, b, a]) / (2 * d[c])
    Lam = [np.array([[Cm[a, b, k] / 2 + U[a, b, k] for b in range(n)] for k in range(n)], dtype=object)
           for a in range(n)]
    for L in Lam:    # metric connection
        assert all(d[k] * L[k, b] + d[b] * L[b, k] == 0 for k in range(n) for b in range(n))
    Rup = zeros(n, n, n, n)
    for c, e in itertools.product(range(n), repeat=2):
        M = Lam[c] @ Lam[e] - Lam[e] @ Lam[c]
        M = M - sum((Cm[c, e, k] * Lam[k] for k in range(n)), zeros(n, n))
        M = M - sum((Ch[c, e, l] * ad[l] for l in range(len(hidx))), zeros(n, n))
        Rup[:, :, c, e] = M
    R = zeros(n, n, n, n)
    for idx in itertools.product(range(n), repeat=4):
        v = d[idx[0]] * Rup[idx]
        if v:
            R[idx] = v * qsqrt(1 / (d[idx[0]] * d[idx[1]] * d[idx[2]] * d[idx[3]]))
    return R, Lam, d


def qsqrt(x):
    x = Q(x)
    a, b = isqrt(x.numerator), isqrt(x.denominator)
    assert x >= 0 and a * a == x.numerator and b * b == x.denominator, ('not a rational square', x)
    return Q(a, b)


def identity(n):
    I = zeros(n, n, n, n)
    for a, b in itertools.permutations(range(n), 2):
        I[a, b, a, b] += 1
        I[a, b, b, a] -= 1
    return I


def ricci(R):
    return ein('abad->bd', R)


def algebraic(R):
    return (not np.any(R + R.transpose(1, 0, 2, 3) != 0) and not np.any(R - R.transpose(2, 3, 0, 1) != 0)
            and not np.any(R + R.transpose(0, 2, 3, 1) + R.transpose(0, 3, 1, 2) != 0))


# ---------------------------------------------------------------- the spaces
def space(name):
    """g basis, h (indices), Reeb t (index), m6 (indices, in J-pairs (X, Y) with J X = Y), weight pattern and
    blocks of m6 for the Einstein normalization of the base, Fano index I and Euler number chi of the base."""
    if name == 'S7':          # SU(4)/SU(3); base CP3 = SU(4)/S(U(3) x U(1))
        n = 4
        h = [su_H([1, -1, 0, 0]), su_H([1, 1, -2, 0])] + [f(n, i, j) for i, j in itertools.combinations(range(3), 2)
                                                          for f in (su_X, su_Y)]
        t = [su_H([1, 1, 1, -3])]
        m6 = [f(n, i, 3) for i in range(3) for f in (su_X, su_Y)]
        return dict(basis=h + t + m6, nh=len(h), w=[1] * 6, blocks=[range(6)], I=4, chi=4, c13=64, base='CP3')
    if name == 'V52':         # SO(5)/SO(3); base Q3 = SO(5)/SO(2) x SO(3)
        n = 5
        h = [so_E(n, i, j) for i, j in itertools.combinations(range(2, 5), 2)]
        t = [so_E(n, 0, 1)]
        m6 = [so_E(n, a, j) for j in range(2, 5) for a in (0, 1)]
        return dict(basis=h + t + m6, nh=len(h), w=[1] * 6, blocks=[range(6)], I=3, chi=4, c13=54, base='Q3')
    if name == 'Q111':        # SU(2)^3/U(1)^2; base CP1^3
        z = zeros(4, 4)
        emb = lambda k, M: blockdiag(*[M if i == k else z for i in range(3)])
        T = [emb(k, su_H([1, -1])) for k in range(3)]
        h = [T[0] - T[1], T[1] - T[2]]
        t = [T[0] + T[1] + T[2]]
        m6 = [emb(k, f(2, 0, 1)) for k in range(3) for f in (su_X, su_Y)]
        return dict(basis=h + t + m6, nh=2, w=[1] * 6, blocks=[range(0, 2), range(2, 4), range(4, 6)], I=2, chi=8,
                    c13=48, base='CP1^3')
    if name == 'M111':        # SU(3) x SU(2) / SU(2) x U(1); base CP2 x CP1
        z3, z2 = zeros(6, 6), zeros(4, 4)
        A = lambda M: blockdiag(M, z2)
        Bm = lambda M: blockdiag(z3, M)
        Y, T3 = A(su_H([1, 1, -2])), Bm(su_H([1, -1]))
        h = [A(su_H([1, -1, 0])), A(su_X(3, 0, 1)), A(su_Y(3, 0, 1)), Y - 3 * T3]
        t = [T3]
        m6 = [A(f(3, i, 2)) for i in range(2) for f in (su_X, su_Y)] + [Bm(f(2, 0, 1)) for f in (su_X, su_Y)]
        return dict(basis=h + t + m6, nh=4, w=[1] * 6, blocks=[range(0, 4), range(4, 6)], I=1, chi=6, c13=54,
                    base='CP2xCP1')
    if name == 'N010':        # SU(3)/U(1)_{1,-2,1}; base the flag SU(3)/T^2, Kahler-Einstein weights (1,1,2)
        n = 3
        h = [su_H([1, -2, 1])]
        t = [su_H([1, 0, -1])]
        m6 = [f(n, i, j) for i, j in ((0, 1), (1, 2), (0, 2)) for f in (su_X, su_Y)]
        return dict(basis=h + t + m6, nh=1, w=[1, 1, 1, 1, 2, 2], blocks=[range(6)], I=2, chi=6, c13=48,
                    base='flag')
    raise KeyError(name)


def Jmatrix():
    """J e_X = e_Y, J e_Y = -e_X on the pairs (0,1), (2,3), (4,5); J[k, b] = component k of J e_b."""
    J = zeros(6, 6)
    for p in range(3):
        J[2 * p + 1, 2 * p], J[2 * p, 2 * p + 1] = Q(1), Q(-1)
    return J


# ---------------------------------------------------------------- invariants
def sq(W):
    return ein('abcd,abcd->', W, W)


def L3(W):
    return 4 * ein('abcd,abef,cdef->', W, W, W) - 8 * ein('abcd,aecf,bedf->', W, W, W)


def eps3():
    """eps3[P, Q, S] over increasing pairs of range(6): sign of the permutation (P Q S) when disjoint."""
    P = list(itertools.combinations(range(6), 2))
    e = zeros(15, 15, 15)
    for i, j, k in itertools.product(range(15), repeat=3):
        s = P[i] + P[j] + P[k]
        if len(set(s)) == 6:
            e[i, j, k] = Q(weyl96.perm_sign(s))
    return e, P


def two_form(A, P):
    return np.array([A[a, b] for a, b in P], dtype=object)


def chern_weil(R, J):
    """Pfaffian density, c1^3 and c1 c2 (integers, through Vol = 8 pi^3 chi / Pf) of a 6d Kahler curvature."""
    E3, P = eps3()
    Rm = np.array([[R[a, b, c, d] for (c, d) in P] for (a, b) in P], dtype=object)
    pf = ein('PQS,ABC,PA,QB,SC->', E3, E3, Rm, Rm, Rm) / 6
    w3 = lambda x, y, z: ein('PQS,P,Q,S->', E3, x, y, z)
    tau = two_form(ein('ab,bacd->cd', J, R), P)
    trO2 = sum(w3(tau, two_form(R[a, b], P), two_form(R[b, a], P)) for a in range(6) for b in range(6))
    return pf, w3(tau, tau, tau), trO2


# ---------------------------------------------------------------- the boundary Euler term of the cone
def chi_bnd_density(W7):
    """(1/48) int_0^1 P(1 - x^2) dx, P(u) = sum_a Pf_6((W + u I)|_{a deleted}): the Chern-Gauss-Bonnet boundary term
    of the cone over a unit Einstein X7 (Ric = 6, Weyl W), per unit nu.  Derivation: on [0,1] x X7 with
    dr^2 + f^2 g_X, f(0) = 1, f'(0) = 0 (totally geodesic end, no boundary term), f(1) = f'(1) = 1 (conical end),
    0 = chi = int e + chi_bnd, and int e = -(Vol/(2 pi)^4) int_0^1 P(1 - f'^2) f'' dr.  Normalized by S7: 1."""
    E3, P = eps3()
    I7 = identity(7)

    def pf6(T):
        Rm = np.array([[T[a, b, c, d] for (c, d) in P] for (a, b) in P], dtype=object)
        return ein('PQS,ABC,PA,QB,SC->', E3, E3, Rm, Rm, Rm) / 6
    vals = []
    for u in range(4):
        T = W7 + u * I7
        vals.append(sum(pf6(T[np.ix_(*[[i for i in range(7) if i != a]] * 4)]) for a in range(7)))
    coef = solve([[Q(u) ** k for k in range(4)] for u in range(4)], vals)      # P(u) = sum_k coef_k u^k
    return sum(c * w for c, w in zip(coef, [Q(1), Q(2, 3), Q(8, 15), Q(16, 35)])) / 48, coef


# ---------------------------------------------------------------- equivariant fillings (fixed zero section)
class Ring:
    """Q[lam, x_1..x_g]/(x_i^{n_i}) with lam a formal degree-one parameter; int = coefficient of prod x_i^{n_i - 1}."""

    def __init__(self, orders):
        self.n = orders

    def mul(self, A, B):
        out = {}
        for (k1, e1), v1 in A.items():
            for (k2, e2), v2 in B.items():
                e = tuple(a + b for a, b in zip(e1, e2))
                if all(x < m for x, m in zip(e, self.n)):
                    out[(k1 + k2, e)] = out.get((k1 + k2, e), 0) + v1 * v2
        return {k: v for k, v in out.items() if v}

    def one(self):
        return {(0, (0,) * len(self.n)): Q(1)}

    def lin(self, lam=0, *xs):   # lam * lambda + sum xs_i x_i
        out = {(1, (0,) * len(self.n)): Q(lam)} if lam else {}
        for i, c in enumerate(xs):
            if c:
                e = [0] * len(self.n)
                e[i] = 1
                out[(0, tuple(e))] = Q(c)
        return out

    def add(self, *As):
        out = {}
        for A in As:
            for k, v in A.items():
                out[k] = out.get(k, 0) + v
        return {k: v for k, v in out.items() if v}

    def power(self, A, m):
        out = self.one()
        for _ in range(m):
            out = self.mul(out, A)
        return out

    def grade(self, A, p):       # the part of total degree p, then lambda -> 1
        out = {}
        for (k, e), v in A.items():
            if k + sum(e) == p:
                out[(0, e)] = out.get((0, e), 0) + v
        return out

    def at1(self, A):            # lambda -> 1
        out = {}
        for (k, e), v in A.items():
            out[(0, e)] = out.get((0, e), 0) + v
        return {k: v for k, v in out.items() if v}

    def inverse(self, A):
        a0 = A.get((0, (0,) * len(self.n)), 0)
        assert a0 != 0
        N = self.add(A, {(0, (0,) * len(self.n)): -a0})
        N = {k: v / a0 for k, v in N.items()}
        out, term = self.one(), self.one()
        for _ in range(sum(self.n)):
            term = self.mul(term, {k: -v for k, v in N.items()})
            out = self.add(out, term)
        return {k: v / a0 for k, v in out.items()}

    def integral(self, A):
        return A.get((0, tuple(m - 1 for m in self.n)), Q(0))


def filling(name):
    """Equivariant Chern numbers c_p(eps) = int_Y c_p^T(TY) of a Calabi-Yau filling Y of the cone C(X7), with the Reeb
    vector normalized so that the holomorphic (4,0)-form has charge 2, by localization on the fixed zero section B
    of Y = Tot(E -> B): int_Y c_p^T = int_B [c(TB) c^T(E)]_p / e^T(E).  Returns (c0, c2, c3, c4) and the filling."""
    if name == 'S7':             # Y = C^4, weights 1/2
        w = [Q(1, 2)] * 4
        e = lambda k: sum(np.prod(c) for c in itertools.combinations(w, k))
        return (1 / e(4), e(2) / e(4), e(3) / e(4), Q(1)), 'C^4'
    if name == 'M111':           # Y = Tot(K_B), B = CP2 x CP1 (x = H, y = h), fibre weight 2
        R = Ring([3, 2])
        cTB = R.mul(R.power(R.add(R.one(), R.lin(0, 1, 0)), 3), R.power(R.add(R.one(), R.lin(0, 0, 1)), 2))
        eE = R.lin(2, -3, -2)
        cE = R.add(R.one(), eE)
        Y = 'Tot(K_{CP2xCP1})'
    elif name == 'Q111':         # small resolution Y = Tot(O(-1,-1)^2 -> P1 x P1), fibre weights 1, 1
        R = Ring([2, 2])
        cTB = R.mul(R.power(R.add(R.one(), R.lin(0, 1, 0)), 2), R.power(R.add(R.one(), R.lin(0, 0, 1)), 2))
        L = R.lin(1, -1, -1)
        eE = R.mul(L, L)
        cE = R.power(R.add(R.one(), L), 2)
        Y = 'Tot(O(-1,-1)^2 -> P1xP1)'
    elif name == 'N010':         # Y = T*CP2 (O_min(sl3) resolved), fibre T*B x weight 1: roots 1 - x_i
        R = Ring([3])
        cTB = R.power(R.add(R.one(), R.lin(0, 1)), 3)
        # (1 + lam - x1)(1 + lam - x2) with x1 + x2 = 3H, x1 x2 = 3H^2
        s, q = R.lin(0, 3), R.mul(R.lin(0, 3), R.lin(0, 1))
        lam = R.lin(1)
        eE = R.add(R.mul(lam, lam), {k: -v for k, v in R.mul(lam, s).items()}, q)
        cE = R.add(R.one(), R.lin(2), {k: -v for k, v in s.items()}, eE)
        Y = 'T*CP2'
    else:
        return None, None
    tot = R.mul(cTB, cE)
    inv = R.inverse(R.at1(eE))
    cs = [R.integral(R.mul(R.grade(tot, p), inv)) for p in (0, 2, 3, 4)]
    return tuple(cs), Y


# ---------------------------------------------------------------- the computation for one space
def run_space(name, slow_prime=None):
    s = space(name)
    basis, nh = s['basis'], s['nh']
    C = structure(basis)
    hidx = list(range(nh))
    tidx = nh
    m6 = list(range(nh + 1, nh + 7))
    J = Jmatrix()
    print('--- %s (base %s): dim g = %d' % (name, s['base'], len(basis)), flush=True)
    # (A) the base: K = H + Reeb generator
    w = [Q(x) for x in s['w']]
    R6, _, _ = nomizu(C, hidx + [tidx], m6, w)
    ric = ricci(R6)
    kappa = {}
    for bl in s['blocks']:
        vals = {ric[i, i] for i in bl}
        assert len(vals) == 1, vals
        kappa[tuple(bl)] = vals.pop()
    for bl, k in kappa.items():
        for i in bl:
            w[i] = w[i] * k / 8
    RK, Lam6, d6 = nomizu(C, hidx + [tidx], m6, w)
    I6 = identity(6)
    claim('%s base: algebraic curvature, Ric = 8' % name,
          algebraic(RK) and not np.any(ricci(RK) - 8 * np.eye(6, dtype=object) != 0), 'weights %s' % w)
    # nabla J = 0: J commutes with Lambda(X) for every X (J written in the coordinate basis, which is J-adapted
    # because the metric is constant on each J-pair)
    kahler = all(not np.any(L @ J - J @ L != 0) for L in Lam6)
    adK = [C[l][np.ix_(m6, m6)].T for l in hidx + [tidx]]
    kahler = kahler and all(not np.any(A @ J - J @ A != 0) for A in adK)
    claim('%s base: Kahler (J Ad(K)-invariant, nabla J = 0) for J X = Y on each pair' % name, kahler)
    B = RK - cp3_curvature()
    # B lies in the span of the 27 Bochner tensors of geometry.py (built with J6 = -J; the span is quadratic in J)
    Bb = bochner_basis()
    Pq = list(itertools.combinations(range(6), 2))
    idx = [(a, b, c, e) for (a, b) in Pq for (c, e) in Pq]
    A = [[bb[k] for bb in Bb] for k in idx]
    ATA = [[sum(A[r][i] * A[r][j] for r in range(len(A))) for j in range(27)] for i in range(27)]
    ATb = [sum(A[r][i] * B[idx[r]] for r in range(len(A))) for i in range(27)]
    coef = solve(ATA, ATb)
    recon = sum((c * b for c, b in zip(coef, Bb)), zeros(6, 6, 6, 6))
    claim('%s: B = R_K - R_CP3 is a Bochner tensor (in the span of the 27)' % name, not np.any(recon != B))
    B2, l3, tB = sq(B), L3(B), weyl96.from_file(B)
    tB2 = weyl96.from_traces(B)
    claim('%s: t8t8B^4 action file = trace formula' % name, tB == tB2, '%s' % tB)
    pf, c13w, trO2 = chern_weil(RK, J)
    chi = s['chi']
    c13 = c13w * chi / (8 * pf)
    sgn = 1 if c13 > 0 else -1
    c13 *= sgn
    c1c2 = sgn * (trO2 / 2 + c13w / 4) * chi / (4 * pf)
    claim('%s base: c1^3 = %s from chi = %d and Chern-Weil' % (name, s['c13'], chi), c13 == s['c13'], 'got %s' % c13)
    claim('%s base: c1 c2 = 24 (Todd genus 1)' % name, c1c2 == 24, 'got %s' % c1c2)
    volK = 8 * chi / pf                       # Vol(base) / pi^3
    # (B) X7 = G/H: the Reeb generator with weight a, fixed by K(X, xi) = 1
    d7 = [Q(1)] + list(d6)
    R7, _, _ = nomizu(C, hidx, [tidx] + m6, d7)
    kx = R7[1, 0, 1, 0]
    d7[0] = 1 / kx
    R7, _, _ = nomizu(C, hidx, [tidx] + m6, d7)
    I7 = identity(7)
    sas = all(R7[a, 0, c, e] == int(e == 0 and a == c) - int(c == 0 and a == e)
              for a, c, e in itertools.product(range(7), repeat=3))
    claim('%s: X7 Einstein Ric = 6 and Sasakian R(X,Y)xi = eta(Y)X - eta(X)Y' % name,
          algebraic(R7) and not np.any(ricci(R7) - 6 * np.eye(7, dtype=object) != 0) and sas,
          'Reeb weight %s' % d7[0])
    W7 = R7 - I7
    claim('%s: Weyl tensor of X7 = B (horizontal), no Reeb components' % name,
          not np.any(W7[1:, 1:, 1:, 1:] != B) and not np.any(W7[0] != 0))
    # (C) the uplift: internal Weyl tensor at radius 2 equals B/4; Freund-Rubin constant
    R11, G11, DG11, _ = uplift(Config(zeros(4, 4, 4, 4), zeros(4, 4), zeros(4, 4, 4), RK, 1, 1, -1, 1))
    Wi = R11[4:, 4:, 4:, 4:] - identity(7) / 4
    claim('%s: uplift internal Weyl = B/4' % name,
          not np.any(Wi[:6, :6, :6, :6] - B / 4 != 0) and not np.any(Wi[6] != 0))
    a0_fr = 31104 + weyl96.from_file(Wi) - 864 * sq(Wi) - 288 * L3(Wi)
    a0 = 31104 - 54 * B2 - Q(9, 2) * l3 + tB / 256
    claim('%s: a_0 from eq:W2-a0SE = Freund-Rubin formula on the uplift' % name, a0 == a0_fr, 'a_0 = %s' % a0)
    nu = Q(s['I'] * s['c13'], 256)
    claim('%s: nu = I c1^3/256 = Vol(X7)/Vol(S7) with Vol(base) from chi' % name,
          nu == Q(3, 2) * s['I'] * volK,
          'nu = %s' % nu)
    out = dict(name=name, nu=nu, B2=B2, L3=l3, T=tB, a0=a0, a2=3456 + 3 * B2, b1=nu * (1 + B2 / 1152),
               local=nu * a0 / 82944, volK=volK, c1c2=c1c2, c13=c13)
    # the boundary Euler term of the cone and the M2-brane charge shift (chi(Y) - chi_bnd)/24
    cb, Pc = chi_bnd_density(W7)
    chib = nu * cb
    claim('%s: chi_bnd/nu = 1 + |B|^2/192 + L3(B)/2304 (P(u) = L3/48 + 3|B|^2 u/8 + 105 u^3)' % name,
          cb == 1 + B2 / 192 + l3 / 2304 and Pc == [l3 / 48, Q(3, 8) * B2, 0, 105], 'chi_bnd = %s' % chib)
    cs, Y = filling(name)
    if name == 'V52':
        # no crepant resolution; the smoothing T*S^4 (Stenzel) is an AC Calabi-Yau filling with chi = 2; target: the
        # Airy constant of 2609.31829 eq. (V52CB) at m1 = m2 = 0, Q = b + 1/b = 2 (agrees with 2405.00845 at N_f = 1)
        Qb = Q(2)
        chiY, BX, Y = 2, (-5 * Qb ** 4 + 36 * Qb ** 2) / (12 * Qb ** 4), 'T*S^4 (smoothing)'
    else:
        c0, c2, c3, c4 = cs
        chiY, BX = c4, (c2 - 2 * c3 + c4) / 24
        claim('%s: filling %s: chi = %s, nu = c0/16 (Reeb normalization)' % (name, Y, c4), c0 / 16 == nu,
              'c0, c2, c3 = %s, %s, %s' % (c0, c2, c3))
    dN = (chiY - chib) / 24
    Bcal = out['local'] + dN
    claim('%s: Airy constant local + (chi(Y) - chi_bnd)/24 = chi(Y)/24 + nu (1/3 - |B|^2/1152 - L3/13824)' % name,
          Bcal == Q(chiY, 24) + nu * (Q(1, 3) - B2 / 1152 - l3 / 13824), 'B = %s' % Bcal)
    claim('%s: Airy constant equals the geometric/field-theory value %s' % (name, BX), Bcal == BX)
    if B2:
        pert = nu * (a0 - B2) / 82944 + dN
        claim('%s: control: -55|B|^2 in a_0 breaks the agreement' % name, pert != BX)
    out.update(chib=chib, chiY=chiY, Y=Y, dN=dN, B=Bcal, BX=BX)
    if slow_prime:
        import evaluate as ev
        t0 = time.time()
        Fp = ev.Field(slow_prime)
        vals = ev.evaluate(R11, G11, DG11, Fp)
        tot = ev.total(vals, Fp)
        claim('%s: whole action at the point (mod %d) = a_0' % (name, slow_prime), tot == Fp.fr(a0),
              '%.0f s, maxrss %.0f MB' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
        claim('%s: control a_0 + 1 differs from the whole action' % name, tot != Fp.fr(a0 + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spaces', default='S7,V52,Q111,M111,N010')
    ap.add_argument('--slow', action='store_true')
    ap.add_argument('--prime', type=int, default=699961)
    a = ap.parse_args()
    t0 = time.time()
    res = [run_space(nm, a.prime if a.slow else None) for nm in a.spaces.split(',')]
    for r in res:
        if r['name'] == 'S7':
            claim('S7 control: B = 0, a_0 = 31104, local constant 3/8, b_1 = 1',
                  r['B2'] == 0 and r['a0'] == 31104 and r['local'] == Q(3, 8) and r['b1'] == 1)
    # Chen-Ogiue: |B|^2 Vol(base) proportional to c1 c2 - (3/8) c1^3, the same constant on every base
    ratios = {r['B2'] * r['volK'] / (r['c1c2'] - Q(3, 8) * r['c13']) for r in res if r['c1c2'] != Q(3, 8) * r['c13']}
    zero = all(r['B2'] == 0 for r in res if r['c1c2'] == Q(3, 8) * r['c13'])
    claim('Chen-Ogiue: |B|^2 Vol(base)/pi^3 = k (c1c2 - 3c1^3/8) with one k', len(ratios) <= 1 and zero,
          'k = %s' % ratios)
    rng = __import__('random').Random(20261214)
    Bb = bochner_basis()
    Brand = sum((Q(rng.randint(-5, 5), rng.randint(1, 3)) * b for b in Bb), zeros(6, 6, 6, 6))
    Wrand = weyl96.random_weyl(6, 7)
    claim('t8t8 B^4 = 0 for a random Bochner tensor (t8 vanishes on su(3)); control: generic 6d Weyl tensor nonzero',
          weyl96.from_file(Brand) == 0 and sq(Brand) != 0 and weyl96.from_file(Wrand) != 0)
    # control: a perturbed coefficient of eq:W2-a0SE no longer gives the S7 value or the uplift value
    r1 = next((r for r in res if r['B2'] != 0), None)
    if r1:
        pert = 31104 - 55 * r1['B2'] - Q(9, 2) * r1['L3'] + r1['T'] / 256
        claim('control: -55|B|^2 in place of -54|B|^2 changes a_0 on %s' % r1['name'], pert != r1['a0'])
    fmt = '%-5s %-7s %-7s %-9s %-7s %-6s %-6s %-9s %-10s %-8s %-6s %-10s %-6s'
    print('\n' + fmt % ('X7', 'nu', '|B|^2', 'L3(B)', 't8t8', 'a_0', 'a_2', 'b_1', 'local', 'chi_bnd', 'chi(Y)',
                        'dN', 'B'))
    for r in res:
        print(fmt % tuple(str(r[k]) for k in ('name', 'nu', 'B2', 'L3', 'T', 'a0', 'a2', 'b1', 'local', 'chib', 'chiY',
                                              'dN', 'B')))
    print('%d passed, %d failed (%.0f s, maxrss %.0f MB)' % (NPASS, NFAIL, time.time() - t0,
                                                             resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
    sys.exit(NFAIL != 0)


if __name__ == '__main__':
    main()
