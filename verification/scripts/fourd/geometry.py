"""geometry.py -- the uplift of a 4d Einstein-Maxwell configuration to AdS4 x X7 at one point, exactly.

Eleven-dimensional metric and flux (units L = 1, Lorentzian, mostly plus; Gauntlett-Varela / BGvM ansatz)
    ds^2 = g4 + 4 g_KE + eta^2,   eta = dy + 2 sigma + sA * A/2,   d sigma = 2 J,
    G    = sG * 3 vol4 + sT * 2 J ^ *4 F,
with the 4d fields solving R_mn = -3 g_mn + (F_mr F_n^r - g_mn F^2/4)/2, d*F = 0, dF = 0
(the field equations of R + 6 - F^2/4).  The signs sG, sT, sA are scanned and fixed by the
eleven-dimensional field equations (check_eom).

Coordinates X = (x^0..x^3, z^1..z^6, y); at X = 0 the jets are
    g4  = eta4 - (1/3) R4_{m a n b} x^a x^b                 (Riemann normal coordinates)
    gKE = delta - (1/3) RK_{a c b d} z^c z^d,  RK = R_CP3 + B (B a Bochner tensor; B = 0 for S^7/Z_k)
    A_m = x^n F_{nm}/2 + x^n x^r T_{rnm}/3,  T_{rnm} = nabla_r F_{nm}   (radial gauge)
    sigma_a = z^b J_{ba}
and everything is exact (fractions.Fraction, numpy object arrays).  Output: Riemann tensor, G and
nabla G in the orthonormal frame (e = diag(1,1,1,1,2,...,2,1) at X = 0), all indices down,
our curvature convention R^l_{m s n} = d_s Gamma^l_{mn} - ...
"""
from fractions import Fraction as Q
import itertools
import numpy as np

D = 11
X4 = range(4)
XK = range(4, 10)
YI = 10
ETA4 = [-1, 1, 1, 1]
SCALE = [1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1]          # orthonormal frame e^a = SCALE[a] dX^a at X = 0
G0 = [-1, 1, 1, 1, 4, 4, 4, 4, 4, 4, 1]           # metric at X = 0


def zeros(*shape):
    a = np.empty(shape, dtype=object)
    a.fill(Q(0))
    return a


def perm_sign(t):
    s = 1
    t = list(t)
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            if t[i] > t[j]:
                s = -s
            elif t[i] == t[j]:
                return 0
    return s


# ---------------------------------------------------------------- exact linear algebra
def nullspace(rows, n):
    """Basis of the rational null space of the list of rows (dicts col->Fraction or lists), n columns."""
    M = []
    for r in rows:
        if isinstance(r, dict):
            v = [Q(0)] * n
            for k, x in r.items():
                v[k] += x
        else:
            v = [Q(x) for x in r]
        M.append(v)
    piv = []
    r = 0
    for c in range(n):
        k = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if k is None:
            continue
        M[r], M[k] = M[k], M[r]
        inv = 1 / M[r][c]
        M[r] = [x * inv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        v = [Q(0)] * n
        v[f] = Q(1)
        for i, c in enumerate(piv):
            v[c] = -M[i][f]
        basis.append(v)
    return basis


# ---------------------------------------------------------------- algebraic curvature tensors
def pairs(n):
    return list(itertools.combinations(range(n), 2))


def curvature_from_pairs(vec, n):
    P = pairs(n)
    idx = {p: i for i, p in enumerate(P)}
    R = zeros(n, n, n, n)
    k = 0
    M = {}
    for i in range(len(P)):
        for j in range(i, len(P)):
            M[i, j] = M[j, i] = vec[k]
            k += 1
    for (a, b), i in idx.items():
        for (c, d), j in idx.items():
            v = M[i, j]
            R[a, b, c, d] = v
            R[b, a, c, d] = -v
            R[a, b, d, c] = -v
            R[b, a, d, c] = v
    return R


def curvature_space(n, metric, extra=lambda F, add: []):
    """Rational basis of algebraic curvature tensors (pair-symmetric, Bianchi) with zero Ricci tensor
    for the diagonal metric, subject to the further linear constraints extra(R) (list of linear forms)."""
    P = pairs(n)
    nv = len(P) * (len(P) + 1) // 2
    # symbolic: build R as linear forms in the unknowns
    forms = {}
    k = 0
    for i in range(len(P)):
        for j in range(i, len(P)):
            for (x, y), sgn0 in (((P[i], P[j]), 1),) + ((((P[j], P[i]), 1),) if i != j else ()):
                (a, b), (c, d) = x, y
                for (p, q, r, s, sg) in ((a, b, c, d, 1), (b, a, c, d, -1), (a, b, d, c, -1), (b, a, d, c, 1)):
                    forms.setdefault((p, q, r, s), {})
                    forms[(p, q, r, s)][k] = forms[(p, q, r, s)].get(k, 0) + sg
            k += 1

    def F(a, b, c, d):
        return forms.get((a, b, c, d), {})

    def add(*terms):
        out = {}
        for coef, f in terms:
            for key, v in f.items():
                out[key] = out.get(key, 0) + coef * v
        return {key: Q(v) for key, v in out.items() if v}

    rows = []
    for a, b, c, d in itertools.combinations(range(n), 4):
        rows.append(add((1, F(a, b, c, d)), (1, F(a, c, d, b)), (1, F(a, d, b, c))))
    for b in range(n):
        for d in range(b, n):
            rows.append(add(*[(Q(1, metric[a]), F(a, b, a, d)) for a in range(n)]))
    rows += extra(F, add)
    rows = [r for r in rows if r]
    return nullspace(rows, nv), nv


def weyl_basis_4d():
    B, nv = curvature_space(4, ETA4)
    assert len(B) == 10
    return [curvature_from_pairs(v, 4) for v in B]


def J6():
    J = zeros(6, 6)
    for i in range(3):
        J[2 * i, 2 * i + 1] = Q(1)
        J[2 * i + 1, 2 * i] = Q(-1)
    return J


def bochner_basis():
    J = J6()

    def kahler(F, add):
        rows = []
        for a, b, c, d in itertools.product(range(6), repeat=4):
            if a >= b or c >= d:
                continue
            terms = [(-1, F(a, b, c, d))]
            for e in range(6):
                for f in range(6):
                    if J[e, a] != 0 and J[f, b] != 0:
                        terms.append((J[e, a] * J[f, b], F(e, f, c, d)))
            r = add(*terms)
            if r:
                rows.append(r)
        return rows

    B, nv = curvature_space(6, [1] * 6, kahler)
    assert len(B) == 27, len(B)
    return [curvature_from_pairs(v, 6) for v in B]


def cp3_curvature():
    """Fubini-Study curvature with Ric = 8 delta (base of the unit Sasaki-Einstein S^7)."""
    J = J6()
    R = zeros(6, 6, 6, 6)
    for a, b, c, d in itertools.product(range(6), repeat=4):
        R[a, b, c, d] = (Q(int(a == c and b == d)) - Q(int(a == d and b == c))
                         + J[a, c] * J[b, d] - J[a, d] * J[b, c] + 2 * J[a, b] * J[c, d])
    return R


def maxwell_jet_basis():
    """Basis of T_{r m n} = nabla_r F_{mn} (antisymmetric in mn) with dF = 0 and d*F = 0 at the point."""
    P = pairs(4)
    nv = 4 * 6

    def var(r, m, n):
        if m == n:
            return {}
        if m < n:
            return {r * 6 + P.index((m, n)): 1}
        return {r * 6 + P.index((n, m)): -1}

    def add(*ts):
        out = {}
        for c, f in ts:
            for k, v in f.items():
                out[k] = out.get(k, 0) + c * v
        return {k: Q(v) for k, v in out.items() if v}

    rows = []
    for r, m, n in itertools.combinations(range(4), 3):
        rows.append(add((1, var(r, m, n)), (1, var(m, n, r)), (1, var(n, r, m))))
    for n in range(4):
        rows.append(add(*[(ETA4[r], var(r, r, n)) for r in range(4)]))
    B = nullspace(rows, nv)
    assert len(B) == 16
    out = []
    for v in B:
        T = zeros(4, 4, 4)
        for r in range(4):
            for i, (m, n) in enumerate(P):
                T[r, m, n] = v[r * 6 + i]
                T[r, n, m] = -v[r * 6 + i]
        out.append(T)
    return out


# ---------------------------------------------------------------- 4d data
def eps4():
    e = zeros(4, 4, 4, 4)
    for p in itertools.permutations(range(4)):
        e[p] = Q(perm_sign(p))
    return e        # lower indices, e_{0123} = +1


def raise4(T):
    """Raise every index of a 4d tensor with eta4."""
    T = T.copy()
    for ax in range(T.ndim):
        sh = [1] * T.ndim
        sh[ax] = 4
        T = T * np.array(ETA4, dtype=object).reshape(sh)
    return T


def ricci4(F):
    """Ricci tensor required by the 4d Einstein equation of R + 6 - F^2/4."""
    Fu = raise4(F)
    F2 = sum(F[m, n] * Fu[m, n] for m in X4 for n in X4)
    Ric = zeros(4, 4)
    for m in X4:
        for n in X4:
            Ric[m, n] = (-3 * Q(int(m == n)) * ETA4[m]
                         + Q(1, 2) * (sum(F[m, r] * F[n, r] * ETA4[r] for r in X4) - Q(1, 4) * Q(int(m == n)) * ETA4[m] * F2))
    return Ric


def riemann4(W, F):
    """R = W + g-wedge-Schouten, with the Ricci tensor fixed by the field equations."""
    Ric = ricci4(F)
    Rs = sum(ETA4[m] * Ric[m, m] for m in X4)
    P = (Ric - Rs / 6 * np.diag([Q(x) for x in ETA4])) / 2
    g = np.diag([Q(x) for x in ETA4])
    R = W.copy()
    for a, b, c, d in itertools.product(X4, repeat=4):
        R[a, b, c, d] += g[a, c] * P[b, d] - g[a, d] * P[b, c] - g[b, c] * P[a, d] + g[b, d] * P[a, c]
    return R


def hodge4(F):
    e = eps4()
    Fu = raise4(F)
    out = zeros(4, 4)
    for m, n in itertools.product(X4, repeat=2):
        out[m, n] = Q(1, 2) * sum(e[m, n, r, s] * Fu[r, s] for r in X4 for s in X4)
    return out


# ---------------------------------------------------------------- the uplift
class Config:
    """4d data at the point: W (Weyl), F, T = nabla F; internal Kahler curvature RK; signs."""

    def __init__(self, W, F, T, RK, sG=1, sT=1, sA=1, sJ=1):
        self.W, self.F, self.T, self.RK = W, F, T, RK
        self.sG, self.sT, self.sA, self.sJ = sG, sT, sA, sJ


def jets(c):
    """Metric jets c0, c1, c2 (g = c0 + c1.X + c2.X.X) and G, dG in coordinates at X = 0."""
    R4 = riemann4(c.W, c.F)
    J = J6() * c.sJ
    c0 = np.diag([Q(x) for x in G0])
    c1 = zeros(D, D, D)
    c2 = zeros(D, D, D, D)
    for m, n, a, b in itertools.product(X4, repeat=4):
        c2[m, n, a, b] += -Q(1, 6) * (R4[m, a, n, b] + R4[m, b, n, a])
    for a, b, cc, d in itertools.product(range(6), repeat=4):
        v = -Q(4, 6) * (c.RK[a, cc, b, d] + c.RK[a, d, b, cc])
        if v:
            c2[4 + a, 4 + b, 4 + cc, 4 + d] += v
    # eta = dy + 2 sigma + sA A/2
    e0 = [Q(0)] * D
    e0[YI] = Q(1)
    e1 = zeros(D, D)
    e2 = zeros(D, D, D)
    for a, b in itertools.product(range(6), repeat=2):
        e1[4 + a, 4 + b] = 2 * J[b, a]
    for m, n in itertools.product(X4, repeat=2):
        e1[m, n] = Q(c.sA, 4) * c.F[n, m]
    for m, n, r in itertools.product(X4, repeat=3):
        e2[m, n, r] = Q(c.sA, 12) * (c.T[r, n, m] + c.T[n, r, m])
    for M, N, P in itertools.product(range(D), repeat=3):
        c1[M, N, P] += e0[M] * e1[N, P] + e1[M, P] * e0[N]
    for M, N, P, R in itertools.product(range(D), repeat=4):
        v = Q(1, 2) * (e1[M, P] * e1[N, R] + e1[M, R] * e1[N, P]) + e0[M] * e2[N, P, R] + e2[M, P, R] * e0[N]
        if v:
            c2[M, N, P, R] += v
    # flux
    e4 = eps4()
    sF = hodge4(c.F)
    G = zeros(D, D, D, D)
    dG = zeros(D, D, D, D, D)
    for p in itertools.permutations(range(4)):
        G[p] = c.sG * 3 * e4[p]
    sT_r = [hodge4(c.T[r]) for r in X4]
    for a, b in itertools.product(range(6), repeat=2):
        if J[a, b] == 0:
            continue
        for m, n in itertools.product(X4, repeat=2):
            idx = (4 + a, 4 + b, m, n)
            v = 2 * c.sT * J[a, b] * sF[m, n]
            dv = [2 * c.sT * J[a, b] * sT_r[r][m, n] for r in X4]
            for p in itertools.permutations(range(4)):
                s = perm_sign(p)
                q = tuple(idx[i] for i in p)
                G[q] = s * v
                for r in X4:
                    dG[(r,) + q] = s * dv[r]
    return c0, c1, c2, G, dG


def curvature(c0, c1, c2):
    """Christoffel symbols and Riemann tensor (all indices down) at X = 0 from the jets."""
    gi = np.array([1 / c0[i, i] for i in range(D)], dtype=object)
    # Gamma^L_{MN} = 1/2 g^{LL} (d_M g_{LN} + d_N g_{LM} - d_L g_{MN});  d_P g_{MN} = c1[M,N,P]
    low = zeros(D, D, D)
    for L, M, N in itertools.product(range(D), repeat=3):
        low[L, M, N] = c1[L, N, M] + c1[L, M, N] - c1[M, N, L]
    Gam = zeros(D, D, D)
    for L in range(D):
        Gam[L] = gi[L] * low[L] / 2
    # d_P Gamma^L_{MN}
    dGam = zeros(D, D, D, D)          # [L, M, N, P]
    for L, M, N, P in itertools.product(range(D), repeat=4):
        v = -gi[L] * sum(c1[L, K, P] * gi[K] * low[K, M, N] for K in range(D)) / 2
        v += gi[L] * (2 * c2[L, N, M, P] + 2 * c2[L, M, N, P] - 2 * c2[M, N, L, P]) / 2
        dGam[L, M, N, P] = v
    # R^L_{MSN} = d_S Gam^L_{MN} - d_N Gam^L_{MS} + Gam^L_{SK} Gam^K_{MN} - Gam^L_{NK} Gam^K_{MS}
    Rup = zeros(D, D, D, D)
    for L, M, S, N in itertools.product(range(D), repeat=4):
        Rup[L, M, S, N] = (dGam[L, M, N, S] - dGam[L, M, S, N]
                           + sum(Gam[L, S, K] * Gam[K, M, N] - Gam[L, N, K] * Gam[K, M, S] for K in range(D)))
    R = zeros(D, D, D, D)
    for L in range(D):
        R[L] = c0[L, L] * Rup[L]
    return Gam, R


def covariant_dG(Gam, G, dG):
    """nabla_P G_{MNRS} = d_P G_{MNRS} - Gam^K_{PM} G_{KNRS} - Gam^K_{PN} G_{MKRS} - ... at X = 0.
    With corr[P,X,a,b,c] = Gam^K_{PX} G_{Kabc} the four slot terms are
    corr[P,M,N,R,S] - corr[P,N,M,R,S] + corr[P,R,M,N,S] - corr[P,S,M,N,R]."""
    nz = [(idx, v) for idx, v in np.ndenumerate(G) if v != 0]
    corr = zeros(D, D, D, D, D)
    for (K, a, b, cc), v in nz:
        for P in range(D):
            for M in range(D):
                gm = Gam[K, P, M]
                if gm:
                    corr[P, M, a, b, cc] += gm * v
    full = zeros(D, D, D, D, D)
    for idx in itertools.permutations(range(D), 4):
        a, b, cc, d = idx
        for P in range(D):
            full[(P,) + idx] = (corr[P, a, b, cc, d] - corr[P, b, a, cc, d]
                                + corr[P, cc, a, b, d] - corr[P, d, a, b, cc])
    return dG - full


def to_frame(T):
    out = T.copy()
    for ax in range(T.ndim):
        sh = [1] * T.ndim
        sh[ax] = D
        out = out * np.array([Q(1, s) for s in SCALE], dtype=object).reshape(sh)
    return out


def uplift(c):
    """Riemann tensor, G and nabla G in the orthonormal frame at the point (exact)."""
    c0, c1, c2, Gc, dGc = jets(c)
    Gam, Rc = curvature(c0, c1, c2)
    DGc = covariant_dG(Gam, Gc, dGc)
    return to_frame(Rc), to_frame(Gc), to_frame(DGc), Gam


# ---------------------------------------------------------------- checks of the 11d field equations
ETA = [-1] + [1] * 10


def raise11(T):
    out = T.copy()
    for ax in range(T.ndim):
        sh = [1] * T.ndim
        sh[ax] = D
        out = out * np.array(ETA, dtype=object).reshape(sh)
    return out


def eom_residuals(R, G, DG):
    """Einstein: R_ab - G_a.G_b/12 + eta_ab G^2/144; Maxwell: nabla_a G^{abcd} - eps^{bcd a1..a8} G G / 1152
    (orthonormal frame, numerical symbol eps^{0..10} = +1).  Returns the maximal |residual| of each."""
    Gu = raise11(G)
    Ric = zeros(D, D)
    for a, b in itertools.product(range(D), repeat=2):
        Ric[a, b] = sum(ETA[c] * R[c, a, c, b] for c in range(D))
    G2 = sum(v * Gu[idx] for idx, v in np.ndenumerate(G) if v != 0)
    ein = zeros(D, D)
    for a, b in itertools.product(range(D), repeat=2):
        GG = sum(G[(a,) + i] * Gu[(b,) + i] * ETA[b] for i in itertools.product(range(D), repeat=3)
                 if G[(a,) + i] != 0)
        ein[a, b] = Ric[a, b] - GG / 12 + Q(int(a == b)) * ETA[a] * G2 / 144
    # Maxwell, upper indices bcd
    div = zeros(D, D, D)
    for b, cc, d in itertools.product(range(D), repeat=3):
        div[b, cc, d] = ETA[b] * ETA[cc] * ETA[d] * sum(ETA[a] * DG[a, a, b, cc, d] for a in range(D))
    # G ^ G as an eight-form: components on sorted 8-sets
    Gc = {tuple(sorted(idx)): v * perm_sign(idx) for idx, v in np.ndenumerate(G) if v != 0 and list(idx) == sorted(idx)}
    GG8 = {}
    for s1, v1 in Gc.items():
        for s2, v2 in Gc.items():
            if set(s1) & set(s2):
                continue
            s = tuple(sorted(s1 + s2))
            GG8[s] = GG8.get(s, 0) + perm_sign(s1 + s2) * v1 * v2
    rhs = zeros(D, D, D)
    # eps^{bcd a1..a8} G_{a1..a4} G_{a5..a8} = sum over the 8-set complement, 4!4! (G^G)_{sorted} * sign
    for b, cc, d in itertools.permutations(range(D), 3):
        rest = tuple(sorted(set(range(D)) - {b, cc, d}))
        v = GG8.get(rest, 0)
        if v:
            rhs[b, cc, d] = Q(perm_sign((b, cc, d) + rest)) * 576 * v / 1152
    # note: G_{a1..a4}G_{a5..a8} summed over all orderings of the 8-set = 4!4! (G^G)_{sorted}/(...)
    mx = div - rhs
    return ein, mx


def ricci11(R):
    Ric = zeros(D, D)
    for a, b in itertools.product(range(D), repeat=2):
        Ric[a, b] = sum(ETA[c] * R[c, a, c, b] for c in range(D))
    return Ric
