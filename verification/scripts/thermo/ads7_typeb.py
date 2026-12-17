#!/usr/bin/env python3
r"""ads7_typeb.py -- claims of sec:holo-ads7 and app:W2-ads7 of the paper: the six-dimensional type-B anomaly
coefficients c1, c2, c3 (and a) of the neutral seven-dimensional action
    R + 30 + xi0 + xi2 W^2 + (xi3/4) L3(W) + xi4 t8t8 W^4      (AdS radius 1, Ric = -6 g)
to first order, and the (1,0) and (2,0) conditions q1 = c1 - 2c2 + 6c3, q2 = c1 - 4c2 of
Beccaria-Tseytlin, arXiv:1510.02685v4, (1.7)-(1.8).

Everything is exact (Python integers and Fractions, sympy rationals).  Sections:
  A  contraction identities on random algebraic curvature tensors (d = 6, 7)
  B  restriction of the curvature basis of BT (6.3)-(6.4) to Einstein metrics; BT (6.5), (6.11)-(6.12)
     depend only on that restriction; the type-B coefficients in the paper's variables
  C  direct route: the cone z^-2 (dz^2 + g0) over a Ricci-flat g0 (Kasner), normalized by
     the S^6 / H^7 volume; gives delta c1, delta c2 of the cubic terms without BT (6.5)
  D  Gauss-Bonnet C_T of Buchel et al. (0911.4257v2 eq. (3.15)): the factor 16
  E  exact Lovelock anomalies of Hung-Myers-Smolkin (1101.5813v2, sec. 5, eq. label center6) at first order
  F  the (2,0) relation xi3 = -xi2/3, with controls
  G  comparison with the paper (eq:W2-ads7density, tab:W3-reduced, BT (6.30), eq:W2-ac20, eq:W3-highT, eq:W3-f7);
     the numbers N^2 xi_n of tab:W3-reduced enter here as literals
Run from the verification directory (164 s, 0.07 GB recorded; sections A-F carry the derivation, G the comparison):
    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -B scripts/thermo/ads7_typeb.py [--sections A,B,...]
"""
import itertools
import random
import sys
from fractions import Fraction as Fr

import numpy as np
import sympy as sp

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (("   " + detail) if detail else ""), flush=True)


def control(name, should_fail_ok, detail=""):
    """A control passes when the deliberately wrong statement is detected (is false)."""
    check("control: " + name, not should_fail_ok, detail)


# ---------------------------------------------------------------- tensors (Euclidean frame)
def obj(a):
    return np.array(a, dtype=object)


def kn(S, T):
    """Kulkarni-Nomizu product (S o T)_abcd = S_ac T_bd + S_bd T_ac - S_ad T_bc - S_bc T_ad."""
    return (np.einsum('ac,bd->abcd', S, T) + np.einsum('ac,bd->abcd', T, S)
            - np.einsum('ad,bc->abcd', S, T) - np.einsum('ad,bc->abcd', T, S))


def rand_sym(d, rng, lo=-5, hi=5):
    M = [[0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i, d):
            M[i][j] = M[j][i] = rng.randint(lo, hi)
    return obj(M)


def rand_riemann(d, rng, n=4):
    """Random algebraic curvature tensor with integer entries (sums of KN products)."""
    R = obj(np.zeros((d,) * 4, dtype=int))
    for _ in range(n):
        R = R + kn(rand_sym(d, rng), rand_sym(d, rng))
    return R


def ricci(R):
    return np.einsum('acbc->ab', R)


def weyl(R):
    d = R.shape[0]
    g = obj(np.eye(d, dtype=int))
    Ric = ricci(R)
    s = np.trace(Ric)
    W = R - kn(Ric, g) * Fr(1, d - 2) + kn(g, g) * Fr(s, 2 * (d - 1) * (d - 2))
    return W * ((d - 1) * (d - 2))  # rescaled to integers; still a Weyl tensor


def P(d):
    """P_abcd = g_ac g_bd - g_ad g_bc; the unit AdS Riemann tensor is -P."""
    g = obj(np.eye(d, dtype=int))
    return kn(g, g) * Fr(1, 2)


def sym_checks(R):
    ok = np.all(R + np.transpose(R, (1, 0, 2, 3)) == 0)
    ok &= np.all(R - np.transpose(R, (2, 3, 0, 1)) == 0)
    ok &= np.all(R + np.transpose(R, (0, 2, 3, 1)) + np.transpose(R, (0, 3, 1, 2)) == 0)
    return bool(ok)


def e3(spec, A, B, C):
    return np.einsum(spec, A, B, C)


# cubic invariants (indices all down, Euclidean frame)
def X1(W):  # I_2 of BT (1.4) = I_{3,1} of BT (6.4) = W_ab^cd W_cd^ef W_ef^ab
    return e3('abcd,cdef,efab', W, W, W)


def I1bt(W):  # BT (1.4): C_{amnb} C^{mpqn} C_{pabq}; the paper's I_1 (eq:W3-L3)
    return e3('amnb,mpqn,pabq', W, W, W)


def I32(W):  # BT (6.4): R^{mn}_{lr} R^{lk}_{na} R^{ra}_{mk}
    return e3('mnlr,lkna,ramk', W, W, W)


def J2(W):  # BT footnote after (6.20): R_{mnkl} R^{rnsl} R_{rmsk}
    return e3('mnkl,rnsl,rmsk', W, W, W)


def L3user(W):  # eq:W3-L3: L3(W) = 4 W_abcd W_abef W_cdef - 8 W_abcd W_aecf W_bedf
    return 4 * e3('abcd,abef,cdef', W, W, W) - 8 * e3('abcd,aecf,bedf', W, W, W)


def I1hms(W):  # HMS 1101.5813 (trace6x): C_{kijl} C^{imnj} C_m^{kl}_n
    return e3('kijl,imnj,mkln', W, W, W)


def L1bknt(W):  # Butter et al. 1606.02921: C_abcd C^aefd C_e^bc_f
    return e3('abcd,aefd,ebcf', W, W, W)


def sq(R):
    return np.einsum('abcd,abcd->', R, R)


def bt_basis(R):
    """The eleven invariants of BT (6.3)-(6.4), in their order."""
    Ric = ricci(R)
    s = np.trace(Ric)
    return [sq(R), np.einsum('ab,ab->', Ric, Ric), s * s,
            X1(R), I32(R),
            np.einsum('mlrk,rkla,am->', R, R, Ric),  # I33 = R^{m l r k} R_{r k l a} R^a_m
            s * sq(R),
            np.einsum('mnrl,rm,ln->', R, Ric, Ric),
            np.einsum('ab,bc,ca->', Ric, Ric, Ric),
            s * np.einsum('ab,ab->', Ric, Ric),
            s ** 3]


def euler6(R):
    """E6 = delta^{n1..n6}_{m1..m6} R^{m1m2}_{n1n2} R^{m3m4}_{n3n4} R^{m5m6}_{n5n6} (BT (6.13))."""
    d = R.shape[0]
    pairs = [(a, b) for a in range(d) for b in range(a + 1, d)]
    perm_sign = {}
    for p in itertools.permutations(range(6)):
        inv = sum(1 for i in range(6) for j in range(i + 1, 6) if p[i] > p[j])
        perm_sign[p] = -1 if inv % 2 else 1
    # pi modulo swaps inside each target pair: keep pi with pi[0]<pi[1], pi[2]<pi[3], pi[4]<pi[5]
    reps = [p for p in perm_sign if p[0] < p[1] and p[2] < p[3] and p[4] < p[5]]
    tot = 0
    for (a1, a2), (a3, a4), (a5, a6) in itertools.product(pairs, repeat=3):
        m = (a1, a2, a3, a4, a5, a6)
        if len(set(m)) < 6:
            continue
        for p in reps:
            n = [m[i] for i in p]
            tot += perm_sign[p] * R[a1, a2, n[0], n[1]] * R[a3, a4, n[2], n[3]] * R[a5, a6, n[4], n[5]]
    return tot * 64


def euler4(R):
    Ric = ricci(R)
    s = np.trace(Ric)
    return sq(R) - 4 * np.einsum('ab,ab->', Ric, Ric) + s * s


def hms_L6(R):
    """HMS (euler6), transcribed verbatim."""
    Ric = ricci(R)
    s = np.trace(Ric)
    return (4 * X1(R) - 8 * e3('mrns,rtsc,tmcn', R, R, R)
            - 24 * np.einsum('mnrs,mnrt,st->', R, R, Ric) + 3 * sq(R) * s
            + 24 * np.einsum('mnrs,mr,ns->', R, Ric, Ric) + 16 * np.einsum('ab,bc,ca->', Ric, Ric, Ric)
            - 12 * np.einsum('ab,ab->', Ric, Ric) * s + s ** 3)


# ---------------------------------------------------------------- A: contraction identities
def section_A():
    print("\n== A: contraction identities on random algebraic curvature tensors")
    rng = random.Random(20261215)
    for d in (6, 7):
        for k in range(2):
            R = rand_riemann(d, rng)
            W = weyl(R)
            ok = sym_checks(R) and sym_checks(W) and np.all(ricci(W) == 0)
            check(f"d={d} #{k}: Riemann symmetries and tracelessness of the Weyl tensor", ok)
            x1, i1 = X1(W), I1bt(W)
            check(f"d={d} #{k}: L3(W) of eq:W3-L3 = 4 (I2 + 2 I1) with I1 of BT (1.4)",
                  L3user(W) == 4 * (x1 + 2 * i1), f"I1={i1}, I2={x1}")
            check(f"d={d} #{k}: I1 = -W_abcd W_aecf W_bedf",
                  i1 == -e3('abcd,aecf,bedf', W, W, W))
            check(f"d={d} #{k}: I_(3,2) = I1 + I2/4 on a Weyl tensor (BT (6.4) basis vs (1.4))",
                  I32(W) == i1 + Fr(1, 4) * x1)
            check(f"d={d} #{k}: BT footnote after (6.20), J2 = J3 + J1/4 (J3 = -I_(3,2)) on a Riemann tensor",
                  J2(R) == -I32(R) + Fr(1, 4) * X1(R))
            check(f"d={d} #{k}: HMS I1 and Butter et al. L1 equal BT's I1",
                  I1hms(W) == i1 and L1bknt(W) == i1)
            control(f"d={d} #{k}: L3(W) = 4 (I2 + I1)", L3user(W) == 4 * (x1 + i1))
        # Euler density (expensive: once per d)
        R = rand_riemann(d, rng)
        W = weyl(R)
        E6W = euler6(W)
        check(f"d={d}: E6(W) = 32 (2 I1 + I2) on a Weyl tensor (BT (1.5) in d=6; any d)",
              E6W == 32 * (2 * I1bt(W) + X1(W)), f"E6={E6W}")
        E6R = euler6(R)
        coeffs = [16, 64, 192, 24, 192, 128, -96, 8]  # 16 (1,4,12,3/2,12,8,-6,1/2), BT (6.22)
        rhs = sum(c * v for c, v in zip(coeffs, bt_basis(R)[3:]))
        check(f"d={d}: E6 = 16 (I31 + 4 I32 + 12 I33 + 3/2 I34 + 12 I35 + 8 I36 - 6 I37 + 1/2 I38), BT (6.22)",
              E6R == rhs)
        check(f"d={d}: E6 = 8 L6 with L6 of HMS (euler6)", E6R == 8 * hms_L6(R))
        control(f"d={d}: E6 = 32 (I1 + I2)", E6W == 32 * (I1bt(W) + X1(W)))


# ---------------------------------------------------------------- B: on-shell restriction
def onshell_poly(f, W, d=7):
    """f(t W - P) as a polynomial in t of degree <= 4 (values at t = 0, +-1, +-2)."""
    Pd = P(d)
    ts = [0, 1, -1, 2, -2]
    vals = [f(t * W - Pd) for t in ts]
    M = sp.Matrix([[sp.Integer(t) ** k for k in range(5)] for t in ts])
    c = M.solve(sp.Matrix([sp.Rational(v) if not isinstance(v, Fr) else sp.Rational(v.numerator, v.denominator)
                           for v in vals]))
    return [c[k] for k in range(5)]


def to_sp(v):
    if isinstance(v, Fr):
        return sp.Rational(v.numerator, v.denominator)
    if isinstance(v, int):
        return sp.Integer(v)
    return sp.sympify(v)


def onshell_coeffs(f, Ws):
    """f on Einstein Ric = -6 g with Weyl tensor W: alpha + beta W^2 + g2 I2(W) + g1 I1(W) (+ quartic).
    Returns (alpha, beta, g2, g1) and a residual flag (decomposition verified on the third W)."""
    polys = [onshell_poly(f, W) for W in Ws]
    alpha = polys[0][0]
    ok = all(p[0] == alpha for p in polys) and all(p[1] == 0 for p in polys)
    betas = [p[2] / to_sp(sq(W)) for p, W in zip(polys, Ws)]
    ok &= all(b == betas[0] for b in betas)
    A = sp.Matrix([[to_sp(X1(W)), to_sp(I1bt(W))] for W in Ws[:2]])
    g = A.solve(sp.Matrix([polys[0][3], polys[1][3]]))
    W3 = Ws[2]
    ok &= (g[0] * to_sp(X1(W3)) + g[1] * to_sp(I1bt(W3)) == polys[2][3])
    ok &= all(p[4] == 0 for p in polys)
    return (alpha, betas[0], g[0], g[1]), bool(ok)


# BT (6.5): c_i = k [c_i^0 + 3072 sum_j B_ij u_j]; (6.11)-(6.12): a = -k (1 - 7 f2 + 14 f3)
BT_C0 = [sp.Integer(-96), sp.Integer(-24), sp.Integer(8)]
R_ = sp.Rational
BT_B = [
    [R_(5, 96), R_(21, 32), R_(147, 32), R_(9, 16), R_(23, 16), R_(5, 16), R_(-35, 16), R_(-63, 16), R_(-63, 16), R_(-441, 16), R_(-3087, 16)],
    [R_(37, 384), R_(21, 128), R_(147, 128), R_(9, 64), R_(7, 64), R_(37, 64), R_(-259, 64), R_(-63, 64), R_(-63, 64), R_(-441, 64), R_(-3087, 64)],
    [R_(3, 128), R_(-7, 128), R_(-49, 128), R_(-41, 192), R_(-31, 192), R_(9, 64), R_(-63, 64), R_(21, 64), R_(21, 64), R_(147, 64), R_(1029, 64)],
]


def bt_delta(u):
    """First-order shifts (delta c1, delta c2, delta c3, delta a)/k from BT (6.5) and (6.11)-(6.12)."""
    dc = [3072 * sum(BT_B[i][j] * u[j] for j in range(11)) for i in range(3)]
    f2 = u[0] + 3 * (u[1] + 7 * u[2])
    f3 = u[3] - u[4] - 3 * (u[5] - 7 * u[6]) + 9 * (u[7] + u[8] + 7 * u[9] + 49 * u[10])
    da = -(-7 * f2 + 14 * f3)
    return dc + [da]


def section_B():
    print("\n== B: restriction to Einstein metrics (Ric = -6 g) and BT's linearized list")
    rng = random.Random(7)
    Ws = [weyl(rand_riemann(7, rng)) for _ in range(3)]
    Pd = P(7)
    check("Ric(-P) = -6 g and R = -42 for the unit AdS_7 curvature",
          np.all(ricci(-Pd) == -6 * obj(np.eye(7, dtype=int))) and np.trace(ricci(-Pd)) == -42)
    basis_fns = [lambda R, j=j: bt_basis(R)[j] for j in range(11)]
    names = ['Riem^2', 'Ric^2', 'R^2', 'I31', 'I32', 'I33', 'I34', 'I35', 'I36', 'I37', 'I38']
    table = []
    for nm, fn in zip(names, basis_fns):
        co, ok = onshell_coeffs(fn, Ws)
        table.append(co)
        check(f"on shell {nm} = {co[0]} + {co[1]} W^2 + {co[2]} I2(W) + {co[3]} I1(W)", ok)
    # expected values derived by hand
    exp = {'Riem^2': (84, 1, 0, 0), 'I31': (-168, -6, 1, 0), 'I32': (168, -3, R_(1, 4), 1)}
    for nm, e in exp.items():
        co = table[names.index(nm)]
        check(f"hand reduction of {nm}", tuple(co) == tuple(sp.sympify(x) for x in e))
    for nm, fn, e in (('E4 = 4 chi4', lambda R: 4 * euler4(R), (3360, 4, 0, 0)),):
        co, ok = onshell_coeffs(fn, Ws)
        check(f"on shell {nm} = 4 (W^2 + 840)", ok and tuple(co) == tuple(sp.sympify(x) for x in e))
    # E6 on shell: one evaluation per t (expensive), polynomial in t
    W = Ws[0]
    poly = onshell_poly(euler6, W)
    e6 = (poly[0], poly[2] / to_sp(sq(W)), poly[3], poly[1], poly[4])
    check("on shell E6 = -40320 - 144 W^2 + 32 (I2 + 2 I1)(W) = -40320 - 144 W^2 + 8 L3(W)",
          e6[0] == -40320 and e6[1] == -144 and e6[2] == 32 * (to_sp(X1(W)) + 2 * to_sp(I1bt(W)))
          and e6[3] == 0 and e6[4] == 0)
    # BT's list depends only on the on-shell data: solve for the 4x4 map M (on-shell -> shifts)
    T = sp.Matrix([list(co) for co in table])                  # 11 x 4
    D = sp.Matrix([bt_delta([1 if j == i else 0 for j in range(11)]) for i in range(11)])  # 11 x 4
    try:
        sol, params = T.gauss_jordan_solve(D)
        consistent = len(params) == 0
    except ValueError:
        sol, consistent = sp.zeros(4, 4), False
    check("BT (6.5), (6.11)-(6.12) depend on the u's only through the restriction to Einstein metrics "
          "(11 x 4 system consistent, unique)", consistent)
    Dbad = D.copy()
    Dbad[0, 0] += 1  # the Riem^2 entry of c1 changed by 1/3072 (Riem^2 is overdetermined on shell)
    try:
        T.gauss_jordan_solve(Dbad)
        bad_consistent = True
    except ValueError:
        bad_consistent = False
    control("the Riem^2 entry of c1 in BT (6.5) changed by 1/3072 is still on-shell consistent", bad_consistent)
    M = sol  # rows: (alpha, beta, g2, g1) -> columns (dc1, dc2, dc3, da)/k
    # expected: c^E = (-96, -24, 8, -1) k; relative shift -alpha/12 for all; beta: (16/3, -16/3, 16, 0)
    cE = [-96, -24, 8, -1]
    rel = [[-R_(1, 12)] * 4, [R_(16, 3), R_(-16, 3), 16, 0]]
    ok = all(M[0, j] == cE[j] * rel[0][j] for j in range(4)) and all(M[1, j] == cE[j] * rel[1][j] for j in range(4))
    check("constant xi0: delta a/a = delta c_i/c_i = -xi0/12; W^2 xi2: delta c1/c1 = 16/3 xi2, "
          "delta c2/c2 = -16/3 xi2, delta c3/c3 = 16 xi2, delta a = 0", ok, str(M[:2, :].tolist()))
    ok = (M[2, 0] == 0 and M[2, 1] == 1536 and M[2, 2] == 0 and M[2, 3] == 0
          and M[3, 0] == 1536 and M[3, 1] == 0 and M[3, 2] == 0 and M[3, 3] == 0)
    check("cubic eta2 I2(W) + eta1 I1(W): delta c1 = 1536 k eta1, delta c2 = 1536 k eta2, "
          "delta c3 = delta a = 0", ok, str(M[2:, :].tolist()))
    # transcription consistency: BT (6.7), (6.8) from the list itself
    u = sp.symbols('u1:12')
    dd = bt_delta(list(u))
    q1 = sp.expand(dd[0] - 2 * dd[1] + 6 * dd[2])
    q2 = sp.expand(dd[0] - 4 * dd[1])
    ub21 = u[0] + 6 * (u[5] - 7 * u[6])
    check("BT (6.16) q1 = 3072 k (-u31 + u32/4) from BT (6.5)", sp.expand(q1 - 3072 * (-u[3] + u[4] / 4)) == 0)
    check("BT (6.17) q2 = 3072 k (-ub21/3 + u32) from BT (6.5)", sp.expand(q2 - 3072 * (-ub21 / 3 + u[4])) == 0)
    return M


# ---------------------------------------------------------------- C: the cone over Ricci-flat g0
def curvature(g, X):
    n = len(X)
    ginv = g.inv()
    Gam = [[[sp.simplify(sum(ginv[a, e] * (sp.diff(g[e, b], X[c]) + sp.diff(g[e, c], X[b]) - sp.diff(g[b, c], X[e]))
                                 for e in range(n)) / 2) for c in range(n)] for b in range(n)] for a in range(n)]
    # R^a_{b c d} = d_c Gam^a_{d b} - d_d Gam^a_{c b} + Gam^a_{c e} Gam^e_{d b} - Gam^a_{d e} Gam^e_{c b}
    Rud = [[[[(sp.diff(Gam[a][d][b], X[c]) - sp.diff(Gam[a][c][b], X[d])
                          + sum(Gam[a][c][e] * Gam[e][d][b] - Gam[a][d][e] * Gam[e][c][b] for e in range(n)))
              for d in range(n)] for c in range(n)] for b in range(n)] for a in range(n)]
    return Rud


def frame_riemann(g, Rud, sub):
    """All-lower frame components for a diagonal metric, evaluated at the point sub."""
    n = g.shape[0]
    gd = [g[i, i].subs(sub) for i in range(n)]
    out = np.empty((n,) * 4, dtype=object)
    for a, b, c, d in itertools.product(range(n), repeat=4):
        v = gd[a] * Rud[a][b][c][d].subs(sub)
        out[a, b, c, d] = sp.radsimp(sp.expand(v / sp.sqrt(gd[a] * gd[b] * gd[c] * gd[d])))  # exact; never nsimplify
    return out


def section_C():
    print("\n== C: the cone z^-2 (dz^2 + g0) over a Ricci-flat Kasner metric g0")
    z, t = sp.symbols('z t', positive=True)
    xs = sp.symbols('x1:6')
    out = {}
    for ps in ([R_(-7, 12), R_(1, 4), R_(5, 12), R_(5, 12), R_(1, 2)],
               [R_(-1, 2), R_(1, 12), R_(1, 4), R_(7, 12), R_(7, 12)]):
        check(f"Kasner exponents {ps}: sum p = sum p^2 = 1", sum(ps) == 1 and sum(p * p for p in ps) == 1)
        g0 = sp.diag(1, *[t ** (2 * p) for p in ps])
        X0 = [t] + list(xs)
        R0 = curvature(g0, X0)
        G = sp.diag(1 / z ** 2, *[g0[i, i] / z ** 2 for i in range(6)])
        XG = [z] + X0
        RG = curvature(G, XG)
        sub0 = {t: 1}
        subG = {z: R_(1, 3), t: 1}
        F0 = frame_riemann(g0, R0, sub0)
        FG = frame_riemann(G, RG, subG)
        Ric0 = ricci(F0)
        check("  g0 is Ricci flat (frame, t = 1)", all(sp.simplify(v) == 0 for v in Ric0.flatten()))
        RicG = ricci(FG)
        check("  the cone is Einstein, Ric = -6 G (frame, z = 1/3)",
              all(sp.simplify(RicG[i, j] + (6 if i == j else 0)) == 0 for i in range(7) for j in range(7)))
        WG = FG + P(7)
        zz = R_(1, 3)
        ok = all(WG[0, b, c, d] == 0 for b in range(7) for c in range(7) for d in range(7))
        ok &= all(sp.simplify(WG[a + 1, b + 1, c + 1, d + 1] - zz ** 2 * F0[a, b, c, d]) == 0
                  for a, b, c, d in itertools.product(range(6), repeat=4))
        check("  bulk Weyl tensor = z^2 Riem(g0) in the frame, no z legs", ok)
        i1, i2 = I1bt(F0), X1(F0)
        out[tuple(ps)] = (i1, i2)
        check("  cubic Weyl invariants of the bulk = z^6 x those of g0 (so sqrt(G) x cubic ~ dz/z)",
              sp.simplify(I1bt(WG) - zz ** 6 * i1) == 0 and sp.simplify(X1(WG) - zz ** 6 * i2) == 0,
              f"I1(g0)={sp.simplify(i1)}, I2(g0)={sp.simplify(i2)}")
        check("  W^2 of the bulk = z^4 Riem(g0)^2 (no log from W^2: sqrt(G) W^2 ~ z^-3)",
              sp.simplify(sq(WG) - zz ** 4 * sq(F0)) == 0)
        check("  E6(g0) = 32 (2 I1 + I2) on the Ricci-flat g0", sp.simplify(euler6(F0) - 32 * (2 * i1 + i2)) == 0)
    (a1, b1), (a2, b2) = out.values()
    check("the two Kasner metrics have different I1/I2, so the cone separates the cubic structures",
          sp.simplify(a1 * b2 - a2 * b1) != 0, f"I1/I2 = {sp.simplify(a1 / b1)}, {sp.simplify(a2 / b2)}")
    # normalization from S^6 = boundary of H^7: sqrt(G) = z^-7 (1 - z^2/4)^6 sqrt(gS6)
    vlog = sp.expand((1 - z ** 2 / 4) ** 6).coeff(z, 6)
    check("H^7 with unit S^6 boundary: regulated volume has log(1/eps) coefficient -(5/16) Vol(S^6)", vlog == R_(-5, 16))
    E6S6 = euler6(P(6))
    check("E6 of the unit S^6 = 5760", E6S6 == 5760)
    # Omega: integrated anomaly = Omega x (log(1/eps) coefficient of the on-shell action), action
    # -(1/2kappa^2) int sqrt(G) (R + 30 + ...) as BT (6.1), a = -k, k = pi^3/(48 kappa^2)
    kap2, k = sp.symbols('kappa2 k', positive=True)
    volS6 = 16 * sp.pi ** 3 / 15
    ell_S6 = -(1 / (2 * kap2)) * (-12) * vlog * volS6
    anom_S6 = -(-k) * E6S6 * volS6
    Omega = sp.simplify((anom_S6 / ell_S6).subs(k, sp.pi ** 3 / (48 * kap2)))
    check("Omega = -(4 pi)^3", sp.simplify(Omega + 64 * sp.pi ** 3) == 0, str(Omega))
    # cone: ell = -(1/2kappa^2) int sqrt(g0) (eta1 I1 + eta2 I2); anomaly density = Omega ell / int
    N = sp.simplify(Omega * (-1 / (2 * kap2)) / (sp.pi ** 3 / (48 * kap2)))
    check("Ricci-flat boundary: delta A6 = 1536 k (eta1 I1 + eta2 I2), i.e. delta c1 = 1536 k eta1, "
          "delta c2 = 1536 k eta2 (with delta a = delta c3 = 0), independent of BT (6.5)", N == 1536, f"N/k = {N}")
    return N


# ---------------------------------------------------------------- D: Gauss-Bonnet C_T
def section_D():
    print("\n== D: Gauss-Bonnet C_T of Buchel et al. (0911.4257v2, eq. (3.15)) at first order")
    lam, eps = sp.symbols('lambda epsilon')
    f = sp.symbols('f')
    froot = [r for r in sp.solve(1 - f + eps * lam * f ** 2, f) if sp.limit(r, eps, 0) == 1][0]
    CT = froot ** R_(-5, 2) * (1 - 2 * froot * eps * lam)
    first = sp.series(CT, eps, 0, 2).removeO().coeff(eps, 1)
    check("C_T ~ Ltilde^5 (1 - 2 f lambda): first order -9/2 lambda", sp.simplify(first + R_(9, 2) * lam) == 0, str(first))
    # L = R + 30 + (lambda/12) chi4, chi4 = W^2 + 840 on shell: xi0 = 70 lambda, xi2 = lambda/12
    xi0, xi2 = 70 * lam, lam / 12
    for kappa in (16, 15, 17):
        pred = -xi0 / 12 + kappa * xi2
        ok = sp.simplify(pred - first) == 0
        if kappa == 16:
            check("delta C_T / C_T = -xi0/12 + 16 xi2 reproduces it (the factor 16)", ok)
        else:
            control(f"factor {kappa} in place of 16", ok)


# ---------------------------------------------------------------- E: exact Lovelock (HMS)
def section_E():
    print("\n== E: exact Lovelock anomalies of HMS (1101.5813v2, center6) at first order")
    lam, mu, eps, f = sp.symbols('lambda mu epsilon f')
    # 1 = f - f^2 lambda - f^3 mu
    fser = 1 + eps * (lam + mu)  # first order root; verified below
    res = sp.series((fser - fser ** 2 * eps * lam - fser ** 3 * eps * mu - 1), eps, 0, 2).removeO()
    check("root f = 1 + lambda + mu + O(2) of 1 = f - f^2 lambda - f^3 mu", sp.expand(res) == 0)
    L5 = fser ** R_(-5, 2)
    B1 = L5 * (-9 + 26 * fser * eps * lam + 51 * fser ** 2 * eps * mu) / 288
    B2 = L5 * (-9 + 34 * fser * eps * lam + 75 * fser ** 2 * eps * mu) / 1152
    B3 = L5 * (1 - 2 * fser * eps * lam - 3 * fser ** 2 * eps * mu) / 384
    A = L5 * (3 - 10 * fser * eps * lam - 45 * fser ** 2 * eps * mu) / 6
    lead = [R_(-9, 288), R_(-9, 1152), R_(1, 384), R_(3, 6)]
    rel = [sp.series(B / l0, eps, 0, 2).removeO().coeff(eps, 1) for B, l0 in zip((B1, B2, B3, A), lead)]
    # on shell: (lambda/12) chi4 - (mu/24) L6, chi4 = W^2 + 840, L6 = E6/8 = -5040 - 18 W^2 + L3(W)
    xi0 = 70 * lam + 210 * mu
    xi2 = lam / 12 + R_(3, 4) * mu
    xi3 = -mu / 6           # (xi3/4) L3 = -(mu/24) L3
    eta1, eta2 = 2 * xi3, xi3
    ours = [-xi0 / 12 + R_(16, 3) * xi2 - 16 * eta1,
            -xi0 / 12 - R_(16, 3) * xi2 - 64 * eta2,
            -xi0 / 12 + 16 * xi2,
            -xi0 / 12]
    for nm, r, o in zip(('c1', 'c2', 'c3', 'a'), rel, ours):
        check(f"first-order relative shift of {nm} from HMS = our formula", sp.simplify(r - o) == 0, f"{sp.expand(r)}")
    q1 = sp.simplify(B1 - 2 * B2 + 6 * B3)
    check("HMS: q1 = B1 - 2 B2 + 6 B3 = 0 identically (Lovelock is (1,0))", q1 == 0)
    q2rel = sp.series((B1 - 4 * B2) / lead[0], eps, 0, 2).removeO().coeff(eps, 1)
    check("HMS: q2/c1 = (32/3)(xi2 + 3 xi3) at first order", sp.simplify(q2rel - R_(32, 3) * (xi2 + 3 * xi3)) == 0,
          f"q2/c1 = {sp.factor(q2rel)}")
    # control: L6 normalized as E6 (factor 8 dropped) breaks the match
    xi3w = -mu * 8 / 6
    control("HMS L6 taken equal to E6 (normalization dropped)",
            sp.simplify(rel[1] - (-(70 * lam + 210 * 8 * mu) / 12 - R_(16, 3) * (lam / 12 + 6 * mu) - 64 * xi3w)) == 0)


# ---------------------------------------------------------------- F: the (2,0) relation
def section_F():
    print("\n== F: (1,0) and (2,0) conditions in the paper's variables")
    xi0, xi2, xi3, eta1, eta2, k = sp.symbols('xi0 xi2 xi3 eta1 eta2 k')
    cE = -k
    c1 = 96 * cE * (1 - xi0 / 12 + R_(16, 3) * xi2) + 1536 * k * eta1
    c2 = 24 * cE * (1 - xi0 / 12 - R_(16, 3) * xi2) + 1536 * k * eta2
    c3 = -8 * cE * (1 - xi0 / 12 + 16 * xi2)
    a = cE * (1 - xi0 / 12)
    q1 = sp.expand(c1 - 2 * c2 + 6 * c3)
    q2 = sp.expand(c1 - 4 * c2)
    check("q1 = 1536 k (eta1 - 2 eta2): (1,0) <=> cubic term in Euler form eta1 = 2 eta2",
          sp.expand(q1 - 1536 * k * (eta1 - 2 * eta2)) == 0, str(q1))
    check("q2 = -1024 k (xi2 - 3/2 eta1 + 6 eta2)", sp.expand(q2 + 1024 * k * (xi2 - R_(3, 2) * eta1 + 6 * eta2)) == 0)
    lov = {eta1: 2 * xi3, eta2: xi3}
    check("Lovelock (xi3/4) L3(W): q1 = 0 automatically", sp.expand(q1.subs(lov)) == 0)
    check("Lovelock: q2 = -1024 k (xi2 + 3 xi3); xi0 and xi4 drop out",
          sp.expand(q2.subs(lov) + 1024 * k * (xi2 + 3 * xi3)) == 0)
    sol = sp.solve([q1, q2], [eta1, eta2], dict=True)[0]
    check("(1,0) and (2,0) together: eta1 = -2 xi2/3, eta2 = -xi2/3, i.e. xi3 = -xi2/3",
          sp.simplify(sol[eta1] + 2 * xi2 / 3) == 0 and sp.simplify(sol[eta2] + xi2 / 3) == 0)
    # second route: (2,0) on a Ricci-flat boundary, A6 = (c - a) E6 with c = -c3/8 (C_T) and a
    # from S^6, against the cone: 1536 k (eta1 I1 + eta2 I2), E6 = 32 (2 I1 + I2)
    cc = -c3 / 8
    I1s, I2s = sp.symbols('I1 I2')
    eqs = sp.Poly(sp.expand(1536 * k * (eta1 * I1s + eta2 * I2s) - (cc - a) * 32 * (2 * I1s + I2s)), I1s, I2s).coeffs()
    sol2 = sp.solve(eqs, [eta1, eta2], dict=True)[0]
    check("second route ((2,0) anomaly on Ricci-flat boundaries, C_T, a, cone): same xi3 = -xi2/3",
          sp.simplify(sol2[eta2] + xi2 / 3) == 0 and sp.simplify(sol2[eta1] + 2 * xi2 / 3) == 0)
    check("with xi3 = -xi2/3: c1 = 4 c2 = -12 c3 = 96 c, c/a = 1 + 16 xi2",
          sp.expand((c1 - 4 * c2).subs(lov).subs(xi3, -xi2 / 3)) == 0
          and sp.expand((c1 + 12 * c3).subs(lov).subs(xi3, -xi2 / 3)) == 0)
    # BT (1.6) as printed: E6 coefficient -(a - (c1 + 4 c2)/192); from (1.4)-(1.5) it is -(a - (c2 - c3)/32)
    A_from_14 = -a * 32 * (2 * I1s + I2s) + c1 * I1s + c2 * I2s + c3 * (4 * I1s - I2s)
    A_bt16 = -(a - (c1 + 4 * c2) / 192) * 32 * (2 * I1s + I2s) + q1 * I1s
    A_cone = (cE * (1 - xi0 / 12)) * 0 + 1536 * k * (eta1 * I1s + eta2 * I2s)  # delta A at first order
    lead = {eta1: 0, eta2: 0}
    check("BT (1.4)+(1.5) on Ricci-flat backgrounds reproduce the cone, delta A6 = 1536 k (eta1 I1 + eta2 I2)",
          sp.expand(A_from_14 - A_from_14.subs(lead) - A_cone) == 0)
    diff16 = sp.factor(sp.expand(A_bt16 - A_from_14))
    check("BT (1.6) as printed differs from (1.4)+(1.5) by (q1/192) E6: exact only when q1 = 0",
          sp.expand(A_bt16 - A_from_14 - q1 / 192 * 32 * (2 * I1s + I2s)) == 0 and sp.expand(diff16.subs(lov)) == 0,
          f"difference = {diff16}")
    pert = {xi3: -xi2 / 3 + sp.Rational(1, 7) * xi2}
    control("xi3 shifted at fixed xi2 still satisfies q2 = 0",
            sp.expand(q2.subs(lov).subs(pert)) == 0, f"q2 = {sp.factor(q2.subs(lov).subs(pert))}")
    control("the Weyl-squared contribution 16/3 in c1 replaced by 5/3 (BT's raw u21 entry) keeps q2 = -1024 k (xi2 + 3 xi3)",
            sp.expand((96 * cE * (1 - xi0 / 12 + R_(5, 3) * xi2) + 1536 * k * 2 * xi3 - 4 * c2.subs(lov))
                      + 1024 * k * (xi2 + 3 * xi3)) == 0)
    # radius units: with the S^4 radius L = ell/2 as unit, zeta2 = 4 xi2, zeta3 = 16 xi3
    z2, z3 = sp.symbols('zeta2 zeta3')
    check("in units of the S^4 radius (AdS radius 2L): zeta3 = -(4/3) zeta2",
          sp.simplify((xi2 + 3 * xi3).subs({xi2: z2 / 4, xi3: z3 / 16}).subs(z3, -R_(4, 3) * z2)) == 0)


# ---------------------------------------------------------------- G: comparison with the paper (after the symbolic result)
def section_G():
    print("\n== G: comparison with the paper (written after the symbolic result was fixed)")
    N2 = {'xi0': R_(27, 4), 'xi2': R_(-3, 256), 'xi3': R_(1, 256), 'xi4': R_(1, 1179648)}  # N^2 xi, tab:W3-reduced
    # eq:W2-ads7density: 31104 L^-8 - 864 L^-4 W^2 + 288 L^-2 L3(W) + t8t8 W^4, L = S^4 radius, AdS radius 2L.
    # Unit AdS radius: W_phys^n ~ (2L)^(-2n) W^n relative to R + 30 ~ (2L)^-2, so xi0 : xi2 : xi3/4 : xi4 =
    # 31104 (2L)^2 L^-8 : -864 (2L)^-2 L^-4 : 288 (2L)^-4 L^-2 : (2L)^-6, all ~ L^-6
    r = [31104 * 4, R_(-864, 4), R_(288, 16), R_(1, 64)]
    check("eq:W2-ads7density at unit AdS radius: xi0 : xi2 : xi3 : xi4 = 124416 : -216 : 72 : 1/64",
          N2['xi0'] / N2['xi2'] == r[0] / r[1] and N2['xi3'] / N2['xi2'] == 4 * r[2] / r[1]
          and N2['xi4'] / N2['xi2'] == r[3] / r[1])
    check("eq:W2-FRdensity at rho = 1/(4L^2): cubic/W^2 = 1152 rho / (-13824 rho^2) = -1/(12 rho) = -L^2/3",
          R_(1152, 1) / (-13824) * 4 == R_(-1, 3))
    q2 = N2['xi2'] + 3 * N2['xi3']
    check("tab:W3-reduced satisfies the (2,0) relation xi2 + 3 xi3 = 0", q2 == 0, f"N^2 (xi2 + 3 xi3) = {q2}")
    control("the (2,0) relation with L3(W) in place of L3(W)/4 (xi3 -> 4 xi3)", N2['xi2'] + 12 * N2['xi3'] == 0)
    control("the (2,0) relation in S^4-radius units read as AdS units (zeta3/zeta2 = -4/3)",
            N2['xi3'] / N2['xi2'] == R_(-4, 3))
    # BT (6.30): ubar22 = 27/(1792 N^2), u31 = 1/(512 N^2); our representative: u31 = xi3/2, u32 = 2 xi3,
    # ubar21 = xi2 + 9 xi3, 252 ubar22 = xi0 - 84 xi2 - 1008 xi3 (constant of the on-shell restriction)
    u31 = N2['xi3'] / 2
    ub22 = (N2['xi0'] - 84 * N2['xi2'] - 1008 * N2['xi3']) / 252
    ub21 = N2['xi2'] + 9 * N2['xi3']
    check("BT (6.30) reproduced: u31 = 1/(512 N^2), ubar22 = 27/(1792 N^2), and (6.19) ubar21 = 12 u31",
          u31 == R_(1, 512) and ub22 == R_(27, 1792) and ub21 == 12 * u31, f"u31={u31}, ubar22={ub22}")
    # the hand reduction of app:W2-ads7: xi3 (I2 + 2 I1)(W) = xi3 [I31/2 + 2 I32 + 9 Riem^2 - 1008] on Einstein metrics
    rng = random.Random(11)
    W = weyl(rand_riemann(7, rng))
    ok = True
    for tt in (0, 1, Fr(-2, 3)):
        Rm = tt * W - P(7)
        lhs = to_sp(X1(tt * W)) + 2 * to_sp(I1bt(tt * W))
        b = bt_basis(Rm)
        rhs = to_sp(b[3]) / 2 + 2 * to_sp(b[4]) + 9 * to_sp(b[0]) - 1008
        ok &= (lhs == rhs)
    check("hand reduction (I2 + 2 I1)(W) = I31/2 + 2 I32 + 9 Riem^2 - 1008: constant curvature (t=0) and generic W", ok)
    # cubic contribution to c3 in BT (6.13): -21 ubar22 + 9 ubar21 - 2 (41 u31 + 31 u32) per xi3 = 84 + 81 - 165
    check("cubic term: net contribution to c3 = 84 + 81 - 165 = 0", -21 * R_(-1008, 252) + 9 * 9 - 2 * (41 * R_(1, 2) + 31 * 2) == 0)
    # anomalies of the A_{N-1} theory, eq:W2-ac20: a = 16/7 N^3 - 9/7 N, c = 4 N^3 - 3 N
    da, dc = R_(-9, 7) / R_(16, 7), R_(-3, 4)
    check("delta a/a = -xi0/12 = -9/16 and delta c/c = -xi0/12 + 16 xi2 = -3/4 (times N^-2)",
          -N2['xi0'] / 12 == da and -N2['xi0'] / 12 + 16 * N2['xi2'] == dc)
    # planar black brane of AdS_7: W^2 and L3(W), and the coefficients 100 and 330 of eq:W3-highT
    rr = sp.symbols('r', positive=True)
    xs = sp.symbols('y0:6')
    h = 1 - 1 / rr ** 6
    g = sp.diag(rr ** 2 * h, *[rr ** 2] * 5, 1 / (rr ** 2 * h))
    X = list(xs) + [rr]
    Rud = curvature(g, X)
    vals = {}
    for rv in (R_(3, 2), R_(5, 4)):
        F7 = frame_riemann(g, Rud, {rr: rv})
        Ric = ricci(F7)
        ein = all(sp.simplify(Ric[i, j] + (6 if i == j else 0)) == 0 for i in range(7) for j in range(7))
        W7 = F7 + P(7)
        vals[rv] = (ein, sp.simplify(sq(W7)), sp.simplify(L3user(W7)))
    ok = all(v[0] and v[1] == 600 / rv ** 12 and v[2] == 15840 / rv ** 18 for rv, v in vals.items())
    check("black brane (r0 = 1): Einstein, W^2 = 600/r^12, L3(W) = 15840/r^18 (r = 3/2, 5/4)", ok,
          "; ".join(f"r={rv}: Einstein {v[0]}, r^12 W^2 = {v[1] * rv ** 12}, r^18 L3 = {v[2] * rv ** 18}"
                    for rv, v in vals.items()))
    # f0 = -r0^6/(16 pi G) from s = r0^5/(4G), T = 3 r0/(2 pi); delta f = -(1/16 pi G) int_{r0}^oo r^5 Delta L
    k2 = sp.integrate(rr ** 5 * 600 / rr ** 12, (rr, 1, sp.oo))
    k3 = sp.integrate(rr ** 5 * 15840 / rr ** 18, (rr, 1, sp.oo)) / 4
    check("eq:W3-highT at d = 7: coefficients (d-2)^2 (d-3) = 100 of xi2 and k3 = 330 of xi3", k2 == 100 and k3 == 330)
    parts = [-N2['xi0'] / 12, 100 * N2['xi2'], 330 * N2['xi3'], 560640 * N2['xi4']]
    check("eq:W3-f7 split in units of 1/768: -432, -900, +990, +365, total 23",
          [p * 768 for p in parts] == [-432, -900, 990, 365] and sum(parts) * 768 == 23)
    fixed = -N2['xi0'] / 12 + 100 * N2['xi2'] + 330 * (-N2['xi2'] / 3)
    check("regrouped: a, c and (2,0) fix -xi0/12 - 10 xi2 = delta a/a - (5/8)(c - a)/a = -342/768; beyond them only "
          "the quartic +365/768", fixed * 768 == -342 and fixed == da - R_(5, 8) * (dc - da))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--sections', default='ABCDEFG',
                    help='run only these sections, e.g. --sections D,E,F (default: all; sections are independent)')
    run = set(ap.parse_args().sections.replace(',', '').upper())
    unknown = run - set('ABCDEFG')
    if unknown:
        ap.error('unknown sections %s' % ''.join(sorted(unknown)))
    for name, fn in (('A', section_A), ('B', section_B), ('C', section_C), ('D', section_D), ('E', section_E),
                     ('F', section_F), ('G', section_G)):
        if name in run:
            fn()
    if run != set('ABCDEFG'):
        print("\n(sections run: %s; the others were skipped)" % ''.join(sorted(run)))
    n, p = len(RESULTS), sum(RESULTS)
    print(f"\n{p}/{n} claims passed")
    sys.exit(0 if p == n else 1)


if __name__ == "__main__":
    main()
