#!/usr/bin/python3
"""fixed_charge_entropy.py -- A3^X8 in Sen's entropy function at fixed M2 charge: radial conservation against the density.

Regression script (PASS/FAIL claims, each with a control that must fail).  Exact throughout.  Independent of the
two baselines universal_twist.py and extremal_rn.py: it does not use scripts/fourd/cs.py (except in the cross-check
B1, which compares two implementations), the constants CS_UNIT and 73728, or Sen's prescription for the
Chern--Simons term.  Shared input: the uplift of scripts/fourd/geometry.py (checked here by the field equations),
the paper's X8, sign of A3^X8 and flux quantization.  The argument: eq:W2-Ndisp, eq:W2-Phi and app:W2-tests.

Conventions (the paper, app:conventions): S2 = (1/2k^2) int [R*1 - (1/2) G^*G - (1/6) A^G^G], S8 contains
-T_M2 int A^X8, 2k^2 T_M2 = (2 pi lp)^6, X8 = (2pi)^-4 [trR^4/192 - (trR^2)^2/768], eps_{0..10} = +1 in the
orthonormal frame, alpha ^ *beta = <alpha, beta> vol.  Varying A: d*G + G^G/2 + (2 pi lp)^6 X8 = 0 away from branes,
so J7 = *G + A^G/2 + (2 pi lp)^6 Y7 (dY7 = X8) is closed and N_Max(r) - Phi(r) is independent of r, with
N_Max = -(2 pi lp)^-6 int_X7 *G and Phi = int_X7 Y7, d Phi = Vol(X7) X8_{mu 4..10} e^mu.

Parts:
  A  conventions on the uplift (L = 1, S^7 of radius 2): 2k^2 T_M2 = (2 pi lp)^6; -(2 pi lp)^-6 int *G = N on the
     vacuum; d*G + G^G/2 = 0 at a generic dyonic point (control: -G^G/2).
  B  Phi by radial conservation, with an X8 evaluator of its own: cross-check with cs.py; F = 0 limit; Phi on the
     universal-twist near horizon and on dyonic and electric extremal near horizons, Phi = [(F^2)^2 + (F.F~)^2]/(12288 k).
  C  Sen's entropy function with a top form (exact sympy model): density counted once = horizon-Maxwell N with the
     density dropped; controls omit / twice; additive constant of Phi; dyonic discriminator (shifting every Maxwell
     charge to its horizon value is wrong when E != 0).
  D  comparison: the densities of universal_twist.py and extremal_rn.py, the field theory, the paper.
Run: OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/fixed_charge_entropy.py
"""
import itertools, random, sys, time
from fractions import Fraction as Fr
from math import lcm
from pathlib import Path
import numpy as np
import sympy as sp

FOURD = Path(__file__).resolve().parents[1] / 'fourd'
sys.path.insert(0, str(FOURD))
from geometry import (zeros, ETA4, X4, cp3_curvature, maxwell_jet_basis, weyl_basis_4d, Config, uplift,
                      eom_residuals, hodge4, raise4, perm_sign)

SIGNS = (1, 1, -1, 1)              # (sG, sT, sA, sJ) of scripts/fourd: a solution of the 11d field equations
ETA = [-1] + [1] * 10
K6 = list(range(4, 10))
NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def sgn_rel(seq, ref):
    """Sign of the permutation taking ref to seq (both sequences of the same distinct values)."""
    pos = {v: i for i, v in enumerate(ref)}
    return perm_sign([pos[v] for v in seq])


# ------------------------------------------------------------------ forms on the uplift
def hodge_G_component(G, T):
    """(*G)_T for a sorted 7-set T: (*b)_{b1..b7} = (1/4!) b^{a1..a4} eps_{a1..a4 b1..b7}, eps_{0..10} = +1."""
    U = tuple(sorted(set(range(11)) - set(T)))
    up = np.prod([ETA[u] for u in U])
    return G[U] * up * sgn_rel(U + tuple(T), tuple(range(11)))


def dstarG_plus(G, DG, c_gg):
    """max over sorted 8-sets S of |(d*G)_S + c_gg (G^G)_S|."""
    worst = 0
    for S in itertools.combinations(range(11), 8):
        ds = 0
        for i, s in enumerate(S):
            T = tuple(x for x in S if x != s)
            ds += (-1) ** i * hodge_G_component(DG[s], T)
        gg = 0
        for A in itertools.combinations(S, 4):
            B = tuple(x for x in S if x not in A)
            if G[A] != 0 and G[B] != 0:
                gg += sgn_rel(A + B, S) * G[A] * G[B]
        worst = max(worst, abs(ds + c_gg * gg))
    return worst


def x8_bracket(R, S, w4=Fr(1, 192), w22=Fr(1, 768)):
    """(2 pi)^4 X8_S = [trR^4/192 - (trR^2)^2/768]_S for the 8 frame indices S (in the given order), exactly.
    Curvature 2-form R^i_j = (1/2) R^i_{j ab} e^a e^b; built through the matrix-valued 4-forms (R^R)_U."""
    den = lcm(*[x.denominator for x in R.flat if x != 0] or [1])
    Ri = np.vectorize(lambda x: int(x * den), otypes=[object])(R)
    eta = np.array(ETA, dtype=object)
    Rm = {}
    for a, b in itertools.combinations(S, 2):
        Rm[a, b] = eta[:, None] * Ri[:, :, a, b]                  # (R_ab)^i_j
    M = {}
    for U in itertools.combinations(S, 4):
        tot = 0
        for P1 in itertools.combinations(U, 2):
            P2 = tuple(x for x in U if x not in P1)
            tot = tot + sgn_rel(P1 + P2, U) * Rm[P1].dot(Rm[P2])
        M[U] = tot
    tr4 = tr22 = 0
    for U1 in itertools.combinations(S, 4):
        U2 = tuple(x for x in S if x not in U1)
        s = sgn_rel(U1 + U2, tuple(S))
        tr4 += s * sum((M[U1] * M[U2].T).flat)
        tr22 += s * sum(np.diagonal(M[U1])) * sum(np.diagonal(M[U2]))
    return (w4 * tr4 - w22 * tr22) / den ** 4


VOL7_OVER_2PI4 = Fr(8, 3)          # Vol(S^7 of radius 2)/(2 pi)^4 = (2^7 pi^4/3)/(16 pi^4); divide by k on S^7/Z_k


def dPhi(R):
    """k d Phi_mu = k Vol(X7) X8_{mu 4..10} (frame components; e^4..e^10 orients X7)."""
    return [VOL7_OVER_2PI4 * x8_bracket(R, [m] + K6 + [10]) for m in X4]


def nh_point(E, B, K1, K2):
    """Lorentzian frame data of AdS2(K1) x Sigma(K2) with F_01 = E, F_23 = B (W from the Einstein equation)."""
    from geometry import ricci4
    F = zeros(4, 4)
    F[0, 1], F[1, 0], F[2, 3], F[3, 2] = E, -E, B, -B
    g = np.diag([Fr(x) for x in ETA4])
    Rp = zeros(4, 4, 4, 4)
    for blk, K in (((0, 1), K1), ((2, 3), K2)):
        for a, b, c, d in itertools.product(blk, repeat=4):
            Rp[a, b, c, d] = K * (g[a, c] * g[b, d] - g[a, d] * g[b, c])
    Ric = ricci4(F)
    Rs = sum(ETA4[m] * Ric[m, m] for m in X4)
    P = (Ric - Rs / 6 * g) / 2
    W = Rp.copy()
    for a, b, c, d in itertools.product(X4, repeat=4):
        W[a, b, c, d] -= g[a, c] * P[b, d] - g[a, d] * P[b, c] - g[b, c] * P[a, d] + g[b, d] * P[a, c]
    return W, F


def invariants(F):
    Fu, Fd = raise4(F), raise4(hodge4(F))
    P = sum(F[a, b] * Fu[a, b] for a in X4 for b in X4)
    Q = sum(F[a, b] * Fd[a, b] for a in X4 for b in X4)
    return P, Q


def phi_line(F, rng, npts=5):
    """k Phi(F) with Phi(0) = 0, by integrating d Phi along s F, s in [0,1]: at each s a random Weyl tensor and a
    random Maxwell jet T; k d Phi = Phi_P dP + Phi_Q dQ solved exactly (4 equations, 2 unknowns); d(k Phi)/ds fitted
    by c1 s + c3 s^3 + c5 s^5 + c7 s^7 on s = 1..4, checked at s = 5.  Returns (k Phi, exact, fit_ok)."""
    Tb, Wb = maxwell_jet_basis(), weyl_basis_4d()
    P0, Q0 = invariants(F)
    vals, exact = [], True
    for s in range(1, npts + 1):
        Fs = F * s
        Wx = sum((Fr(rng.randint(-3, 3)) * b for b in Wb), zeros(4, 4, 4, 4))
        Tx = sum((Fr(rng.randint(-3, 3)) * b for b in Tb), zeros(4, 4, 4))
        Rx, _, _, _ = uplift(Config(Wx, Fs, Tx, cp3_curvature(), *SIGNS))
        dP = dPhi(Rx)
        Fsu, Fsd = raise4(Fs), raise4(hodge4(Fs))
        gP = [2 * sum(Fsu[a, b] * Tx[c, a, b] for a in X4 for b in X4) for c in X4]
        gQ = [2 * sum(Fsd[a, b] * Tx[c, a, b] for a in X4 for b in X4) for c in X4]
        Mx = sp.Matrix([[gP[c], gQ[c]] for c in X4])
        sol = Mx.solve_least_squares(sp.Matrix(dP))
        exact &= all(x == 0 for x in (Mx * sol - sp.Matrix(dP)))
        vals.append(Fr(str(sol[0] * 2 * s * P0 + sol[1] * 2 * s * Q0)))
    V = sp.Matrix([[Fr(s) ** j for j in (1, 3, 5, 7)] for s in range(1, 5)])
    c = V.solve(sp.Matrix(vals[:4]))
    fit_ok = sum(c[i] * 5 ** j for i, j in enumerate((1, 3, 5, 7))) == vals[4]
    return Fr(str(c[0] / 2 + c[1] / 4 + c[2] / 6 + c[3] / 8)), exact, fit_ok


# ------------------------------------------------------------------ A. conventions
def part_A():
    lp, L, N, k, pi = sp.symbols('l_p L N k pi', positive=True)
    two_k2, T_M2 = (2 * pi) ** 8 * lp ** 9, 1 / ((2 * pi) ** 2 * lp ** 3)
    claim('A1 2 kappa^2 T_M2 = (2 pi lp)^6, so the variation of S2 - T_M2 int A^X8 gives d*G + G^G/2 + (2 pi lp)^6 X8 = 0',
          sp.simplify(two_k2 * T_M2 - (2 * pi * lp) ** 6) == 0)
    # vacuum: G = 3 vol4 (L = 1): (*G)_{4..10} from the component formula
    G = zeros(11, 11, 11, 11)
    for p in itertools.permutations(range(4)):
        G[p] = Fr(3 * perm_sign(p))
    starG = hodge_G_component(G, tuple(range(4, 11)))
    vol7 = 2 ** 7 * sp.pi ** 4 / (3 * k)                       # S^7/Z_k of radius 2
    lp6 = sp.solve(sp.Eq(2 ** 6, 32 * sp.pi ** 2 * k * N * lp ** 6), lp ** 6)[0]   # (2L)^6 = 32 pi^2 k N lp^6
    Nmax = sp.simplify(-sp.Rational(starG.numerator, starG.denominator) * vol7 / ((2 * sp.pi) ** 6 * lp6))
    claim('A2 vacuum: *vol4 = -vol7, so N_Max = -(2 pi lp)^-6 int_X7 *G = N with (2L)^6 = 32 pi^2 k N lp^6',
          starG == -3 and sp.simplify(Nmax - N) == 0, (starG, Nmax))
    # generic dyonic point: random W, F with F.F~ != 0, random Maxwell jet
    rng = random.Random(20261215)
    Wb, Tb = weyl_basis_4d(), maxwell_jet_basis()
    W = sum((Fr(rng.randint(-2, 2)) * b for b in Wb), zeros(4, 4, 4, 4))
    T = sum((Fr(rng.randint(-2, 2)) * b for b in Tb), zeros(4, 4, 4))
    F = zeros(4, 4)
    for (a, b), v in zip(itertools.combinations(X4, 2), (1, -2, 1, 3, -1, 2)):
        F[a, b], F[b, a] = Fr(v), -Fr(v)
    P, Q = invariants(F)
    R, Gx, DG, _ = uplift(Config(W, F, T, cp3_curvature(), *SIGNS))
    ein, mx = eom_residuals(R, Gx, DG)
    ok_eom = all(x == 0 for x in ein.flat) and all(x == 0 for x in mx.flat)
    r_plus, r_minus = dstarG_plus(Gx, DG, Fr(1, 2)), dstarG_plus(Gx, DG, Fr(-1, 2))
    claim('A3 generic dyonic point (F.F~ = %s): the uplift solves the field equations, and d*G + G^G/2 = 0 on all 165 '
          'components with alpha^*beta = <alpha,beta> vol, eps_{0..10} = +1 (the orientation of the frame)' % Q,
          ok_eom and Q != 0 and r_plus == 0, 'residual %s' % r_plus)
    claim('A3c control: d*G - G^G/2 does not vanish (the orientation is not reversed)', r_minus != 0, r_minus)
    return R


# ------------------------------------------------------------------ B. Phi by radial conservation
def part_B(Rgen):
    import cs
    S1 = [1] + K6 + [10]
    S2 = [0, 2] + K6
    xi1 = cs.xi_component(Rgen, S1)
    xi2 = cs.xi_component(Rgen, S2)
    b1, b2 = x8_bracket(Rgen, S1), x8_bracket(Rgen, S2)
    conv = Fr(16 * -768, 40320)
    claim('B1 two implementations of X8 at the generic point: A[Xi]_S (cs.py) = (16/8!)(-768)(2 pi)^4 X8_S on '
          'S = (1,4..10) and (0,2,4..9), non-zero', xi1 == conv * b1 and xi2 == conv * b2 and b1 != 0 and b2 != 0,
          (b1, b2))
    claim('B1c control: weight 1/768 -> 1/767 of (trR^2)^2 breaks it',
          xi1 != conv * x8_bracket(Rgen, S1, w22=Fr(1, 767)) or xi2 != conv * x8_bracket(Rgen, S2, w22=Fr(1, 767)))
    rng = random.Random(1234)
    Wb, Tb = weyl_basis_4d(), maxwell_jet_basis()
    # F = 0: X8 pointwise zero on AdS4 x S^7; dPhi = 0 for any Weyl tensor and jet
    R0, _, _, _ = uplift(Config(zeros(4, 4, 4, 4), zeros(4, 4), zeros(4, 4, 4), cp3_curvature(), *SIGNS))
    W = sum((Fr(rng.randint(-3, 3)) * b for b in Wb), zeros(4, 4, 4, 4))
    T = sum((Fr(rng.randint(-3, 3)) * b for b in Tb), zeros(4, 4, 4))
    Rw, _, _, _ = uplift(Config(W, zeros(4, 4), T, cp3_curvature(), *SIGNS))
    claim('B2 F = 0 limit: X8_{mu 4..10} = X8_{mu nu 4..9} = 0 on AdS4 x S^7, and d Phi = 0 at F = 0 for a random '
          'Weyl tensor and Maxwell jet; so Phi(F = 0) = 0 fixes the constant and Phi(infinity) = 0',
          all(x == 0 for x in dPhi(R0)) and x8_bracket(R0, [0, 1] + K6) == 0 and all(x == 0 for x in dPhi(Rw)))
    out = {}
    # configurations: universal twist AdS2(-4) x H2(-2), |F_23| = 2; extremal RN r = 1: dyonic (q,p) = (16/5,12/5),
    # electric q = 4, magnetic p = 4 (v1 = r^2/(1+6r^2) = 1/7, Sigma = S^2 of radius 1, E = q, B = p)
    confs = {'UT': (Fr(0), Fr(2), Fr(-4), Fr(-2)), 'D1': (Fr(16, 5), Fr(12, 5), Fr(-7), Fr(1)),
             'E1': (Fr(4), Fr(0), Fr(-7), Fr(1)), 'M1': (Fr(0), Fr(4), Fr(-7), Fr(1))}
    for name, (E, B, K1, K2) in confs.items():
        W, F = nh_point(E, B, K1, K2)
        R, G, DG, _ = uplift(Config(W, F, zeros(4, 4, 4), cp3_curvature(), *SIGNS))
        ein, mx = eom_residuals(R, G, DG)
        ok = all(x == 0 for x in ein.flat) and all(x == 0 for x in mx.flat)
        d0 = dPhi(R)
        kPhi, exact, fit_ok = phi_line(F, rng)
        P, Q = invariants(F)
        out[name] = dict(E=E, B=B, kPhi=kPhi, P=P, Q=Q)
        claim('B3 %s near horizon (E = %s, B = %s): uplift solves the field equations, d Phi = 0 there, Phi from '
              'the line integral exact (random W, T) with fit checked: k Phi_h = %s' % (name, E, B, kPhi),
              ok and all(x == 0 for x in d0) and exact and fit_ok)
        claim('B4 %s: k Phi_h = [(F^2)^2 + (F.F~)^2]/12288 (F^2 = %s, F.F~ = %s)' % (name, P, Q),
              kPhi == (P * P + Q * Q) / 12288)
    claim('B5 universal twist: N_Max(r_h) - N_Max(infinity) = Phi_h = +1/(192 k): the horizon sees a larger M2 flux',
          out['UT']['kPhi'] == Fr(1, 192))
    claim('B5c control: Phi_h with the opposite sign of A3^X8 would be -1/(192 k) != the computed value',
          -out['UT']['kPhi'] != out['UT']['kPhi'])
    return out


# ------------------------------------------------------------------ C. Sen's entropy function with a top form
def part_C():
    """f0 = v1 v2 [R - F^2/4 - f^2/48 + c0] on AdS2(v1) x S2(v2), F = e dr^dt + p vol(S2), top form f = e_N (frame
    e_N/(v1 v2)); correction (rep B, gauge invariant) df = -eps Phi(F) e_N with Phi = (F^2)^2 + (F.F~)^2.
    Rep A = -eps a_N ^ d Phi vanishes on the ansatz (d Phi = 0) but is not a function of field strengths."""
    v1, v2, e, eN, p, c0, eps, c = sp.symbols('v1 v2 e e_N p c0 epsilon c')
    f0 = -2 * v2 + 2 * v1 + c0 * v1 * v2 + e ** 2 * v2 / (2 * v1) - p ** 2 * v1 / (2 * v2) + eN ** 2 / (2 * v1 * v2)
    Ef, Bf = e / v1, p / v2
    Phi = (2 * (Bf ** 2 - Ef ** 2)) ** 2 + 16 * Ef ** 2 * Bf ** 2
    X = [v1, v2, e, eN]

    def entropy(f, q, qN, x0, order1=True):
        """E = ext 2 pi (e q + e_N q_N - f) at fixed (q, q_N), to first order in eps about the leading point x0."""
        Ent = 2 * sp.pi * (e * q + eN * qN - f)
        x1 = sp.symbols('x1:5')
        sub = {X[i]: x0[X[i]] + eps * x1[i] for i in range(4)}
        grad = [sp.diff(Ent, xx).subs(sub) for xx in X]
        g0 = [sp.simplify(gr.subs(eps, 0)) for gr in grad]
        assert all(x == 0 for x in g0), g0
        g1 = [sp.diff(gr, eps).subs(eps, 0) for gr in grad]
        s1 = sp.solve(g1, x1, dict=True)[0]
        Ev = Ent.subs(sub)
        return sp.nsimplify(sp.simplify(Ev.subs(eps, 0))), sp.simplify(sp.diff(Ev, eps).subs(eps, 0).subs(s1))

    results = {}
    # leading points: v1 = v2 = 1, c0 = 2, e_N = 2; e^2 + p^2 = 4 (constraint of the attractor equations)
    for name, (e0, p0) in {'magnetic': (0, 2), 'dyonic': (sp.Rational(8, 5), sp.Rational(6, 5)),
                           'electric': (2, 0)}.items():
        fx = f0.subs({c0: 2, p: p0})
        x0 = {v1: 1, v2: 1, e: e0, eN: 2}
        q0, qN0 = sp.diff(fx, e).subs(x0), sp.diff(fx, eN).subs(x0)
        dfB = -eps * Phi.subs(p, p0) * eN
        Phi0, ePhie0 = Phi.subs(p, p0).subs(x0), (e * sp.diff(Phi.subs(p, p0), e)).subs(x0)
        E0, d_B = entropy(fx + dfB, q0, qN0, x0)                          # rep B at the conserved charges
        _, d_A = entropy(fx, q0, qN0, x0)                                 # rep A, Sen at the same q_N: term omitted
        _, d_Ahor = entropy(fx, q0, qN0 + eps * Phi0, x0)                 # rep A at the horizon Maxwell N
        _, d_twice = entropy(fx + dfB, q0, qN0 + eps * Phi0, x0)          # density and horizon N together
        _, d_all = entropy(fx, q0 + eps * eN.subs(x0) * sp.diff(Phi.subs(p, p0), e).subs(x0),
                           qN0 + eps * Phi0, x0)                          # every Maxwell charge at its horizon value
        _, d_c = entropy(fx - eps * (Phi.subs(p, p0) + c) * eN, q0, qN0 - eps * c, x0)   # constant c in Phi
        sen = sp.simplify(-2 * sp.pi * dfB.subs(x0) / eps)
        results[name] = dict(d_B=d_B, d_A=d_A, d_Ahor=d_Ahor, d_twice=d_twice, d_all=d_all, d_c=d_c, sen=sen,
                             Phi0=Phi0, ePhie0=ePhie0)
        claim('C1 %s: rep B, Sen at the conserved charges: dE = -2 pi df at the leading point = 2 pi e_N Phi_h '
              '(explicit first-order extremum, E0 = %s)' % (name, E0), sp.simplify(d_B - sen) == 0 and d_B != 0, d_B)
        claim('C2 %s: rep A at the horizon Maxwell charge N_P + Phi_h, no density = rep B (counted once)' % name,
              sp.simplify(d_Ahor - d_B) == 0)
        claim('C2c %s controls: rep A at N_P omits it (dE = %s); density plus horizon N counts it twice (%s)'
              % (name, d_A, sp.simplify(d_twice / d_B)), d_A == 0 and sp.simplify(d_twice - 2 * d_B) == 0)
        claim('C3 %s: Phi -> Phi + c with N_P -> N_P - c leaves the entropy unchanged (the constant of Phi labels '
              'which charge is called N)' % name, sp.simplify(d_c - d_B) == 0)
        ratio = sp.simplify(d_all / d_B)
        claim('C4 %s: shifting every Maxwell charge to its horizon value gives dE_all/dE_B = 1 + e dPhi/de / Phi '
              '= %s' % (name, ratio), sp.simplify(ratio - 1 - ePhie0 / Phi0) == 0)
    claim('C4b discriminator: magnetic ratio 1 (both rules agree); dyonic 89/25 and electric 5 (they differ): only the '
          'M2 charge is shifted, the graviphoton charge of rep B is already the conserved one',
          [sp.simplify(results[n]['d_all'] / results[n]['d_B']) for n in ('magnetic', 'dyonic', 'electric')]
          == [1, sp.Rational(89, 25), 5])
    return results


# ------------------------------------------------------------------ D. comparison
def part_D(B):
    k, n = sp.symbols('k n', positive=True)
    kPhi = B['UT']['kPhi']
    # the code's potential phi (scripts/fourd/cs.py): Y1 = d phi with Y1 = A[Xi]_{mu 4..10}
    #   = (16/8!)(-768)(2 pi)^4 X8_{mu 4..10}  ->  phi = (16/8!)(-768)(2pi)^4/Vol(X7) Phi = -(4k/35) Phi
    conv = Fr(16 * -768, 40320) / VOL7_OVER_2PI4
    claim('D1 normalization: 3!.16.768 (2 pi)^4 b1 = 1 with b1 = 1/((2 pi)^4 3^2 2^13), so b1 T_M2 int eps C Xi = '
          '-T_M2 int C^X8; phi_code = -(4k/35) Phi', Fr(6 * 16 * 768, 9 * 2 ** 13) == 1 and conv == Fr(-4, 35))
    phi_code = conv * kPhi
    claim('D2 universal twist: phi_code = -(4/35)(1/192) = -1/1680 (= universal_twist.py C2b)', phi_code == Fr(-1, 1680))
    dens = -Fr(6 * 40320) * phi_code * 4 / 73728               # Lambda of the density 3!8! phi d omega~, d omega~ = 4
    charge = Fr(3, 2) * kPhi                                   # Lambda = k N dS/S0 = (3/2) k dN for S0 ~ N^{3/2}
    claim('D3 universal twist: density route (code) Lambda = %s = charge route (3/2) k Phi_h = %s: counted once'
          % (dens, charge), dens == charge == Fr(1, 128))
    loc, ex, ft = Fr(-65, 32), Fr(-5, 128), Fr(-33, 16)       # universal_twist.py D2, C4, A2 (baselines)
    tot = {'once': loc + charge + ex, 'omit': loc + ex, 'twice': loc + 2 * charge + ex, 'CS sign reversed': loc - charge - ex}
    claim('D4 Lambda = -65/32 + 1/128 - 5/128 = -33/16 = field theory; controls omit %s, twice %s, reversed sign %s'
          % (tot['omit'], tot['twice'], tot['CS sign reversed']),
          tot['once'] == ft and all(v != ft for kk, v in tot.items() if kk != 'once'))
    # dyonic extremal RN (extremal_rn.py units): r = 1, v1 = 1/7; Sen: dS = -(pi n/13824) v1 r^2 L,
    # 1/G = (4/3) k N n; charge route at fixed (Q = q/4G, p): dS/dN = (3 pi/(2 N G)) [r^2 - q^2/(2(1+6r^2))]
    for name, (q, pm) in {'D1': (Fr(16, 5), Fr(12, 5)), 'E1': (Fr(4), Fr(0)), 'M1': (Fr(0), Fr(4))}.items():
        r = 1
        v1 = Fr(r * r, 1 + 6 * r * r)
        F2 = 2 * (pm ** 2 - q ** 2) / r ** 4
        dom = 3 + F2 / 8
        L_phi = 6 * 40320 * conv * B[name]['kPhi'] * dom
        dS_density = -sp.pi * n / 13824 * v1 * r * r * L_phi
        N = sp.Symbol('N', positive=True)
        dS_charge = sp.Rational(3, 2) * sp.pi / N * (sp.Rational(4, 3) * k * N * n) * (r * r - q * q / (2 * (1 + 6 * r * r))) \
            * B[name]['kPhi'] / k
        claim('D5 %s extremal RN (q, p) = (%s, %s): code density -(pi n/13824) v1 r^2 L_phi = dS/dN|_(Q,p) Phi_h '
              '(the M2 charge alone shifted; L_phi = %s)' % (name, q, pm, L_phi), sp.simplify(dS_density - dS_charge) == 0,
              sp.simplify(dS_density / (sp.pi * n)))
    claim('D6 app:W2-tests: term beyond the Page charge -1/(192k) = -Phi_h in B units (B = -(2/3)Lambda/k)',
          -Fr(2, 3) * charge == -kPhi == Fr(-1, 192))
    claim('D7 an earlier coefficient 2^-15 [(F^2)^2 + (F.F~)^2], not that of eq:W2-Phi: inconsistent with the computed '
          '1/12288 (ratio 8/3) and with app:W2-tests (2^-15 64 = 1/512 != 1/192)', Fr(1, 2 ** 15) != Fr(1, 12288) and Fr(1, 12288) / Fr(1, 2 ** 15) == Fr(8, 3))


def main():
    t0 = time.time()
    print('A. conventions'); Rgen = part_A()
    print('B. Phi by radial conservation'); B = part_B(Rgen)
    print('C. Sen with a top form'); part_C()
    print('D. comparison'); part_D(B)
    print('%d passed, %d failed, %.0f s' % (NPASS, NFAIL, time.time() - t0))
    sys.exit(1 if NFAIL else 0)


if __name__ == '__main__':
    main()
