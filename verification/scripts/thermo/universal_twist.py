#!/usr/bin/python3
"""universal_twist.py -- the BPS black hole of the universal twist on AdS4 x S^7/Z_k at order N^{1/2}.

Regression script (PASS/FAIL claims, each with a control that must fail).  Exact throughout.

Units.  S0 = (g-1) (pi sqrt(2k)/3) N^{3/2} is the two-derivative entropy, n = N^{1/2}/sqrt(2k), and
    Lambda = k N dS/S0 + (3/2)(k^2-1)/24 = -(3/2) k [B - (k - 1/k)/24]
with dS the N^{1/2} term of the entropy and B the effective shift in S0 ~ (N-B)^{3/2}; the second term
removes the charge shift (k-1/k)/24 of A3^X8 on S^7/Z_k.  For a constant 11d density L (units of the
local Lagrangian of scripts/fourd, in which the Freund--Rubin constant is 31104) on the near-horizon
uplift, Sen's entropy function gives Lambda = -L/73728 (claim B2).

Parts (default A--C; --slow adds D):
  A  field theory: Bobev--Hong--Reys 2210.09318v4 (5.6), from the all-order twisted index (4.44), (4.36)
     at the universal twist (4.29), (4.30): Lambda_FT = -33/16, independent of k; = the RN row of eq:W2-BCsaddles.
  B  near-horizon AdS2 x H2 (radii^2 1/4, 1/2, |F_23| = 2) of R + 6 - F^2/4; BCHR density 152064, the
     D-term (eq:W2-LD) vanishes pointwise; normalization of Lambda.
  C  A3^X8 on the uplift (scripts/fourd/cs.py): Y1 = d phi with phi = -P^2/107520 exactly on the magnetic
     line (P = F_ab F^ab, all orders), *F^Y2 = 1/42; densities -576 (phi d omega~, "Page") and +2880
     (exact part): Lambda shifts +1/128 and -5/128; T_eff = k dN_eff = -1/192 + 5/192 = 1/48.
  D  (--slow; 113 s in all, 1.7 GB; A--C alone 47 s, 0.1 GB) the whole local action at the near-horizon point mod 4 primes: 149760, Lambda_local = -65/32;
     local + A3^X8 = 152064 = BCHR, Lambda = -33/16 = Lambda_FT.
Run: OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/universal_twist.py [--slow]
"""
import itertools, random, sys, time
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np
import sympy as sp

FOURD = Path(__file__).resolve().parents[1] / 'fourd'
sys.path.insert(0, str(FOURD))
from geometry import (zeros, ETA4, X4, ricci4, riemann4, cp3_curvature, maxwell_jet_basis, weyl_basis_4d,
                      Config, uplift, eom_residuals, hodge4, raise4)
import cs

SIGNS = (1, 1, -1, 1)            # (sG, sT, sA, sJ), as scripts/fourd/points.py
CS_UNIT = 6 * 40320              # 3! 8!, as scripts/fourd/fit.py
NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


# ------------------------------------------------------------------ A. field theory
def part_A():
    N, k, g = sp.symbols('N k g', positive=True)
    D = [sp.Rational(1, 2)] * 4                      # Delta^* (4.29)
    nf = [(1 - g) / 2] * 4                           # n^* on Sigma_g: sum n_a = 2(1-g)  (4.30), (4.2)

    def logZ(ca_scale=1):
        Nh = N - k / 24 + sum(1 / d for d in D) / (12 * k)                        # (4.36a)
        prodD = D[0] * D[1] * D[2] * D[3]
        c = [ca_scale * sp.Mul(*[D[a] + D[b] for b in range(4) if b != a]) / (8 * prodD)
             * sum(D[b] for b in range(4) if b != a) for a in range(4)]          # (4.36b)
        return -sp.pi * sp.sqrt(2 * k * prodD) / 3 * sum(nf[a] / D[a] * (Nh ** sp.Rational(3, 2)
                                                                           - c[a] / k * Nh ** sp.Rational(1, 2))
                                                         for a in range(4))   # (4.44), without log and constant

    def coeffs(expr):
        x = sp.symbols('x', positive=True)          # N = x^2, expand at large x
        e = sp.series(expr.subs(N, x ** 2), x, sp.oo, 3).removeO()
        e = sp.expand(e)
        return sp.simplify(e.coeff(x, 3)), sp.simplify(e.coeff(x, 1))

    c32, c12 = coeffs(logZ())
    bhr32 = (g - 1) * sp.pi * sp.sqrt(2 * k) / 3
    bhr12 = -(g - 1) * sp.pi * (k ** 2 + 32) / (24 * sp.sqrt(2 * k))           # 2210.09318 (5.6)
    claim('A1 twisted index (4.44) at the universal twist gives BHR (5.6), N^{3/2} and N^{1/2}',
          sp.simplify(c32 - bhr32) == 0 and sp.simplify(c12 - bhr12) == 0)
    S0 = bhr32 * N ** sp.Rational(3, 2)
    Lam = sp.simplify(k * N * bhr12 * sp.sqrt(N) / S0 + sp.Rational(3, 2) * (k ** 2 - 1) / 24)
    claim('A2 Lambda_FT = -33/16, independent of k and g', Lam == sp.Rational(-33, 16), Lam)
    _, c12bad = coeffs(logZ(ca_scale=sp.Rational(2, 3)))
    Lbad = sp.simplify(k * N * c12bad * sp.sqrt(N) / S0 + sp.Rational(3, 2) * (k ** 2 - 1) / 24)
    claim('A3 control: c_a -> (2/3) c_a in (4.36b) changes Lambda_FT', Lbad != sp.Rational(-33, 16), Lbad)
    # the same number from the RN row of eq:W2-BCsaddles: B = k/24 - 2/(3k) + chi/(k F), F_RN = 1-g, chi_RN = 2(1-g)
    B = k / 24 - sp.Rational(2, 3) / k + 2 * (1 - g) / (k * (1 - g))
    LamB = sp.simplify(-sp.Rational(3, 2) * k * (B - (k - 1 / k) / 24))
    claim('A4 eq:W2-BCsaddles (RN row): B = k/24 + 4/(3k) and Lambda = -33/16',
          sp.simplify(B - k / 24 - sp.Rational(4, 3) / k) == 0 and LamB == sp.Rational(-33, 16))
    n = sp.sqrt(N) / sp.sqrt(2 * k)
    dSrest = sp.simplify(bhr12 * sp.sqrt(N) + (g - 1) * sp.pi * n * (k ** 2 - 1) / 24)
    claim('A5 entropy after the charge shift: (11/8) pi n (1-g) = -I of the twisted-index row (-11/8 pi n (1-g))',
          sp.simplify(dSrest - sp.Rational(11, 8) * sp.pi * n * (1 - g)) == 0)
    return k, N, g


# ------------------------------------------------------------------ B. near-horizon geometry, BCHR, D-term
def product_riemann(K1, K2, eta):
    g = np.diag([Fr(x) for x in eta])
    R = zeros(4, 4, 4, 4)
    for blk, K in (((0, 1), K1), ((2, 3), K2)):
        for a, b, c, d in itertools.product(blk, repeat=4):
            R[a, b, c, d] = K * (g[a, c] * g[b, d] - g[a, d] * g[b, c])
    return R


def nh_data(f=2):
    """Lorentzian frame data (W, F, T) of AdS2(K=-4) x H2(K=-2) with F_23 = f; T = 0."""
    F = zeros(4, 4)
    F[2, 3], F[3, 2] = Fr(f), -Fr(f)
    Rp = product_riemann(Fr(-4), Fr(-2), ETA4)
    Ric = ricci4(F)
    Rs = sum(ETA4[m] * Ric[m, m] for m in X4)
    P = (Ric - Rs / 6 * np.diag([Fr(x) for x in ETA4])) / 2
    g = np.diag([Fr(x) for x in ETA4])
    W = Rp.copy()
    for a, b, c, d in itertools.product(X4, repeat=4):
        W[a, b, c, d] -= g[a, c] * P[b, d] - g[a, d] * P[b, c] - g[b, c] * P[a, d] + g[b, d] * P[a, c]
    return W, F, zeros(4, 4, 4), (riemann4(W, F) == Rp).all()


def part_B():
    # B1: the attractor values from R_ab = -3 g_ab + T_ab/2, F = P vol(Sigma_unit), P = kappa = -1
    v1, v2, f = sp.symbols('v1 v2 f', positive=True)
    sol = sp.solve([sp.Eq(1 / v1, 3 + f ** 2 / 4), sp.Eq(1 / v2, 3 - f ** 2 / 4), sp.Eq(f, 1 / v2)], [v1, v2, f],
                   dict=True)
    claim('B1 near-horizon: v1 = 1/4, v2 = 1/2, |F_23| = 2 (unique positive solution)',
          sol == [{v1: sp.Rational(1, 4), v2: sp.Rational(1, 2), f: 2}], sol)
    W, F, T, ok = nh_data()
    R, G, DG, _ = uplift(Config(W, F, T, cp3_curvature(), *SIGNS))
    ein, mx = eom_residuals(R, G, DG)
    claim('B1b uplift solves the 11d field equations exactly; R4 = product of constant curvatures',
          ok and all(x == 0 for x in ein.flat) and all(x == 0 for x in mx.flat))
    sG, sT, sA, sJ = SIGNS
    R2, G2, DG2, _ = uplift(Config(W, F, T, cp3_curvature(), sG, sT, -sA, sJ))
    ein2, mx2 = eom_residuals(R2, G2, DG2)
    claim('B1c control: sA -> -sA violates the 11d Maxwell equation', any(x != 0 for x in mx2.flat))

    # Euclidean invariants (H2 x H2 with the same F): BCHR density and the D-term
    d = range(4)
    Re = sp.MutableDenseNDimArray.zeros(4, 4, 4, 4)
    for blk, K in (((0, 1), -4), ((2, 3), -2)):
        for a, b, c, e in itertools.product(blk, repeat=4):
            Re[a, b, c, e] = K * (int(a == c and b == e) - int(a == e and b == c))
    Fe = sp.zeros(4, 4)
    Fe[2, 3], Fe[3, 2] = 2, -2
    Ric = sp.Matrix(4, 4, lambda a, b: sum(Re[c, a, c, b] for c in d))
    Rs = sum(Ric[a, a] for a in d)
    F2 = sum(Fe[a, b] ** 2 for a in d for b in d)
    Tst = sp.Matrix(4, 4, lambda a, b: sum(Fe[a, c] * Fe[b, c] for c in d) - sp.Rational(1, 4) * int(a == b) * F2)
    E = sum(Re[i] ** 2 for i in itertools.product(d, repeat=4)) - 4 * sum(Ric[a, b] ** 2 for a in d for b in d) + Rs ** 2
    LB = -2160 * (24 + F2) + 3456 * E
    claim('B2a BCHR on-shell density alpha(24+F^2) + beta E (alpha=-2160, beta=3456): 24+F^2 = 32, E = 64, L = 152064',
          (24 + F2, E, LB) == (32, 64, 152064))
    # normalization: dZ_local = pi n int sqrt(g) L / (3456 * 32 pi^2) (round sphere: a0 = 31104 -> kB = 3/8)
    n, gg, kk, NN = sp.symbols('n g k N', positive=True)
    dZ = lambda L, vol: sp.pi * n * vol * L / (3456 * 32 * sp.pi ** 2)
    kB_sphere = sp.simplify(dZ(31104, 4 * sp.pi ** 2 / 3) / (sp.pi * n))
    vol_nh = (-2 * sp.pi * sp.Rational(1, 4)) * (sp.Rational(1, 2) * 4 * sp.pi * (gg - 1))   # Sen: AdS2 regularized
    Lsym = sp.symbols('L')
    S0 = (gg - 1) * sp.Rational(2, 3) * kk * NN * sp.pi * n                                  # = (g-1) pi sqrt(2k)/3 N^{3/2}
    LamL = sp.simplify(kk * NN * dZ(Lsym, vol_nh) / S0)
    claim('B2 normalization: round-sphere constant 31104 gives kB = 3/8, and Lambda = -L/73728 on the near horizon',
          kB_sphere == sp.Rational(3, 8) and sp.simplify(LamL + Lsym / 73728) == 0, (kB_sphere, LamL))
    # Sen's entropy function reproduces the Euler term of the Euclidean saddle: beta int E = 32 pi^2 beta chi
    claim('B2b Sen check: beta E on the near horizon = 32 pi^2 beta chi(Sigma) (= the Euclidean RN value)',
          sp.simplify(dZ(64, vol_nh) - dZ(1, 32 * sp.pi ** 2 * 2 * (1 - gg))) == 0)
    claim('B3 BCHR gives Lambda = -33/16 = Lambda_FT', sp.Rational(-152064, 73728) == sp.Rational(-33, 16))

    def dual2(X):
        return sp.Matrix(4, 4, lambda a, b: sp.Rational(1, 2) * sum(sp.LeviCivita(a, b, c, e) * X[c, e] for c in d for e in d))
    P = (Ric - Rs / 6 * sp.eye(4)) / 2
    W4 = sp.MutableDenseNDimArray.zeros(4, 4, 4, 4)
    for a, b, c, e in itertools.product(d, repeat=4):
        W4[a, b, c, e] = Re[a, b, c, e] - (int(a == c) * P[b, e] - int(a == e) * P[b, c] - int(b == c) * P[a, e] + int(b == e) * P[a, c])
    Wd = sp.MutableDenseNDimArray.zeros(4, 4, 4, 4)
    for a, b, c, e in itertools.product(d, repeat=4):
        Wd[a, b, c, e] = sp.Rational(1, 2) * sum(sp.LeviCivita(a, b, x, y) * W4[x, y, c, e] for x in d for y in d)
    Wp, Wm = (W4 + Wd) / 2, (W4 - Wd) / 2
    Fp, Fm = (Fe + dual2(Fe)) / 2, (Fe - dual2(Fe)) / 2
    dot2 = lambda A, B: sum(A[a, b] * B[a, b] for a in d for b in d)
    dotW = lambda A, B: sum(A[i] * B[i] for i in itertools.product(d, repeat=4))
    WF = lambda Wx, Fx: sp.Matrix(4, 4, lambda a, b: sum(Wx[a, b, c, e] * Fx[c, e] for c in d for e in d))
    FWF = lambda Fx, Wx: dot2(Fx, WF(Wx, Fx))
    A, Ab = dot2(Fp, Fp), dot2(Fm, Fm)

    def LD(c1536=1536):   # eq:W2-LD; every term with a derivative vanishes on the homogeneous near horizon
        return (96 * (dotW(Wp, Wp) - 6 * A) * (dotW(Wm, Wm) - 6 * Ab) + c1536 * A * Ab
                + 384 * (Ab * FWF(Fp, Wp) + A * FWF(Fm, Wm)) + 192 * FWF(Fm, Wm) * FWF(Fp, Wp)
                - 192 * sum(WF(Wm, Fm)[m, r] * WF(Wp, Fp)[q, r] * Tst[m, q] for m in d for q in d for r in d))
    claim('B4 D-term vanishes pointwise on the near horizon (W+.W+ = 6 F+.F+ = 24)', LD() == 0 and dotW(Wp, Wp) == 6 * A,
          (dotW(Wp, Wp), A))
    claim('B5 control: 1536 -> 1537 in eq:W2-LD gives a non-zero density', LD(1537) != 0)


# ------------------------------------------------------------------ C. A3 ^ X8
def part_C():
    sG, sT, sA, sJ = SIGNS
    W, F, T, _ = nh_data()
    R, G, DG, _ = uplift(Config(W, F, T, cp3_curvature(), *SIGNS))
    Y1, sY2, dom = cs.pieces(R, F, sG, sT, sA)
    claim('C1 near horizon: Y1 = 0, d omega~ = 3 + F^2/8 = 4, *F^Y2 = 1/42',
          all(y == 0 for y in Y1) and dom == 4 and sY2 == Fr(1, 42), (Y1, dom, sY2))
    # phi on the magnetic line, from Y1 = d phi = Phi_P dP + Phi_Q dQ at points with T != 0, any W
    Tb, Wb = maxwell_jet_basis(), weyl_basis_4d()
    rng = random.Random(7)
    rows = []
    for x in range(1, 6):
        for withW in (False, True):
            Fx = zeros(4, 4)
            Fx[2, 3], Fx[3, 2] = Fr(x), -Fr(x)
            Wx = sum((Fr(rng.randint(-3, 3)) * b for b in Wb), zeros(4, 4, 4, 4)) if withW else zeros(4, 4, 4, 4)
            Tx = sum((Fr(rng.randint(-3, 3)) * b for b in Tb), zeros(4, 4, 4))
            Rx, _, _, _ = uplift(Config(Wx, Fx, Tx, cp3_curvature(), *SIGNS))
            Y, _, _ = cs.pieces(Rx, Fx, sG, sT, sA)
            Fu, Fd = raise4(Fx), raise4(hodge4(Fx))
            gP = [2 * sum(Fu[a, b] * Tx[c, a, b] for a in X4 for b in X4) for c in X4]
            gQ = [2 * sum(Fd[a, b] * Tx[c, a, b] for a in X4 for b in X4) for c in X4]
            M = sp.Matrix([[gP[c], gQ[c]] for c in X4])
            s = M.solve_least_squares(sp.Matrix(Y))
            rows.append((x, withW, s[0], s[1], list(M * s - sp.Matrix(Y))))
    P = lambda x: 2 * x * x
    ok = all(all(r == 0 for r in res) and pq == 0 and pp == sp.Rational(-P(x), 53760) for x, _, pp, pq, res in rows)
    claim('C2 Y1 = d phi exactly with dPhi/dP = -P/53760, dPhi/dQ = 0 on the magnetic line, independent of W '
          '(10 points): phi = -P^2/107520, no terms beyond F^4', ok)
    phi_nh = Fr(-64, 107520)
    claim('C2b phi at the near horizon (P = 8) = -1/1680; agrees with the lambda^4 fit of the four-field density, '
          '(F^2)^2/107520 - trF^4/26880 at trF^4 = P^2/2', phi_nh == Fr(-1, 1680) == Fr(64, 107520) - Fr(32, 26880))
    L_phi = CS_UNIT * phi_nh * dom
    L_ex = CS_UNIT * Fr(sT, 2) * sY2
    claim('C3 densities: 3!8! phi d omega~ = -576 ("Page", beyond the vacuum shift), 3!8! (sT/2) *F^Y2 = +2880 (exact part)',
          (L_phi, L_ex) == (-576, 2880), (L_phi, L_ex))
    dL_phi, dL_ex = Fr(-L_phi, 73728), Fr(-L_ex, 73728)
    claim('C4 Lambda shifts: +1/128 (Page) and -5/128 (exact part), total -1/32', (dL_phi, dL_ex) == (Fr(1, 128), Fr(-5, 128)))
    # charge-shift units: Lambda = -(3/2) k dN  ->  k dN = -(2/3) Lambda
    T_phi, T_ex = -Fr(2, 3) * dL_phi, -Fr(2, 3) * dL_ex
    claim('C5 T_eff = k dN_eff = -1/192 (Page) + 5/192 (exact) = 1/48; Lambda shift = -(3/2) T_eff',
          (T_phi, T_ex, T_phi + T_ex) == (Fr(-1, 192), Fr(5, 192), Fr(1, 48)))
    claim('C5b the shifts quoted as "+1/128, -5/128" are Lambda units: their sum is -(3/2)(1/48), not 1/48',
          Fr(1, 128) - Fr(5, 128) == -Fr(3, 2) * Fr(1, 48) and Fr(1, 128) - Fr(5, 128) != Fr(1, 48))
    # the lambda^4 truncation is not enough on the near horizon
    L4 = Fr(-27, 4) * 64 + 27 * 32
    claim('C6 control: the four-field A3^X8 density (-27/4 (F^2)^2 + 27 trF^4) gives 432, not 2304: '
          'the six- and eight-field parts of *F^Y2 contribute', L4 == 432 and L4 != L_phi + L_ex)
    return L_phi, L_ex


# ------------------------------------------------------------------ D. the whole local action at the point
def part_D(L_phi, L_ex):
    import evaluate as ev
    import fit
    W, F, T, _ = nh_data()
    R, G, DG, _ = uplift(Config(W, F, T, cp3_curvature(), *SIGNS))
    w = ev.weights()
    classes = list(ev.CLASSES)
    terms = {c: ev.read(c) for c in classes}
    res, resbad = {}, {}
    for p in (699793, 699817, 699953, 699961):
        t0 = time.time()
        vals = ev.evaluate(R, G, DG, ev.Field(p), classes, terms)
        res[p] = sum(fit.modq(w[c], p) * vals[c] for c in classes) % p
        resbad[p] = (res[p] + vals['g240']) % p                    # control: weight of g240 + 1
        print('      prime %d: %.0f s' % (p, time.time() - t0), flush=True)
    ps = sorted(res)[:3]
    L = fit.rational({p: res[p] for p in ps}, {p: res[p] for p in res if p not in ps})
    claim('D1 whole local action at the near-horizon point = 149760 (3 primes, checked at a 4th)', L == 149760, L)
    claim('D2 Lambda_local = -65/32', isinstance(L, Fr) and Fr(-L, 73728) == Fr(-65, 32))
    claim('D3 local + A3^X8 beyond the vacuum shift = 152064 = BCHR: Lambda = -33/16 = Lambda_FT',
          isinstance(L, Fr) and L + L_phi + L_ex == 152064)
    claim('D3b without the exact part: Lambda = -259/128 (misses -5/128); without both: -65/32',
          isinstance(L, Fr) and Fr(-(L + L_phi), 73728) == Fr(-259, 128))
    Lb = fit.rational({p: resbad[p] for p in ps}, {p: resbad[p] for p in resbad if p not in ps})
    claim('D4 control: weight of g240 + 1 moves the total', Lb != 149760, Lb)


def main():
    t0 = time.time()
    part_A()
    part_B()
    L_phi, L_ex = part_C()
    if '--slow' in sys.argv:
        part_D(L_phi, L_ex)
    print('%d passed, %d failed (%.0f s)' % (NPASS, NFAIL, time.time() - t0))
    sys.exit(1 if NFAIL else 0)


if __name__ == '__main__':
    main()
