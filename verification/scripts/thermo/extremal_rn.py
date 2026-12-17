#!/usr/bin/python3
"""extremal_rn.py -- the complete action on the near horizon of extremal dyonic RN-AdS4, against the reduced 4d action.

Regression script (PASS/FAIL claims, each with a control that must fail).  Exact throughout.

The paper (eq:W3-GqRN, eq:W3-dMext-em; eq:W3-dMext of app:W3-ext) takes the charged action at
order N^{1/2} to be BCHR plus the D-term eq:W2-LD.  Here the complete eleven-dimensional action (1623 local
couplings plus A3^X8) is evaluated on the uplift (S^7, minimal gauged supergravity) of the near-horizon geometry
AdS2 x S2 of the extremal black hole, and the extremal entropy at fixed charges from Sen's entropy function is
compared with that of the reduced action.

Units.  AdS radius 1, f = 1 - 2m/r + (q^2+p^2)/(4r^2) + r^2, 1/G = (4/3) k N n, n = N^{1/2}/sqrt(2k).  Densities
L are those of scripts/fourd (Freund--Rubin constant 31104): the 4d Lorentzian action is K int sqrt(-g) L with
K = n/(110592 pi).  Extremal: q^2+p^2 = 4 r^2 (1+3r^2), near horizon AdS2 (radius^2 v1 = r^2/(1+6r^2)) x S2
(radius r), frame fields F_01 = q/r^2, F_23 = p/r^2.  Sen: dS = -2 pi K 4 pi v1 r^2 L = -(pi n/13824) v1 r^2 L.
Reduced action on shell at the near horizon (nabla F = 0): L4 = -2160 (24 + F^2) + 3456 E + L_D; the first term
rescales the two-derivative action and is absorbed in the effective Newton constant, as in the paper.

Parts (default A, B; --slow adds C):
  A  4d, analytic (sympy): first law; extremal near horizon; BCHR on shell = alpha(24+F^2) + beta E pointwise;
     the Lorentzian D-term (controls: Euclidean, universal twist); Sen normalization (Gauss--Bonnet: 2 pi n);
     dS_D(Sen) = 4 pi n (p^2 - (1+4r^2)^2)/(1+6r^2) = the entropy at fixed (Q,P) from eq:W3-GqRN by
     thermodynamics; eq:W3-dMext = dG_D at T = 0.
  B  11d, exact, per configuration: uplift solves the 11d field equations; A3^X8 pieces: Y1 = 0, the potential
     phi(F) of Y1 = d phi by integration along F -> sF (exactness and W-independence checked), quartic part
     = the four-field fit; densities L_phi = 3!8! phi d omega~, L_ex = 3!8! (sT/2) *F^Y2.
  C  (--slow) the whole local action at the point modulo primes; L11 = L_local + L_phi + L_ex against L4 at
     every prime (exact), the extremal entropy from both, controls; then the whole family of near horizons
     AdS2 x Sigma (any E, B) at a random point of F_p^2 for two primes (Schwartz--Zippel).
Configurations: E1 electric r=1 (q=4); E2 electric r=8/13 (q=304/169); M1 magnetic r=1 (p=4);
  D1 dyonic r=1 (q,p)=(16/5,12/5); M2 magnetic r=16/61 < r_* (p=2144/3721); select with --configs E1,M1.
Run: OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/extremal_rn.py [--slow] [--primes 4]
     23 claims, 111 s, 0.16 GB; --slow 46 claims, 450 s, 1.85 GB (13 s per configuration and prime).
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
ALPHA, BETA = -2160, 3456        # BCHR on shell: alpha (24 + F^2) + beta E  (universal_twist.py B2a)
PRIMES = [699793, 699817, 699953, 699961, 699761, 699757, 699733, 699709]   # p = 1 mod 4, p < 7e5
NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


# ------------------------------------------------------------------ 4d tensors (sympy entries, orthonormal frame)
EPS = np.zeros((4,) * 4, dtype=object)
for _p in itertools.permutations(range(4)):
    EPS[_p] = sp.LeviCivita(*_p)          # eps_{0123} = +1 (lower), as geometry.eps4
HALF = sp.Rational(1, 2)


def up(X, eta):
    for ax in range(X.ndim):
        sh = [1] * X.ndim
        sh[ax] = 4
        X = X * np.array(eta, dtype=object).reshape(sh)
    return X


def product_R(K1, K2, eta):
    """Riemann tensor of a product of 2d spaces with Gauss curvatures K1 (01) and K2 (23)."""
    g = np.diag(np.array(eta, dtype=object))
    R = np.zeros((4,) * 4, dtype=object)
    for blk, K in (((0, 1), K1), ((2, 3), K2)):
        for a, b, c, d in itertools.product(blk, repeat=4):
            R[a, b, c, d] = K * (g[a, c] * g[b, d] - g[a, d] * g[b, c])
    return R


def field(E, B):
    F = np.zeros((4, 4), dtype=object)
    F[0, 1], F[1, 0], F[2, 3], F[3, 2] = E, -E, B, -B
    return F


def invariants(R, F, eta, c1536=1536):
    """At a point with nabla F = 0: E (Gauss-Bonnet), F^2, F.*F, Ricci, the D-term eq:W2-LD (terms without
    derivatives), and (W^2 invariant of eq:4daction) - E.  Lorentzian (eta_00 = -1, X^pm = (X -+ i*X)/2) or
    Euclidean (X^pm = (X +- *X)/2)."""
    ex = sp.expand
    et = np.array(eta, dtype=object)
    g = np.diag(et)
    Ric = np.einsum('cacb,c->ab', R, et)
    Rs = sum(eta[a] * Ric[a, a] for a in range(4))
    E = ex(np.sum(R * up(R, eta)) - 4 * np.sum(Ric * up(Ric, eta)) + Rs ** 2)
    P = (Ric - Rs * sp.Rational(1, 6) * g) * HALF
    W = R - (np.einsum('ac,bd->abcd', g, P) - np.einsum('ad,bc->abcd', g, P)
             - np.einsum('bc,ad->abcd', g, P) + np.einsum('bd,ac->abcd', g, P))
    Fu = up(F, eta)
    F2 = ex(np.sum(F * Fu))
    sF = np.einsum('abcd,cd->ab', EPS, Fu) * HALF
    sW = np.einsum('abef,efcd,e,f->abcd', EPS, W, et, et) * HALF
    FsF = ex(np.sum(sF * Fu))
    FF = np.einsum('ac,bc,c->ab', F, F, et)
    Tst = FF - g * F2 * sp.Rational(1, 4)
    lor = eta[0] == -1
    z = sp.I if lor else 1
    Fp, Fm = (F - z * sF) * HALF, (F + z * sF) * HALF
    Wp, Wm = (W - z * sW) * HALF, (W + z * sW) * HALF
    dot = lambda X, Y: ex(np.sum(X * up(Y, eta)))
    WF = lambda Wx, Fx: np.einsum('abcd,cd->ab', Wx, up(Fx, eta))
    FWF = lambda Fx, Wx: dot(Fx, WF(Wx, Fx))
    A, Ab = dot(Fp, Fp), dot(Fm, Fm)
    last = ex(np.einsum('mr,nr,mn,m,r,n->', WF(Wm, Fm), WF(Wp, Fp), Tst, et, et, et))
    terms = dict(WW=96 * (dot(Wp, Wp) - 6 * A) * (dot(Wm, Wm) - 6 * Ab), AA=c1536 * A * Ab,
                 FWF1=384 * (Ab * FWF(Fp, Wp) + A * FWF(Fm, Wm)), FWF2=192 * FWF(Fm, Wm) * FWF(Fp, Wp),
                 WFT=-192 * last)
    terms = {k: ex(v) for k, v in terms.items()}
    Fmix = np.einsum('ab,b->ab', F, et)
    tr4 = ex(np.trace(Fmix.dot(Fmix).dot(Fmix).dot(Fmix)))
    W2inv = (dot(W, W) - F2 - F2 ** 2 * sp.Rational(1, 8) + tr4 * HALF
             - 2 * ex(np.sum(up(Ric, eta) * FF)) + Rs * F2 * HALF)
    return dict(E=E, F2=F2, FsF=FsF, tr4=tr4, Ric=Ric, LD=ex(sum(terms.values())), terms=terms,
                W2inv_minus_E=ex(W2inv - E), A=A, Ab=Ab,
                sd=[ex(x) for x in WF(Wp, Fm).flat] + [ex(x) for x in WF(Wm, Fp).flat])


LOR, EUC = [-1, 1, 1, 1], [1, 1, 1, 1]


# ------------------------------------------------------------------ A. four dimensions, analytic
def part_A():
    r, q, p, n, x, Gi = sp.symbols('r q p n x Gi', positive=True)
    m = (r ** 2 * (1 + r ** 2) + (q ** 2 + p ** 2) / 4) / (2 * r)
    f = 1 - 2 * m / x + (q ** 2 + p ** 2) / (4 * x ** 2) + x ** 2
    T = sp.simplify(sp.diff(f, x).subs(x, r) / (4 * sp.pi))
    S0, Q0, M0 = sp.pi * r ** 2 * Gi, q * Gi / 4, m * Gi
    fl = lambda Phi: [sp.simplify(sp.diff(M0, v) - T * sp.diff(S0, v) - Phi * sp.diff(Q0, v)) for v in (r, q)]
    claim('A1 first law dM = T dS + Phi dQ at fixed p, with M = m/G, S = pi r^2/G, Q = q/4G, Phi = q/r',
          fl(q / r) == [0, 0])
    claim('A1c control: Phi = 2q/r violates it', fl(2 * q / r) != [0, 0])
    ext = {q: sp.sqrt(4 * r ** 2 * (1 + 3 * r ** 2) - p ** 2)}
    fr = sp.simplify(f.subs(x, r).subs(ext)), sp.simplify(sp.diff(f, x).subs(x, r).subs(ext))
    v1 = sp.simplify(2 / sp.diff(f, x, 2).subs(x, r).subs(ext))
    claim('A2 extremal: f(r) = f\'(r) = 0 at q^2+p^2 = 4r^2(1+3r^2), m = r(1+2r^2), AdS2 radius^2 v1 = r^2/(1+6r^2)',
          fr == (0, 0) and sp.simplify(m.subs(ext) - r * (1 + 2 * r ** 2)) == 0
          and sp.simplify(v1 - r ** 2 / (1 + 6 * r ** 2)) == 0, v1)
    v1 = r ** 2 / (1 + 6 * r ** 2)
    E0, B0 = q / r ** 2, p / r ** 2
    I = invariants(product_R(-1 / v1, 1 / r ** 2, LOR), field(E0, B0), LOR)
    Ric_EM = sp.Matrix(4, 4, lambda a, b: -3 * LOR[a] * int(a == b)
                       + HALF * (sum(field(E0, B0)[a, c] * field(E0, B0)[b, c] * LOR[c] for c in range(4))
                                 - sp.Rational(1, 4) * LOR[a] * int(a == b) * I['F2']))
    claim('A2b AdS2(v1) x S2(r) with F_01 = q/r^2, F_23 = p/r^2 solves R_ab = -3 g_ab + T_ab/2 at extremality',
          sp.simplify((sp.Matrix(I['Ric']) - Ric_EM).subs(ext)) == sp.zeros(4, 4))
    # BCHR on shell, pointwise at nabla F = 0: W^2 invariant = E - (24 + F^2)
    Rg = product_R(sp.Symbol('K1'), sp.Symbol('K2'), LOR)
    Ig = invariants(Rg, field(sp.Symbol('Ee'), sp.Symbol('Bb')), LOR)
    claim('A3 BCHR: W^2 invariant (eq:4daction) - E = -(24 + F^2) at the near horizon (symbolic r, q, p)',
          sp.simplify((I['W2inv_minus_E'] + 24 + I['F2']).subs(ext)) == 0)
    claim('A3c control: at generic curvatures (off the Einstein equation) it does not hold',
          sp.simplify(Ig['W2inv_minus_E'] + 24 + Ig['F2']) != 0)
    # the Lorentzian D-term: controls
    ut = invariants(product_R(-4, -2, LOR), field(0, 2), LOR)
    mL = invariants(product_R(-7, 1, LOR), field(0, 4), LOR)
    mE = invariants(product_R(-7, 1, EUC), field(0, 4), EUC)
    eL = invariants(product_R(-7, 1, LOR), field(4, 0), LOR)
    claim('A4 D-term (Lorentzian): 0 on the universal-twist near horizon; = Euclidean value on magnetic AdS2xS2 '
          '(497664); W^+ F^- = 0; A Abar = [(F^2)^2 + (F.F~)^2]/4',
          ut['LD'] == 0 and mL['LD'] == mE['LD'] == 497664 and set(eL['sd'] + mL['sd']) == {0}
          and sp.expand(I['A'] * I['Ab'] - (I['F2'] ** 2 + I['FsF'] ** 2) / 4) == 0,
          (ut['LD'], mL['LD'], mE['LD'], eL['LD']))
    # Sen normalization: dS = -(pi n/13824) v1 r^2 L;  Gauss-Bonnet: 64 pi^2 c with c = 3456 K, K = n/(110592 pi)
    dS = lambda L: -sp.pi * n / 13824 * v1 * r ** 2 * L
    K = n / (110592 * sp.pi)
    claim('A5 Sen: dS_GB = -(pi n/13824) v1 r^2 3456 E = 2 pi n = Wald entropy 64 pi^2 (3456 K) of the Gauss-Bonnet term',
          sp.simplify(dS(BETA * I['E']) - 2 * sp.pi * n) == 0 and sp.simplify(64 * sp.pi ** 2 * 3456 * K - 2 * sp.pi * n) == 0)
    LD = sp.factor(sp.simplify(I['LD'].subs(ext)))
    dSD = sp.factor(sp.simplify(dS(LD)))
    target = 4 * sp.pi * n * (p ** 2 - (1 + 4 * r ** 2) ** 2) / (1 + 6 * r ** 2)
    claim('A6a printed D-term at the near horizon: L_D = 55296 [(1+4r^2)^2 - p^2]/r^4, '
          'dS_D = 4 pi n [p^2 - (1+4r^2)^2]/(1+6r^2) < 0',
          sp.simplify(LD - 55296 * ((1 + 4 * r ** 2) ** 2 - p ** 2) / r ** 4) == 0 and sp.simplify(dSD - target) == 0, dSD)
    # thermodynamics of eq:W3-GqRN: dS at fixed (Q, P, T = 0) = -d_T dG|_Phi + (dS0/dQ0)_T d_Phi dG
    Phi = q / r
    dG = (-n * (4 * m ** 2 - q ** 2 - p ** 2) ** 2 / (72 * r ** 9)
          + n * p ** 2 * (7 * (q ** 2 + p ** 2) ** 2 - 63 * m * r * (q ** 2 + p ** 2) + 144 * m ** 2 * r ** 2) / (504 * r ** 9))
    J = sp.Matrix([[sp.diff(T, r), sp.diff(T, q)], [sp.diff(Phi, r), sp.diff(Phi, q)]]).inv()
    dT = lambda X: sp.diff(X, r) * J[0, 0] + sp.diff(X, q) * J[1, 0]
    dPhi = lambda X: sp.diff(X, r) * J[0, 1] + sp.diff(X, q) * J[1, 1]
    dS_th = lambda G1: sp.simplify((-dT(G1) + dPhi(S0) / dPhi(Q0) * dPhi(G1)).subs(ext))
    claim('A6 eq:W3-GqRN by thermodynamics gives the same extremal entropy at fixed (Q,P) as Sen with the printed D-term',
          sp.simplify(dS_th(dG) - target) == 0)
    LDbad = sp.simplify(invariants(product_R(-1 / v1, 1 / r ** 2, LOR), field(E0, B0), LOR, c1536=1537)['LD'].subs(ext))
    claim('A6c control: 1536 -> 1537 in eq:W2-LD changes Sen\'s value', sp.simplify(dS(LDbad) - target) != 0)
    th = sp.Symbol('th')
    draft = 2 / (63 * r ** 3) * ((54 * r ** 6 + 9 * r ** 4 + 1) * sp.sin(th) ** 2 - 112 * r ** 6 - 56 * r ** 4 - 7 * r ** 2)
    dM = sp.simplify(dG.subs(ext) / n - draft.subs(sp.sin(th) ** 2, p ** 2 / (4 * r ** 2 * (1 + 3 * r ** 2))))
    el = sp.simplify(dG.subs(p, 0).subs(q, 2 * r * sp.sqrt(1 + 3 * r ** 2)) / n + 2 * (1 + 4 * r ** 2) ** 2 / (9 * r))
    mg = sp.simplify(dG.subs(q, 0).subs(p, 2 * r * sp.sqrt(1 + 3 * r ** 2)) / n
                     + 2 * (1 + 2 * r ** 2) * (29 * r ** 4 + 9 * r ** 2 - 1) / (63 * r ** 3))
    claim('A7 eq:W3-dMext and eq:W3-dMext-em = dG_D of eq:W3-GqRN on the extremal solution', (dM, el, mg) == (0, 0, 0))
    return dict(r=r, p=p, n=n, dSD=dSD, dMext=dG.subs(ext) / n)


# ------------------------------------------------------------------ B. 11d data per configuration
CONFIGS = {   # name: (r, q, p)
    'E1': (Fr(1), Fr(4), Fr(0)),
    'E2': (Fr(8, 13), Fr(304, 169), Fr(0)),
    'M1': (Fr(1), Fr(0), Fr(4)),
    'D1': (Fr(1), Fr(16, 5), Fr(12, 5)),
    'M2': (Fr(16, 61), Fr(0), Fr(2144, 3721)),
}


def nh_frame(K1, K2, E, B):
    """Lorentzian frame data (W, F, T=0) of AdS2(K1) x Sigma(K2) with F_01 = E, F_23 = B; checks that the curvature
    R(W, F) required by the Einstein equation is that product (i.e. K1 = -(3 + rho/4), K2 = rho/4 - 3, rho = E^2+B^2)."""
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
    return W, F, zeros(4, 4, 4), (riemann4(W, F) == Rp).all()


def phi_of(F, rng, npts=5):
    """phi(F) with Y1 = d phi, phi(0) = 0, by integration along s F, s in [0, 1]: at each s (random W, random
    Maxwell jet T) solve Y1 = Phi_P dP + Phi_Q dQ exactly, then d phi/ds = Phi_P dP/ds + Phi_Q dQ/ds, fitted by
    c1 s + c3 s^3 + c5 s^5 + c7 s^7 on s = 1..4 and checked at s = 5.  Returns (phi, quartic part, ok-flags)."""
    sG, sT, sA, sJ = SIGNS
    Tb, Wb = maxwell_jet_basis(), weyl_basis_4d()
    Fu, Fd = raise4(F), raise4(hodge4(F))
    P0 = sum(F[a, b] * Fu[a, b] for a in X4 for b in X4)
    Q0 = sum(F[a, b] * Fd[a, b] for a in X4 for b in X4)
    vals, exact = [], True
    for s in range(1, npts + 1):
        Fs = F * s
        Wx = sum((Fr(rng.randint(-3, 3)) * b for b in Wb), zeros(4, 4, 4, 4))
        Tx = sum((Fr(rng.randint(-3, 3)) * b for b in Tb), zeros(4, 4, 4))
        Rx, _, _, _ = uplift(Config(Wx, Fs, Tx, cp3_curvature(), *SIGNS))
        Y, _, _ = cs.pieces(Rx, Fs, sG, sT, sA)
        Fsu, Fsd = raise4(Fs), raise4(hodge4(Fs))
        gP = [2 * sum(Fsu[a, b] * Tx[c, a, b] for a in X4 for b in X4) for c in X4]
        gQ = [2 * sum(Fsd[a, b] * Tx[c, a, b] for a in X4 for b in X4) for c in X4]
        M = sp.Matrix([[gP[c], gQ[c]] for c in X4])
        sol = M.solve_least_squares(sp.Matrix(Y))
        exact &= all(x == 0 for x in (M * sol - sp.Matrix(Y)))
        vals.append(Fr(str(sol[0] * 2 * s * P0 + sol[1] * 2 * s * Q0)))
    V = sp.Matrix([[Fr(s) ** k for k in (1, 3, 5, 7)] for s in range(1, 5)])
    c = V.solve(sp.Matrix(vals[:4]))
    fit_ok = sum(c[i] * 5 ** k for i, k in enumerate((1, 3, 5, 7))) == vals[4]
    phi = Fr(str(c[0] / 2 + c[1] / 4 + c[2] / 6 + c[3] / 8))
    return phi, Fr(str(c[1] / 4)), Fr(str(c[0])), exact, fit_ok


def prepare(name, K1, K2, E, B, rng, control=False):
    """11d data, A3^X8 densities and the reduced-action density at one near-horizon point (claims B1, B2)."""
    sG, sT, sA, sJ = SIGNS
    W, F, T, ok = nh_frame(K1, K2, E, B)
    R, G, DG, _ = uplift(Config(W, F, T, cp3_curvature(), *SIGNS))
    ein, mx = eom_residuals(R, G, DG)
    claim('B1 %s: R(W,F) = AdS2(K=%s) x Sigma(K=%s), F_01 = %s, F_23 = %s; the uplift solves the 11d field equations '
          'exactly' % (name, K1, K2, E, B), ok and all(x == 0 for x in ein.flat) and all(x == 0 for x in mx.flat))
    if control:
        R2, G2, DG2, _ = uplift(Config(W, F, T, cp3_curvature(), sG, sT, -sA, sJ))
        claim('B1c control: sA -> -sA violates the 11d Maxwell equation',
              any(x != 0 for x in eom_residuals(R2, G2, DG2)[1].flat))
    Y1, sY2, dom = cs.pieces(R, F, sG, sT, sA)
    phi, phi4, c1, exact, fit_ok = phi_of(F, rng)
    Fu = raise4(F)
    F2 = sum(F[a, b] * Fu[a, b] for a in X4 for b in X4)
    Fm = np.array([[F[a, b] * ETA4[b] for b in X4] for a in X4], dtype=object)
    tr4 = np.trace(Fm.dot(Fm).dot(Fm).dot(Fm))
    claim('B2 %s: Y1 = 0 at the near horizon; Y1 = d phi exactly along sF (random W, T), fit checked at a 5th '
          'point, no F^2 term; quartic part = (F^2)^2/107520 - trF^4/26880 (four-field fit)' % name,
          all(y == 0 for y in Y1) and exact and fit_ok and c1 == 0 and phi4 == F2 ** 2 / 107520 - tr4 / 26880,
          'phi = %s (quartic %s), d omega~ = %s, *F^Y2 = %s' % (phi, phi4, dom, sY2))
    L_phi, L_ex = CS_UNIT * phi * dom, CS_UNIT * Fr(sT, 2) * sY2
    Q = lambda x: sp.Rational(x.numerator, x.denominator)
    I = invariants(product_R(Q(K1), Q(K2), LOR), field(Q(E), Q(B)), LOR)
    L4 = Fr(str(ALPHA * (24 + I['F2']) + BETA * I['E'] + I['LD']))
    d = dict(R=R, G=G, DG=DG, L_phi=L_phi, L_ex=L_ex, L4=L4,
             resc=Fr(str(ALPHA * (24 + I['F2']))), LD=Fr(str(I['LD'])), GB=Fr(str(BETA * I['E'])))
    print('      %s: L_phi = %s, L_ex = %s; reduced action L4 = %s (rescaling %s, Gauss-Bonnet %s, D-term %s)'
          % (name, L_phi, L_ex, L4, d['resc'], d['GB'], d['LD']), flush=True)
    return d


def part_B(names):
    rng = random.Random(20261215)
    out = {}
    for i, name in enumerate(names):
        r, q, p = CONFIGS[name]
        assert q * q + p * p == 4 * r * r * (1 + 3 * r * r)
        v1 = r * r / (1 + 6 * r * r)
        print('      %s: r = %s, q = %s, p = %s, v1 = %s' % (name, r, q, p, v1))
        out[name] = prepare(name, -1 / v1, 1 / (r * r), q / r ** 2, p / r ** 2, rng, control=(i == 0))
        out[name].update(r=r, q=q, p=p, v1=v1)
    return out


# ------------------------------------------------------------------ C. the whole action at the point
def part_C(data, nprimes, A):
    import evaluate as ev
    import fit
    w = ev.weights()
    classes = list(ev.CLASSES)
    terms = {c: ev.read(c) for c in classes}
    primes = PRIMES[:nprimes]
    summary = []
    for name, d in data.items():
        res, resbad, perclass = {}, {}, {}
        for p in primes:
            t0 = time.time()
            vals = ev.evaluate(d['R'], d['G'], d['DG'], ev.Field(p), classes, terms)
            res[p] = sum(fit.modq(w[c], p) * vals[c] for c in classes) % p
            resbad[p] = (res[p] + vals['g240']) % p
            perclass[p] = {c: fit.modq(w[c], p) * vals[c] % p for c in classes}
            print('      %s prime %d: %.0f s' % (name, p, time.time() - t0), flush=True)
        cs_ = d['L_phi'] + d['L_ex']
        agree = {p: (res[p] + fit.modq(cs_, p) - fit.modq(d['L4'], p)) % p == 0 for p in primes}
        claim('C1 %s: L_local + L_phi + L_ex = L4 (BCHR + D-term) modulo each of %d primes'
              % (name, len(primes)), all(agree.values()), agree)
        Lloc = fit.rational({p: res[p] for p in primes[:-1]}, {primes[-1]: res[primes[-1]]})
        if isinstance(Lloc, str):
            Lloc = 'too high for %d primes (--primes 6 reconstructs it)' % (len(primes) - 1)
        print('      %s: L_local = %s (reconstructed from %d primes, checked at 1); L4 - L_phi - L_ex = %s'
              % (name, Lloc, len(primes) - 1, d['L4'] - cs_), flush=True)
        noD = {p: (res[p] + fit.modq(cs_, p) - fit.modq(d['L4'] - d['LD'], p)) % p == 0 for p in primes}
        bad = {p: (resbad[p] + fit.modq(cs_, p) - fit.modq(d['L4'], p)) % p == 0 for p in primes}
        noCS = {p: (res[p] - fit.modq(d['L4'], p)) % p == 0 for p in primes}
        claim('C1c %s controls: without the D-term in L4, with the weight of g240 + 1, or without A3^X8, no agreement '
              'at any prime' % name, not any(noD.values()) and not any(bad.values()) and not any(noCS.values()))
        if not all(agree.values()):
            dres = {p: (res[p] + fit.modq(cs_, p) - fit.modq(d['L4'], p)) % p for p in primes}
            diff = fit.rational({p: dres[p] for p in primes[:-1]}, {primes[-1]: dres[primes[-1]]})
            print('      %s: L11 - L4 = %s; per class mod %d: %s' % (name, diff, primes[0], perclass[primes[0]]))
        # extremal entropy and the printed mass shift
        r, p_ = d['r'], d['p']
        S = lambda L: -Fr(1, 13824) * d['v1'] * r * r * L            # units of pi n
        S4 = S(d['L4'] - d['resc'])
        S4a = A['dSD'].subs({A['r']: sp.Rational(r), A['p']: sp.Rational(p_), A['n']: 1}) / sp.pi + 2
        dM = A['dMext'].subs({A['r']: sp.Rational(r), A['p']: sp.Rational(p_)})
        claim('C2 %s: extremal entropy at fixed charges and fixed G_eff, reduced action = 2 pi n + dS_D of A6 = %s pi n'
              % (name, S4), sp.simplify(S4a - sp.Rational(S4.numerator, S4.denominator)) == 0)
        summary.append((name, S4, all(agree.values()), Fr(str(sp.nsimplify(dM))) if dM.is_rational else float(dM)))
    print('      summary (name, dS_ext/(pi n) [11d = 4d where agree], 11d = 4d, printed dM_ext/n):')
    for row in summary:
        print('        %s  %s (%.6f)  %s  %s (%.6f)' % (row[0], row[1], float(row[1]), row[2], row[3], float(row[3])))
    # the whole two-parameter family: AdS2(K1) x Sigma(K2), K1 = -(3 + rho/4), K2 = rho/4 - 3, rho = E^2 + B^2
    # (S2, T2 or H2 for rho >< 12).  L11 - L4 is a polynomial of degree <= 11 in (E, B) (lambda degree <= 8 + n_nabla
    # of the local terms, scripts/fourd/README; <= 9 for A3^X8; 8 for L4), so its vanishing modulo p at a point
    # (E, B) uniform in F_p^2 has probability <= 11/p unless it vanishes identically modulo p (Schwartz-Zippel).
    rng = random.Random(1215)
    for p in primes[:2]:
        E, B = Fr(rng.randrange(1, p)), Fr(rng.randrange(1, p))
        rho = E * E + B * B
        d = prepare('F(p=%d)' % p, -(3 + rho / 4), rho / 4 - 3, E, B, random.Random(p))
        vals = ev.evaluate(d['R'], d['G'], d['DG'], ev.Field(p), classes, terms)
        L = sum(fit.modq(w[c], p) * vals[c] for c in classes) % p
        cs_ = fit.modq(d['L_phi'] + d['L_ex'], p)
        claim('C3 random point of the family modulo %d (E = %s, B = %s): L11 = L4; so L11 - L4 vanishes identically on '
              'all near horizons AdS2 x Sigma, any charges (failure probability <= 11/p)' % (p, E, B),
              (L + cs_ - fit.modq(d['L4'], p)) % p == 0)
        claim('C3c control: without the D-term in L4 the same point fails',
              (L + cs_ - fit.modq(d['L4'] - d['LD'], p)) % p != 0)


def main():
    t0 = time.time()
    args = sys.argv[1:]
    names = list(CONFIGS)
    if '--configs' in args:
        names = args[args.index('--configs') + 1].split(',')
    nprimes = int(args[args.index('--primes') + 1]) if '--primes' in args else 4
    A = part_A()
    data = part_B(names)
    if '--slow' in args:
        part_C(data, nprimes, A)
    print('%d passed, %d failed (%.0f s)' % (NPASS, NFAIL, time.time() - t0))
    sys.exit(1 if NFAIL else 0)


if __name__ == '__main__':
    main()
