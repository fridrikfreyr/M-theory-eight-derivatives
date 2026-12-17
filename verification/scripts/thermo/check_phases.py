#!/usr/bin/python3
"""check_phases.py -- regression script for two statements of the paper, exact (sympy; numpy integers for the tensor
contractions).

(a) C_T / F_{S^3} = (64/pi^2) (1 + 4 xi_2 + ...) when F_{S^3} includes its own N^{1/2} term: checked on ABJM theory
    from the Airy function on the squashed sphere (S^3_b row of eq:W2-BCsaddles, AdS-Taub-NUT data); the G2 coefficient
    1.7498399 of eq:W3-CTG2 is 4 N xi_2^{G2}.
(b) (2,0) theory, Schwarzschild-AdS7 with the reduced action eq:W3-reduced and the AdS7 x S^4 row of tab:W3-reduced:
    the Weyl tensor is (mu/r^6) times a fixed shape with W^2 = 600, L_3 = 15840, t8t8 W^4 = 10091520; integrating
    reproduces delta G = -N P(x)/(2304 x) of eq:W3-G7, and gives the shifts of eq:W3-THP split by term:
    T_HP: +15/32 (W^2), -33/32 (cubic), -73/96 (quartic), total -127/96;
    T_min: +225/512, -825/1024, -9125/24576, total -18125/24576. The constant xi_0 (order-N part of a) drops out.

Run: OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/check_phases.py   (from the verification directory; about 2 s)
"""
import itertools
import sys
import numpy as np
import sympy as sp

NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


# ---------------------------------------------------------------- (a) C_T / F_{S^3}
def ct_over_f(k, N, full_F=True):
    b = sp.Symbol('b', positive=True)
    calF = (b + 1 / b) ** 2 / 4                      # AdS-Taub-NUT: calF = (b + 1/b)^2/4, chi = 1
    B = k / 24 - sp.Rational(2, 3) / k + 1 / (k * calF)
    C = 2 / (sp.pi ** 2 * k * calF ** 2)
    Fb = sp.Rational(2, 3) * C ** sp.Rational(-1, 2) * (N - B) ** sp.Rational(3, 2)
    CT = 32 / sp.pi ** 2 * sp.diff(Fb, b, 2).subs(b, 1)
    F = Fb.subs(b, 1) if full_F else sp.Rational(2, 3) * C.subs(b, 1) ** sp.Rational(-1, 2) * N ** sp.Rational(3, 2)
    return CT / F


def part_a():
    k = sp.Symbol('k', positive=True)
    e = sp.Symbol('e', positive=True)               # e = 1/N
    r = sp.series(sp.simplify(ct_over_f(k, 1 / e) * sp.pi ** 2 / 64), e, 0, 2).removeO()
    claim('ABJM: C_T/F_{S^3} = (64/pi^2)(1 + 4 xi_2) with N xi_2 = 3/(8k), F with its N^{1/2} term',
          sp.simplify(r - (1 + sp.Rational(3, 2) / k * e)) == 0, sp.simplify(r))
    r2 = sp.series(sp.simplify(ct_over_f(k, 1 / e, full_F=False) * sp.pi ** 2 / 64), e, 0, 2).removeO()
    claim('control: with the leading F only the 1/N coefficient is not 4 N xi_2 (it is 1/k - k/16 + ...)',
          sp.simplify(r2 - (1 + sp.Rational(3, 2) / k * e)) != 0, sp.simplify(r2))
    claim('G2 vacuum: 4 N xi_2 = 4 x 0.4374599778 = 1.7498399 (eq:W3-CTG2)', abs(4 * 0.4374599778 - 1.7498399) < 5e-8)


# ---------------------------------------------------------------- (b) tensors
def shape():
    D = 7
    K = np.zeros((D, D), dtype=np.int64)       # sectional curvatures of the mu/r^6 part (tau, r, five sphere directions)
    for a, b in itertools.combinations(range(D), 2):
        K[a, b] = 10 if (a, b) == (0, 1) else (-2 if a in (0, 1) else 1)
    K = K + K.T
    d = np.eye(D, dtype=np.int64)
    return np.einsum('ab,ac,bd->abcd', K, d, d) - np.einsum('ab,ad,bc->abcd', K, d, d)


def L3(W):
    return 4 * np.einsum('abcd,abef,cdef->', W, W, W) - 8 * np.einsum('abcd,aecf,bedf->', W, W, W)


def t8_patterns():
    pats = []
    for order in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 2, 3, 1)):
        slots = [None] * 8
        for j, m in enumerate(order):
            slots[2 * m], slots[2 * m + 1] = 'pqrs'[j], 'pqrs'[(j + 1) % 4]
        pats.append((8, slots))
    for (i1, i2), (i3, i4) in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
        slots = [None] * 8
        slots[2 * i1], slots[2 * i1 + 1], slots[2 * i2], slots[2 * i2 + 1] = 'p', 'q', 'q', 'p'
        slots[2 * i3], slots[2 * i3 + 1], slots[2 * i4], slots[2 * i4 + 1] = 'r', 's', 's', 'r'
        pats.append((-2, slots))
    return pats


def t8t8(W):
    """t8 t8 W^4 with t8 M1..M4 of eq:W4-t8, one t8 on the first index pair of each W, one on the second."""
    tot = 0
    P = t8_patterns()
    for ca, sa in P:
        for cb, sb in P:
            sb = [c.upper() for c in sb]
            subs = ','.join(sa[2 * i] + sa[2 * i + 1] + sb[2 * i] + sb[2 * i + 1] for i in range(4))
            tot += ca * cb * np.einsum(subs + '->', W, W, W, W, optimize=True)
    return tot


def weyl4(rng):
    R = rng.integers(-3, 4, size=(4, 4, 4, 4)).astype(float)
    R = R - R.transpose(1, 0, 2, 3)
    R = R - R.transpose(0, 1, 3, 2)
    R = R + R.transpose(2, 3, 0, 1)
    R = R - (R + R.transpose(0, 2, 3, 1) + R.transpose(0, 3, 1, 2)) / 3
    g = np.eye(4)
    Ric = np.einsum('abad->bd', R)
    P = (Ric - np.trace(Ric) * g / 6) / 2
    KN = (np.einsum('ac,bd->abcd', g, P) - np.einsum('ad,bc->abcd', g, P)
          - np.einsum('bc,ad->abcd', g, P) + np.einsum('bd,ac->abcd', g, P))
    return R - KN


def part_b():
    rng = np.random.default_rng(1)
    W4 = weyl4(rng)
    eps = np.zeros((4,) * 4)
    for perm in itertools.permutations(range(4)):
        eps[perm] = round(np.linalg.det(np.eye(4)[list(perm)]))
    Wd = 0.5 * np.einsum('abef,efcd->abcd', eps, W4)
    Wp, Wm = (W4 + Wd) / 2, (W4 - Wd) / 2
    ratio = t8t8(W4) / (np.sum(Wp * Wp) * np.sum(Wm * Wm))
    claim('t8t8 code: in 4d t8t8 W^4 = 96 (W+)^2 (W-)^2 (random Weyl tensor)', abs(ratio - 96) < 1e-9, ratio)

    W = shape()
    claim('Schwarzschild-AdS7: the mu/r^6 part of the curvature is traceless (it is the Weyl tensor)',
          not np.einsum('abad->bd', W).any())
    c2, c3, c4 = int(np.sum(W * W)), int(L3(W)), int(t8t8(W))
    claim('shape invariants W^2 = 600, L_3 = 15840, t8t8 W^4 = 10091520', (c2, c3, c4) == (600, 15840, 10091520),
          (c2, c3, c4))

    N, x, r = sp.symbols('N x r', positive=True)
    xi = {'xi0': sp.Rational(27, 4), 'xi2': sp.Rational(-3, 256), 'xi3': sp.Rational(1, 256),
          'xi4': sp.Rational(1, 1179648)}
    xi = {k: v / N ** 2 for k, v in xi.items()}
    psi = x ** 2 * (1 + x) / r ** 6                   # mu / r^6, mu = r_+^4 (1 + r_+^2), x = r_+^2
    G0 = N ** 3 / 3 * x ** 2 * (1 - x)
    # Unit AdS radius. Relative shifts alone cannot detect reciprocal rescalings of T and S0.
    T = (3 * x + 2) / (2 * sp.pi * sp.sqrt(x))
    S0 = sp.Rational(4, 3) * sp.pi * N ** 3 * x ** sp.Rational(5, 2)

    def dG(cf, n):                                    # delta G = -(1/16 pi G) Vol(S^5) int r^5 dL, 1/(16 pi G) = N^3/(3 pi^3)
        return -N ** 3 / 3 * sp.integrate(r ** 5 * cf * psi ** n, (r, sp.sqrt(x), sp.oo))

    def parts(scale3=1):
        return {'xi0': -xi['xi0'] / 12 * G0, 'xi2': dG(xi['xi2'] * c2, 2),
                'xi3': dG(scale3 * xi['xi3'] * c3 / 4, 3), 'xi4': dG(xi['xi4'] * c4, 4)}
    P = 23 * x ** 4 + 3062 * x ** 3 + 4260 * x ** 2 + 2450 * x + 365
    pr = parts()
    claim('delta G = -N P(x)/(2304 x) of eq:W3-G7, with xi_0 entering as delta a/a = -xi_0/12',
          sp.simplify(sum(pr.values()) + N * P / (2304 * x)) == 0)
    claim('control: doubling xi_3 spoils eq:W3-G7',
          sp.simplify(sum(parts(2).values()) + N * P / (2304 * x)) != 0)

    dG0dT = sp.diff(G0, x) / sp.diff(T, x)
    hp = {k: sp.nsimplify(sp.simplify((-v / dG0dT).subs(x, 1) / T.subs(x, 1) * N ** 2)) for k, v in pr.items()}
    want = {'xi0': 0, 'xi2': sp.Rational(15, 32), 'xi3': sp.Rational(-33, 32), 'xi4': sp.Rational(-73, 96)}
    claim('T_HP = 5/(2 pi)[1 - 127/(96 N^2)]: split 0 (xi_0), +15/32 (W^2), -33/32 (cubic), -73/96 (quartic)',
          T.subs(x, 1) == 5 / (2 * sp.pi) and sp.simplify(dG0dT + S0) == 0
          and hp == want and sum(hp.values()) == sp.Rational(-127, 96), hp)
    E0 = sp.simplify(G0 + T * S0)
    xs = sp.Rational(2, 3)
    claim('T_min = sqrt6/pi at x = 2/3', sp.diff(T, x).subs(x, xs) == 0 and
          sp.simplify(T.subs(x, xs) - sp.sqrt(6) / sp.pi) == 0)
    mn = {}
    for k, v in pr.items():
        dS = -v / T                                    # delta S at fixed E
        mn[k] = sp.nsimplify(sp.simplify(-T.subs(x, xs) * (sp.diff(dS, x) / sp.diff(E0, x)).subs(x, xs) * N ** 2))
    want = {'xi0': 0, 'xi2': sp.Rational(225, 512), 'xi3': sp.Rational(-825, 1024), 'xi4': sp.Rational(-9125, 24576)}
    claim('T_min shift -18125/(24576 N^2): split 0, +225/512, -825/1024, -9125/24576',
          mn == want and sum(mn.values()) == sp.Rational(-18125, 24576), mn)
    claim('arithmetic: delta a/a = -xi_0/12 = -9/(16 N^2); with delta c/c = -xi_0/12 + 16 xi_2 (as in the paper) -3/(4 N^2)',
          -xi['xi0'] / 12 == sp.Rational(-9, 16) / N ** 2 and
          -xi['xi0'] / 12 + 16 * xi['xi2'] == sp.Rational(-3, 4) / N ** 2)


if __name__ == '__main__':
    import time
    t0 = time.time()
    part_a()
    part_b()
    print('%d passed, %d failed (%.0f s)' % (NPASS, NFAIL, time.time() - t0))
    sys.exit(1 if NFAIL else 0)
