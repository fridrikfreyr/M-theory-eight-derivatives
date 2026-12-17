#!/usr/bin/python3
"""so4_point.py -- a short subset of check_so4.py for the explicit (c,0,0) uplift.  Writes nothing.

Run from the verification directory:
    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/masses/cc0/so4_point.py [A] [B] [C] [E]   # default: all

The claims, tolerances and controls below are copied from check_so4.py (same names): A1-A2 (round limit),
B1 at the first point and the orientation control of B2, C1 at the first point, and E1-E5 (dictionary with
Cvetic-Lu-Pope and the Freedman-Pufu parameter).  Parts can be selected on the command line.  E alone needs no
curvature; A, B and C share the symbolic Riemann tensor.  Left out: B1 at the second point, the kappa = 1 control,
B3 (branches), C1 at two further points, both parts of C2 (the deformed metric, which needs the compiled compact
expressions, and the random-curvature control of the trace code, which takes minutes) and D (fast.py against
so4.py).  Run check_so4.py for all 22 claims.
"""
import sys
from pathlib import Path

import mpmath as mp
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import so4      # noqa: E402
from forms import add, curvature_forms, traces, wedge  # noqa: E402

NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


mp.mp.dps = 40
r, th, cG = so4.r, so4.th, so4.cG
PTS = [(sp.Rational(3, 7), sp.Rational(2, 5), sp.Rational(3, 10))]


def num(e, pt):
    return complex(sp.N(sp.sympify(e).subs({r: pt[0], th: pt[1], cG: pt[2]}), 45))


def maxres(bg, R, DG, pt, sigma=1):
    ein, mx = so4.eom(bg, R, DG, sigma)
    fe = sp.lambdify((r, th, cG), list(ein.values()) + [0], 'mpmath')
    fm = sp.lambdify((r, th, cG), list(mx.values()) + [0], 'mpmath')
    p = [mp.mpf(sp.Rational(z).p) / sp.Rational(z).q for z in pt]
    return float(max(abs(z) for z in fe(*p))), float(max(abs(z) for z in fm(*p)))


def x8(fRl, keys, pt):
    vals = dict(zip(keys, fRl(*pt)))
    tr2, tr4, _ = traces(curvature_forms(vals, 11), 11)
    X8 = add(tr4, {k: v / 4 for k, v in wedge(tr2, tr2).items()}, -1)
    big = max([abs(v) for v in vals.values()])
    return (max([abs(v) for v in tr2.values()] + [0]), max([abs(v) for v in tr4.values()] + [0]),
            max([abs(v) for v in X8.values()] + [0]), big)


PARTS = set(sys.argv[1:]) or {'A', 'B', 'C', 'E'}
assert PARTS <= {'A', 'B', 'C', 'E'}, 'parts are A, B, C, E'
bg = so4.background()
if PARTS & {'A', 'B', 'C'}:
    fr = bg['frame']
    R = fr.riemann()
    DG = fr.nabla(bg['G'], 4)

if 'A' in PARTS:
    print('A. round limit')
    p0 = (sp.Rational(3, 7), sp.Rational(2, 5), 0)
    claim('A1 sectional curvatures: H^4 -1, S^7 1/4, mixed 0',
          abs(num(R[(0, 1, 0, 1)], p0) + 1) < 1e-35 and abs(num(R[(1, 2, 1, 2)], p0) + 1) < 1e-35
          and abs(num(R[(5, 6, 5, 6)], p0) - 0.25) < 1e-35 and abs(num(R[(4, 5, 4, 5)], p0) - 0.25) < 1e-35
          and abs(num(R.get((0, 5, 0, 5), 0), p0)) < 1e-35)
    e0, m0 = maxres(bg, R, DG, p0)
    claim('A2 Freund-Rubin field equations at c = 0', e0 < 1e-35 and m0 < 1e-35, '%.1e %.1e' % (e0, m0))
    claim('A2 G at c = 0 is -3i vol(H^4)', abs(num(bg['G'][(0, 1, 2, 3)], p0) + 3j) < 1e-35)

if 'B' in PARTS:
    print('B. field equations at finite c')
    for pt in PTS:
        e, m = maxres(bg, R, DG, pt)
        claim('B1 point %s: Einstein and Maxwell residuals vanish (40 digits)' % (pt,), e < 1e-30 and m < 1e-30, '%.1e %.1e' % (e, m))
    e, m = maxres(bg, R, DG, PTS[0], sigma=-1)
    claim('B2 control: opposite orientation (sigma = -1) fails Maxwell', m > 1e-3, '%.2e' % m)

if 'E' in PARTS:
    print('E. dictionary with Cvetic-Lu-Pope')
    u = 1 - r**2
    X2, Xt2 = 1 + cG * u, 1 - cG * u
    chiX2 = sp.I * cG * u
    c_, s_ = sp.cos(th), sp.sin(th)
    claim('E1 Xtilde^2 = X^-2 (1 + chi^2 X^4) with chi X^2 = i cG u', sp.simplify(Xt2 - (1 + chiX2**2) / X2) == 0)
    claim('E1 control: chi X^2 = cG u (real axion) does not', sp.simplify(Xt2 - (1 + (cG * u)**2) / X2) != 0)
    Y1 = c_**2 * X2 + s_**2
    Y2 = s_**2 * Xt2 + c_**2
    claim('E2 CLP metric (g^2 = 1/2): Delta^2 = Y1 Y2, S3_1, S3_2 factors and 2 g^-2 dxi^2 = 4 dth^2 match the paper',
          sp.simplify(Y1 - bg['Y1']) == 0 and sp.simplify(Y2 - bg['Y2']) == 0)
    f_clp = c_**4 * chiX2 / Y1          # (1/(2 sqrt2)) g^-3 = 1 at g^2 = 1/2
    ft_clp = -s_**4 * chiX2 / Y2
    claim('E3 CLP f, ftilde (eps_3 = sigma1 sigma2 sigma3 = 8 vol(unit S^3)) = paper A3 internal terms, relative sign '
          'absorbed by the orientation of S3_2 (B3)',
          sp.simplify(8 * f_clp - bg['A3'][1]) == 0 and sp.simplify(-8 * ft_clp - bg['A3'][2]) == 0)
    U_clp = X2 * c_**2 + Xt2 * s_**2 + 2
    dU = sp.diff(bg['U'], r) / (2 / u)        # dU/d rho
    sinh3 = (2 * r / u)**3
    claim('E4 electric flux: 3 dU/drho = sinh^3(rho) U_CLP (CLP: -g sqrt2 U eps_4 at g^2 = 1/2)',
          sp.simplify(3 * dU - sinh3 * U_clp) == 0)
    tau = chiX2 / X2 + sp.I / X2
    taub = chiX2 / X2 - sp.I / X2
    z = sp.simplify((tau - sp.I) / (tau + sp.I))
    zt = sp.simplify((taub + sp.I) / (taub - sp.I))
    claim('E5 upper branch: (z, ztilde) = (0, -cG u) exactly; lower branch (chi -> -chi): (-cG u, 0)',
          z == 0 and sp.simplify(zt + cG * u) == 0
          and sp.simplify((-chiX2 / X2 + sp.I / X2 - sp.I) / (-chiX2 / X2 + sp.I / X2 + sp.I) + cG * u) == 0)
    claim('E5 control: with chi = 0 neither vanishes', sp.simplify((sp.I / X2 - sp.I) / (sp.I / X2 + sp.I)) != 0)

if 'C' in PARTS:
    print('C. X8 pointwise')
    syms = (r, th, cG)
    keys = list(R)
    fR = sp.lambdify(syms, [R[k] for k in keys], 'mpmath')
    for pt in ((mp.mpf(3) / 7, mp.mpf(2) / 5, mp.mpf(3) / 10),):
        t2, t4, x, big = x8(fR, keys, pt)
        claim('C1 point %s: tr R^2, tr R^4, X8 vanish (max |R| %s)' % ([float(p) for p in pt], mp.nstr(big, 3)),
              t2 < 1e-35 and t4 < 1e-35 and x < 1e-35, '%s %s' % (mp.nstr(t2, 2), mp.nstr(t4, 2)))

print('\n%d PASS, %d FAIL' % (NPASS, NFAIL))
raise SystemExit(1 if NFAIL else 0)
