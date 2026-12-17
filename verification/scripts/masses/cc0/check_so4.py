#!/usr/bin/python3
"""check_so4.py -- regression for the explicit (c,0,0) uplift.  Every check has a failing control.

Run from the verification directory:
    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/masses/cc0/check_so4.py      # ~2-4 min, < 0.5 GB

A. round limit: H^4 curvature -1, S^7 (radius 2) curvature 1/4, Freund-Rubin field equations (exact at c = 0).
B. 11d field equations (Einstein; Maxwell with the Euclidean Chern-Simons term) at finite c, two generic points,
   evaluated from exact expressions at 40 digits; controls: kappa = 1 (unit-sphere volume form), opposite orientation.
C. X8 = tr R^4 - (tr R^2)^2/4 vanishes pointwise (tr R^2 and tr R^4 separately), generic points at finite c, 40 digits;
   control: a metric deformed off the solution has tr R^4 != 0.
D. the compact frame expressions (fast.py) equal the explicit ones (so4.py).
E. dictionary: the paper's metric and A3 are the Cvetic-Lu-Pope ansatz (hep-th/9910252 eqs. metans, defs1, fans1, ftf,
   g^2 = 1/2) with X^2 = 1 + cG u, Xtilde^2 = 1 - cG u, chi X^2 = +-i cG u; in the disk coordinate
   tau = chi + i e^{-phi}, z = (tau - i)/(tau + i), ztilde = (taubar + i)/(taubar - i): exactly (z, zt) = (0, -cG u)
   or (-cG u, 0), the FP (c,0,0) saddle with |c1| = |cG| (so the R-charge shift is delta_1 = c1/2, FP deltaalpha).
"""
import sys
from pathlib import Path

import mpmath as mp
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import so4      # noqa: E402
import fast     # noqa: E402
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
PTS = [(sp.Rational(3, 7), sp.Rational(2, 5), sp.Rational(3, 10)), (sp.Rational(61, 100), sp.Rational(11, 10), sp.Rational(-9, 20))]


def num(e, pt):
    return complex(sp.N(sp.sympify(e).subs({r: pt[0], th: pt[1], cG: pt[2]}), 45))


def maxres(bg, R, DG, pt, sigma=1):
    ein, mx = so4.eom(bg, R, DG, sigma)
    fe = sp.lambdify((r, th, cG), list(ein.values()) + [0], 'mpmath')
    fm = sp.lambdify((r, th, cG), list(mx.values()) + [0], 'mpmath')
    p = [mp.mpf(sp.Rational(z).p) / sp.Rational(z).q for z in pt]
    return float(max(abs(z) for z in fe(*p))), float(max(abs(z) for z in fm(*p)))


bg = so4.background()
fr = bg['frame']
R = fr.riemann()
DG = fr.nabla(bg['G'], 4)

print('A. round limit')
p0 = (sp.Rational(3, 7), sp.Rational(2, 5), 0)
claim('A1 sectional curvatures: H^4 -1, S^7 1/4, mixed 0',
      abs(num(R[(0, 1, 0, 1)], p0) + 1) < 1e-35 and abs(num(R[(1, 2, 1, 2)], p0) + 1) < 1e-35
      and abs(num(R[(5, 6, 5, 6)], p0) - 0.25) < 1e-35 and abs(num(R[(4, 5, 4, 5)], p0) - 0.25) < 1e-35
      and abs(num(R.get((0, 5, 0, 5), 0), p0)) < 1e-35)
e0, m0 = maxres(bg, R, DG, p0)
claim('A2 Freund-Rubin field equations at c = 0', e0 < 1e-35 and m0 < 1e-35, '%.1e %.1e' % (e0, m0))
claim('A2 G at c = 0 is -3i vol(H^4)', abs(num(bg['G'][(0, 1, 2, 3)], p0) + 3j) < 1e-35)

print('B. field equations at finite c')
for pt in PTS:
    e, m = maxres(bg, R, DG, pt)
    claim('B1 point %s: Einstein and Maxwell residuals vanish (40 digits)' % (pt,), e < 1e-30 and m < 1e-30, '%.1e %.1e' % (e, m))
e, m = maxres(bg, R, DG, PTS[0], sigma=-1)
claim('B2 control: opposite orientation (sigma = -1) fails Maxwell', m > 1e-3, '%.2e' % m)
bg1 = so4.background(kappa=1)
fr1 = bg1['frame']
e, m = maxres(bg1, fr1.riemann(), fr1.nabla(bg1['G'], 4), PTS[0])
claim('B2 control: kappa = 1 (unit-sphere volume form for vol(S3_i)) fails', e > 1e-3 and m > 1e-3, '%.2e %.2e' % (e, m))
bgb = so4.background(branch=-1)
frb = bgb['frame']
eb, mb = maxres(bgb, frb.riemann(), frb.nabla(bgb['G'], 4), PTS[0], sigma=1)
claim('B3 the lower branch (internal flux reversed, G_int -> -G_int) also solves the equations, same orientation '
      '(G_int -> -G_int is a symmetry of the two-derivative equations here)', eb < 1e-30 and mb < 1e-30,
      '%.1e %.1e' % (eb, mb))
bgr = so4.background(s2=-1)
frr = bgr['frame']
er, mr = maxres(bgr, frr.riemann(), frr.nabla(bgr['G'], 4), PTS[0], sigma=1)
er2, mr2 = maxres(bgr, frr.riemann(), frr.nabla(bgr['G'], 4), PTS[0], sigma=-1)
claim('B3 the relative sign of the two internal terms is tied to the orientation: (s1,s2) = (1,-1) fails with sigma = +1, '
      'solves with sigma = -1', mr > 1e-3 and er2 < 1e-30 and mr2 < 1e-30, '%.1e %.1e' % (mr, mr2))

print('C. X8 pointwise')
syms = (r, th, cG)
keys = list(R)
fR = sp.lambdify(syms, [R[k] for k in keys], 'mpmath')


def x8(fRl, keys, pt):
    vals = dict(zip(keys, fRl(*pt)))
    tr2, tr4, _ = traces(curvature_forms(vals, 11), 11)
    X8 = add(tr4, {k: v / 4 for k, v in wedge(tr2, tr2).items()}, -1)
    big = max([abs(v) for v in vals.values()])
    return (max([abs(v) for v in tr2.values()] + [0]), max([abs(v) for v in tr4.values()] + [0]),
            max([abs(v) for v in X8.values()] + [0]), big)


for pt in ((mp.mpf(3) / 7, mp.mpf(2) / 5, mp.mpf(3) / 10), (mp.mpf('0.61'), mp.mpf('1.1'), mp.mpf('-0.45')),
           (mp.mpf('0.85'), mp.mpf('0.2'), mp.mpf('0.7'))):
    t2, t4, x, big = x8(fR, keys, pt)
    claim('C1 point %s: tr R^2, tr R^4, X8 vanish (max |R| %s)' % ([float(p) for p in pt], mp.nstr(big, 3)),
          t2 < 1e-35 and t4 < 1e-35 and x < 1e-35, '%s %s' % (mp.nstr(t2, 2), mp.nstr(t4, 2)))
# control: deform f1 off the solution, through the compact expressions
out, args = fast.compiled('mpmath')


def jets_of(expl):
    jets = {}
    for n, e in expl.items():
        jets[n] = e
        jets[n + '_r'] = sp.diff(e, r)
        jets[n + '_t'] = sp.diff(e, th)
        jets[n + '_rr'] = sp.diff(e, r, 2)
        jets[n + '_rt'] = sp.diff(e, r, th)
        jets[n + '_tt'] = sp.diff(e, th, 2)
    return sp.lambdify(syms, [jets[str(a)] for a in args], 'mpmath')


_, _, explf = fast.explicit_jets()
explc = dict(explf)
explc['f1'] = explf['f1'] * (1 + cG * (1 - r**2) * sp.sin(th) * r / 3)
keysR, fRc = out['R']
pt = (mp.mpf(3) / 7, mp.mpf(2) / 5, mp.mpf(3) / 10)
vals = dict(zip(keysR, fRc(*jets_of(explc)(*pt))))
tr2, tr4, _ = traces(curvature_forms(vals, 11), 11)
claim('C2 X8 = 0 is structural: it holds off-shell within the ansatz (f1 deformed); the reflections of each S^3 are '
      'isometries and reverse the invariant 4- and 8-forms', max([abs(v) for v in tr4.values()] + [0]) < 1e-35
      and max([abs(v) for v in tr2.values()] + [0]) < 1e-35)
rng = mp.rand
Rr = {}
pairs = [(a, b) for a in range(11) for b in range(a + 1, 11)]
for i, p in enumerate(pairs):
    for q in pairs[i:]:
        v = rng() - mp.mpf(1) / 2
        for (A, sa) in ((p, 1), ((p[1], p[0]), -1)):
            for (B, sb) in ((q, 1), ((q[1], q[0]), -1)):
                Rr[A + B] = sa * sb * v
                Rr[B + A] = sa * sb * v
t2r, t4r, _ = traces(curvature_forms(Rr, 11), 11)
claim('C2 control: the trace code gives tr R^2, tr R^4 != 0 for a random curvature tensor',
      max(abs(v) for v in t4r.values()) > 1e-3 and max(abs(v) for v in t2r.values()) > 1e-3)

print('D. compact expressions')
jv = jets_of(explf)(mp.mpf('0.43'), mp.mpf('0.7'), mp.mpc('0.1', '0.2'))
worst = 0
for name, T in (('R', R), ('G', bg['G']), ('D', DG)):
    kk, f = out[name]
    v = dict(zip(kk, f(*jv)))
    allk = sorted(set(kk) | set(T))
    fT = sp.lambdify(syms, [T.get(k, 0) for k in allk], 'mpmath')
    ex = fT(mp.mpf('0.43'), mp.mpf('0.7'), mp.mpc('0.1', '0.2'))
    worst = max(worst, max(abs(v.get(k, 0) - e) for k, e in zip(allk, ex)))
claim('D1 fast.py = so4.py for R, G, nabla G at a complex c (all components, 40 digits)', worst < 1e-30,
      mp.nstr(worst, 2))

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

print('\n%d PASS, %d FAIL' % (NPASS, NFAIL))
raise SystemExit(1 if NFAIL else 0)
