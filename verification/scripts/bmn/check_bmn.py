"""check_bmn.py -- regression for the thermal BMN free energy at order mu^2 from the eight-derivative action.

Run from the verification directory, after python3 setup_action.py:
    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -B scripts/bmn/check_bmn.py    (about 2 minutes, < 100 MB)
Every check prints PASS/FAIL; every check has a control that must fail (printed as 'control ... FAILS as it should').
Exit status 1 if any check fails or any control passes.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpmath as mp

mp.mp.dps = 40

import radial
import uplift
import density
import forms
import integrate as it
import evaluator as ev
from dual import Dual

# reference values, computed before this check with 30-40 Gauss-Legendre nodes per radial segment and 200-260 series
# terms at 40-50 digits (three runs that agree in f2 to < 1e-38); used only as comparisons after the calculation
F2_FROZEN = mp.mpf('0.2098909598426055007130096202307372724437')
F0_FROZEN = mp.mpf('-9.611818717324213165804658691370683006466')

bad = []


def report(name, ok, detail=''):
    print(('PASS  ' if ok else 'FAIL  ') + name + ('   ' + detail if detail else ''), flush=True)
    if not ok:
        bad.append(name)


def control(name, failed, detail=''):
    print(('      control: %s FAILS as it should' if failed else 'FAIL  control: %s does not fail') % name
          + ('   ' + detail if detail else ''), flush=True)
    if not failed:
        bad.append('control ' + name)


t_start = time.time()

# ---------------------------------------------------------------- 1. BFSS limit, no fitted prefactor
f0 = it.coefficients({k: 0 for k in it.KEYS})[0]
b0 = 3 * f0 / 5
target = -mp.mpf(61) / 140 * mp.mpf(14)**(mp.mpf(3) / 5) * mp.mpf(15)**(mp.mpf(1) / 5) * mp.pi**(mp.mpf(2) / 5)
report('BFSS: b0 = 3 f0/5 equals the closed form of eq:W3-b0', abs(b0 - target) < mp.mpf(10)**-35, 'b0 = %s' % mp.nstr(b0, 25))
T = density.tables()
j0_rev = T['J0']['t8t8R4'] - T['J0']['E'] / 4
b0_rev = 3 * it.prefactor() * 32 * mp.pi**4 / 105 * j0_rev / 27 / 5
control('reversed Euler weight (-1/4)', abs(b0_rev - target) > 1, 'b0 = %s' % mp.nstr(b0_rev, 8))

# ---------------------------------------------------------------- 2. radial equations
out, (w, P, U1, U2, U3) = radial.derive()
import sympy as sp
import random
random.seed(3)


def randpoly():
    return sum(sp.Rational(random.randint(-9, 9), random.randint(1, 5)) * w**k for k in range(6))


ok = True
for name in ('EP', 'E1', 'E2', 'E3', 'C'):
    rat = []
    for trial in range(2):
        fs = {P: randpoly(), U1: randpoly(), U2: randpoly(), U3: randpoly()}
        der = out[name].subs(fs).doit()
        hom, src = radial.TERMS[name]
        get = {'P': fs[P], 'U1': fs[U1], 'U2': fs[U2], 'U3': fs[U3]}
        te = sum(sp.sympify(c).subs(radial.W, w) * sp.diff(get[f], w, j) for c, f, j in hom)
        pp = {'PP': fs[P]**2, 'PdP': fs[P] * sp.diff(fs[P], w), 'dPdP': sp.diff(fs[P], w)**2}
        te += sum(sp.sympify(c).subs(radial.W, w) * pp[k] for c, k in src)
        rat.append(sp.nsimplify(der.subs(w, sp.Rational(3, 7)) / te.subs(w, sp.Rational(3, 7))))
    ok = ok and rat[0] == rat[1]
report('transcribed radial equations proportional to the Euler-Lagrange equations of the reduced action', ok)

B = radial.Branch(N=160)
report('linear 84 mode: a2 equals the hypergeometric closed form', abs(B.a2 - radial.a2_exact()) < mp.mpf(10)**-35,
       'a2 = %s; Costa alpha1/muhat = 3a2/2 = %s (his -0.4765)' % (mp.nstr(B.a2, 20), mp.nstr(3 * B.a2 / 2, 8)))
worst = max(abs(B.residual(n, mp.mpf(x))) for n in ('EP', 'E1', 'E2', 'E3', 'C') for x in ('0.13', '0.5', '0.87'))
report('radial equations and the unused constraint on the solution', worst < mp.mpf(10)**-30, 'max %s' % mp.nstr(worst, 3))

# BMN source: J_v = (27/4) a3 - c mubar^2 (renormalised source of the 44 at order s^2); on the solution c = 1
Jv = mp.mpf(27) / 4 * B.U3_0[3] - B.P0[0]**2
report('renormalised 44 source vanishes ([w^3]U3 = 4/27, c = 1)', abs(Jv) < mp.mpf(10)**-35)
B0 = radial.Branch(N=60, a3=mp.mpf(0))
Jv0 = mp.mpf(27) / 4 * B0.U3_0[3] - B0.P0[0]**2
control('cubic coefficient set to zero', abs(Jv0) > mp.mpf('0.5'), 'J = %s' % mp.nstr(Jv0, 5))

U21 = B.U(2, mp.mpf(1))
fl = U21 - mp.mpf(32) / 315 * B.a2
sm = (-3591 * B.U_0[0][7] - 888 * B.a2) / 840 - (mp.mpf(81) / 16 * U21 - mp.mpf(5) / 7 * B.a2)
report('first law at order s^2', abs(fl) < mp.mpf(10)**-35, mp.nstr(fl, 3))
report('Smarr relation at order s^2', abs(sm) < mp.mpf(10)**-35, mp.nstr(sm, 3))
control('Smarr with [w^7]U2 in place of [w^7]U1',
        abs((-3591 * B.c7 - 888 * B.a2) / 840 - (mp.mpf(81) / 16 * U21 - mp.mpf(5) / 7 * B.a2)) > mp.mpf('1e-3'))


# ---------------------------------------------------------------- 3. eleven-dimensional equations at order s^2
def eleven_d(r0, z0, shift=(0, 0), gscale=1):
    pr = uplift.Profiles(B, r0, shift)
    Fl = uplift.fields(pr, r0, z0)
    Ric = uplift.ricci(uplift.riemann(Fl))
    G, DG = uplift.G_and_DG(pr, r0, z0)
    G = {k: gscale * v for k, v in G.items()}
    DG = {k: gscale * v for k, v in DG.items()}
    eta = uplift.eta
    G2 = sum(eta(a) * eta(b) * eta(c) * eta(d) * v * v for (a, b, c, d), v in G.items())
    ein = 0
    for a in range(11):
        for b in range(a, 11):
            lhs = Ric.get((a, b), 0)
            lhs = lhs.b if isinstance(lhs, Dual) else 0
            rhs = sum(G[(a, c, d, e)] * G.get((b, c, d, e), 0) * eta(c) * eta(d) * eta(e)
                      for (aa, c, d, e) in G if aa == a) / 12
            if a == b:
                rhs -= eta(a) * G2 / 144
            ein = max(ein, abs(lhs - rhs))
    div = {}
    for (c, a, b1, b2, b3), v in DG.items():
        if c == a:
            div[(b1, b2, b3)] = div.get((b1, b2, b3), 0) + eta(a) * v
    return ein, max([abs(v) for v in div.values()] + [0])


for (r0, z0) in (('1.37', '0.31'), ('2.9', '0.77')):
    e, d = eleven_d(mp.mpf(r0), mp.mpf(z0))
    report('11d Einstein and four-form equations at (r, zeta) = (%s, %s)' % (r0, z0),
           e < mp.mpf(10)**-30 and d < mp.mpf(10)**-30, 'Einstein %s, d*G %s' % (mp.nstr(e, 3), mp.nstr(d, 3)))
e, d = eleven_d(mp.mpf('1.37'), mp.mpf('0.31'), shift=(0, mp.mpf('0.1')))
control('A_1 shifted by a constant', e > mp.mpf('0.01'), 'Einstein %s' % mp.nstr(e, 3))
e, d = eleven_d(mp.mpf('1.37'), mp.mpf('0.31'), shift=(mp.mpf('0.1'), 0))
control('omega_3 - omega_6 shifted by a constant', e > mp.mpf('0.01'), 'Einstein %s' % mp.nstr(e, 3))
e, d = eleven_d(mp.mpf('1.37'), mp.mpf('0.31'), gscale=mp.mpf('1.01'))
control('four-form scaled by 1.01', e > mp.mpf('0.01'), 'Einstein %s' % mp.nstr(e, 3))

# ---------------------------------------------------------------- 4. exact response coefficients
Fx = T['exact']
from fractions import Fraction as Fr
K0 = forms.sectional0()
for n in ('t8t8R4', 'E'):
    s = sum(Fx['K'][n][forms.pair_class(a, b)] * v for (a, b), v in K0.items())
    report('Euler homogeneity sum K R0 = 4 J0 for %s' % n, s == 4 * Fx['J0'][n], '%s' % Fx['J0'][n])
for n, h in Fx['hash'].items():
    print('      sha256 %-8s %s' % (n, h))


# ---------------------------------------------------------------- 5. linearisation against finite differences
def frac(x):
    sg, m, e, _ = mp.mpf(x)._mpf_
    if m == 0:
        return Fr(0)
    q = Fr(int(m)) * (Fr(2)**e) if e >= 0 else Fr(int(m), 2**(-e))
    return -q if sg else q


def full(pr, z, s):
    Fl = uplift.fields(pr, pr.r, z, sval=s)
    R = uplift.riemann(Fl)
    Rf = {k: frac(v.a if isinstance(v, Dual) else v) for k, v in R.items()}
    Rf = {k: v for k, v in Rf.items() if v != 0}
    sg = uplift.sqrtg(Fl).a
    t8 = ev.operator('t8t8R4', {'R': Rf})
    E = ev.operator('E', {'R': Rf})
    return sg * (mp.mpf(t8.numerator) / t8.denominator + mp.mpf(E.numerator) / E.denominator / 4)


pr = uplift.Profiles(B, mp.mpf('1.37'))
z = mp.mpf('0.31')
o = density.point(pr, z)
lin = o['t8_g'] + o['t8_R'] + o['E_g'] + o['E_R']
a0 = full(pr, z, 0)
rel = [abs(((full(pr, z, mp.mpf(s)) - a0) / mp.mpf(s)**2 - lin) / lin) for s in ('1e-8', '1e-9')]
report('sqrt(-g) J_M at order s^2 equals finite differences (error ~ s^2)',
       rel[1] < mp.mpf('1e-16') and rel[0] / rel[1] > 50, 'rel %s, %s' % (mp.nstr(rel[0], 3), mp.nstr(rel[1], 3)))
R = uplift.riemann(uplift.fields(pr, pr.r, z))
dropY = sum(T['K']['E'][forms.pair_class(a, 10)] * (R[(a, 10, a, 10)].b if isinstance(R.get((a, 10, a, 10)), Dual) else 0)
            for a in range(10)) * T['w']['E'] * uplift.sqrtg(uplift.fields(pr, pr.r, z)).a * pr.r**-27
control('E response without the pairs containing the M-theory circle',
        abs(((full(pr, z, mp.mpf('1e-9')) - a0) / mp.mpf('1e-18') - (lin - dropY)) / lin) > mp.mpf('1e-6'))

# ---------------------------------------------------------------- 6. the integral and the coefficients
I = it.I2(B, nr=12)
f0, f2p = it.coefficients(I)
f2 = sum(f2p.values())
report('f2 reproduces the frozen value (12 nodes per radial segment)', abs(f2 - F2_FROZEN) < mp.mpf('1e-15'),
       'f2 = %s' % mp.nstr(f2, 20))
report('f0 reproduces the frozen value', abs(f0 - F0_FROZEN) < mp.mpf(10)**-35)
for k in it.KEYS:
    print('      sector %-5s f2 part %s' % (k, mp.nstr(f2p[k], 18)))
print('      explicit flux (G2R3 + B32): %s   curvature (J_M): %s' % (
    mp.nstr(f2p['G2R3'] + f2p['B32'], 18), mp.nstr(sum(f2p[k] for k in ('t8_g', 't8_R', 'E_g', 'E_R')), 18)))


# SO(9) selection: U3 (the 44, an l = 2 harmonic on S^8) drops out of every radial slice, so f2 does not
# depend on the 44 source condition (hence not on the finite counterterm coefficient c)
B0full = radial.Branch(N=160, a3=mp.mpf(0))
d44 = max(abs(it.radial_slice(B, mp.mpf(r))[k] - it.radial_slice(B0full, mp.mpf(r))[k]) / abs(it.radial_slice(B, mp.mpf(r))[k])
          for r in ('1.2', '2.0') for k in it.KEYS)
report('zeta-integrated density independent of the 44 source (a3 = 4/27 vs 0)', d44 < mp.mpf(10)**-30, mp.nstr(d44, 3))
pr44 = uplift.Profiles(B, mp.mpf('1.2'))
pr0 = uplift.Profiles(B0full, mp.mpf('1.2'))
p44 = density.point(pr44, mp.mpf('0.4'))['t8_R']
p0 = density.point(pr0, mp.mpf('0.4'))['t8_R']
control('the same comparison at one zeta (before the angular integral)', abs(p44 - p0) / abs(p44) > mp.mpf('1e-6'))

# energy at fixed mu: Delta E = Delta F - T d/dT Delta F, Delta F ~ t^{2/5} (f0 + f2 mu^2/T^2)
def dF(t, mu):
    return t**(mp.mpf(2) / 5) * (f0 + f2 * (mu / t)**2)


t0_, mu0 = mp.mpf('0.7'), mp.mpf('0.3')
dE = dF(t0_, mu0) - t0_ * mp.diff(lambda t: dF(t, mu0), t0_)
pred = t0_**(mp.mpf(2) / 5) * (3 * f0 / 5 + 13 * f2 / 5 * (mu0 / t0_)**2)
report('Delta E = Delta F - T dF/dT at fixed mu gives b0 = 3f0/5, b2 = 13f2/5', abs(dE - pred) < mp.mpf(10)**-30)
x0 = mu0 / t0_
dEx = dF(t0_, mu0) - t0_ * mp.diff(lambda t: dF(t, x0 * t), t0_)
control('T derivative at fixed x', abs(dEx - pred) > mp.mpf('1e-3'))

print('\n%d failures; %.0f s' % (len(bad), time.time() - t_start))
for b in bad:
    print('  failed:', b)
sys.exit(1 if bad else 0)
