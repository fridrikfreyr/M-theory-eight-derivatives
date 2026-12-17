#!/usr/bin/env python3
"""ads7_vacuum_charge.py -- the Kaluza--Klein Hopf charge of A3^X8 on AdS7 and its state independence.

Regression script (PASS/FAIL claims, each with a control that must fail).  Exact sympy throughout, except the large-r
scaling in part C (200 digits) and part F (40 digits, on printed black-hole data).  Paper: sec:holo-ads7 (the
vacuum charge N/64) and app:W2-ads7, paragraph "Supersymmetric black holes".

Set-up.  SU(3)xU(1)-invariant 7d metrics (the symmetry of the equal-rotation family)
    ds^2 = -F dt^2 + dr^2/G + R1^2 ds^2(CP2) + R2^2 (eta + a dt)^2,   eta = dpsi + A_CP2,  d eta = 2 J,
F = u^2, G = v^2, with the Fubini--Study metric of holomorphic sectional curvature 4 (unit S^5 at R1 = R2 = 1),
orthonormal coframe e^0 = u dt, e^1 = dr/v, e^2 = R2 (eta + a dt), e^{2+i} = R1 ehat^i, J = ehat^12 + ehat^34.
The Kaluza--Klein-basic reference connection is omega_ref = LC(2d) + 0 (fibre) + LC(CP2) (lifted horizontally);
CS7(omega_ref) = 0 identically, so the Kaluza--Klein-basic representative of the T-only part of A3^X8 is the
transgression Y7 = 4 int_0^1 ds [ (1/192) tr(theta R_s^3) - (1/768) tr(theta R_s) tr(R_s^2) ] / (2pi)^4,
theta = omega - omega_ref, R_s = R_ref + s D_ref theta + s^2 theta^theta; dY7 = X8 (eq:X8 of the paper).
-T_M2 int A3^X8 -> -2 pi N int_{M7} Y7 (N > 0 the flux in the paper's orientation); with
s_o = +1 when eps_{0..6} = dt ^ dr ^ eta ^ J^2/2 (time, then the complex orientation of C^3 in which xi = d/dpsi
rotates positively), the 2d density is L = -(N s_o / 8) Lt with Lt = (2pi)^4 Y7_top * u R2 R1^4 / v,
and the Sen/Kaluza--Klein charge is J = dL/da' - D_r dL/da'' (Gauss law; normalization checked on the
Einstein--Hilbert term: J = Ma for slowly rotating Kerr).

Parts:
  A  machinery: torsion-free and metric-compatible connection; curvature of global AdS7 = -e^e exactly
     (controls: holomorphic curvature 2, d eta = J).
  B  vacuum Hopf charge: Lt-charge = 1/8 at every r, i.e. J_KK(vac) = -s_o N/64; split by monomial
     c(trR^4) = -48, c((trR^2)^2) = -288 = -8 x (tr mu^4, (tr mu^2)^2) at weights (1,1,1): nut localization;
     controls: the weight of (trR^2)^2 changed; a squashed S^5 (charge depends on r).
  C  falloffs: linear response around AdS7 vanishes identically; a relative deformation r^-1 of the boundary data
     changes the charge at infinity (quartic in it), r^-2 decays as r^-2, r^-3 as r^-5, r^-4 as r^-8; with the
     falloffs of the black holes (r^-4 warping, r^-6 mass, squashing and rotation) as r^-12 (200 digits, random
     rational points, rational radial coordinate).
  D  representative independence: an arbitrary field-dependent change of the 2d block of omega_ref leaves the
     charge unchanged identically (dimension count: oint_{S^5} iota_xi B6 = 0); control: a reference with a
     component along the fibre changes it by a state-dependent amount.
  E  entropy function: a term lambda*omega in I is the shift J_psi -> J_psi + lambda (exact); first-order shift
     -Re(lambda omega*); the vacuum term and the T-only part of the anomaly polynomial at equal rotations.
  F  (after the gravity result is recorded) comparison with printed black-hole data:
     omega*, -Re I_N reproduced from (J, Q); sizes of Re omega*/64; residuals as accuracies of the linear term;
     controls: omitted (-9/64) and reversed (-1/8) vacuum term.
     The numerical check at delta = 0.4 in part E and all of part F read data/R3/ads7_bh_rows.json.  That file is
     not distributed; without it these 7 claims and 2 controls are reported as skipped and the other 27 run.
Run from the verification directory (136 s, 0.09 GB recorded for the complete run):
    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -B scripts/thermo/ads7_vacuum_charge.py [--upto B]
--upto X stops after part X (the parts build on each other in the order A-F).
"""
import argparse, json, sys, time
from pathlib import Path
import sympy as sp
import mpmath as mp

T0 = time.time()
NPASS = NFAIL = 0
_AP = argparse.ArgumentParser()
_AP.add_argument('--upto', choices=list('ABCDEF'), default='F', help='stop after this part (default: run all, A-F)')
ARGS = _AP.parse_args()
VERIFICATION = Path(__file__).resolve().parents[2]
ROWS_FILE = VERIFICATION / 'data' / 'R3' / 'ads7_bh_rows.json'
ROWS_SHA256 = '97d4ea892d294c82b713fcc6c9149eac1c0bda9b7757f7e079467e702761c931'


def load_rows():
    """the printed black-hole data (part E, numerical check, and part F), or None if the file is absent"""
    if not ROWS_FILE.is_file():
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location('verification_action_input', VERIFICATION / 'scripts' / 'action_input.py')
    ai = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ai
    spec.loader.exec_module(ai)
    rec = json.loads(ai.frozen(ROWS_FILE, ROWS_SHA256).read_text())
    return {r['delta']: r for r in rec['rows']}


def _stop_before(part):
    if part > ARGS.upto:
        print(f'\n{NPASS} PASS, {NFAIL} FAIL   ({time.time() - T0:.0f} s; stopped after part {ARGS.upto})')
        sys.exit(1 if NFAIL else 0)


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    if ok:
        NPASS += 1
    else:
        NFAIL += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ''), flush=True)


def control(name, failed, detail=''):
    """A control passes when the modified computation fails its test."""
    claim('control: ' + name, failed, detail)


# ---------------------------------------------------------------------------------------------------------------
# exterior algebra on the coframe e^0..e^6: a form is {bitmask: coefficient}
D = 7
ETA = [-1, 1, 1, 1, 1, 1, 1]
FULL = (1 << D) - 1
r, s = sp.symbols('r s')
NJ = 4


def jet(n):
    return [sp.Symbol(f'{n}{k}') for k in range(NJ + 1)]


U, V, P, Q = jet('u'), jet('v'), jet('p'), jet('q')
A = [sp.Integer(0)] + [sp.Symbol(f'a{k}') for k in range(1, NJ + 1)]   # a' = a1, a'' = a2, ...
u, v, p, q, a1 = U[0], V[0], P[0], Q[0], A[1]


def Dr(e):
    """total r-derivative on the jet variables (a enters only through its derivatives: gauge invariance)"""
    out = 0
    for J in (U, V, P, Q):
        for k in range(NJ):
            out += sp.diff(e, J[k]) * J[k + 1]
    for k in range(1, NJ):
        out += sp.diff(e, A[k]) * A[k + 1]
    return out


def sgn(a, b):
    n, x = 0, a
    while x:
        lo = x & -x
        n += bin(b & (lo - 1)).count('1')
        x ^= lo
    return -1 if n & 1 else 1


def wedge(f, g):
    out = {}
    for ma, ca in f.items():
        for mb, cb in g.items():
            if ma & mb:
                continue
            m = ma | mb
            out[m] = out.get(m, 0) + sgn(ma, mb) * ca * cb
    return out


def add(*fs):
    out = {}
    for f in fs:
        for m, c in f.items():
            out[m] = out.get(m, 0) + c
    return out


def scal(c, f):
    return {m: c * x for m, x in f.items()}


def e(*idx):
    f = {0: 1}
    for i in idx:
        f = wedge(f, {1 << i: 1})
    return f


def Zm():
    return [[{} for _ in range(D)] for _ in range(D)]


def mmul(X, Y):
    out = Zm()
    for a in range(D):
        for c in range(D):
            acc = {}
            for b in range(D):
                if X[a][b] and Y[b][c]:
                    acc = add(acc, wedge(X[a][b], Y[b][c]))
            out[a][c] = acc
    return out


def madd(*Ms):
    return [[add(*[M[a][b] for M in Ms]) for b in range(D)] for a in range(D)]


def mscal(c, M):
    return [[scal(c, M[a][b]) for b in range(D)] for a in range(D)]


def mexpand(M):
    return [[{m: sp.expand(c) for m, c in M[a][b].items() if sp.expand(c) != 0} for b in range(D)] for a in range(D)]


def tr(M):
    return add(*[M[a][a] for a in range(D)])


# CP2 (frame indices 3..6 <-> i = 0..3), J_01 = J_23 = 1, Fubini--Study of holomorphic sectional curvature hol
JC = [[0] * 4 for _ in range(4)]
JC[0][1], JC[1][0], JC[2][3], JC[3][2] = 1, -1, 1, -1


def dl(i, j):
    return 1 if i == j else 0


def rhat(i, j, k, l, hol):
    c = sp.Rational(hol, 4)
    return c * (dl(i, k) * dl(j, l) - dl(i, l) * dl(j, k) + JC[i][k] * JC[j][l] - JC[i][l] * JC[j][k]
                 + 2 * JC[i][j] * JC[k][l])


class Geometry:
    """Levi-Civita connection omega = omega_ref + theta of the ansatz, in components theta^a_{bc} (built from
    functions of r and the parallel tensors delta, J of CP2), with omega_ref = LC(2d) + 0 + LC(CP2)."""

    def __init__(self, hol=4, fibre=2):
        T = [{} for _ in range(D)]                       # torsion of omega_ref: T^a = de^a + omega_ref^a_b e^b
        T[2] = add(scal(Q[1] * v / q, e(1, 2)), scal(fibre * q / p**2, add(e(3, 4), e(5, 6))),
                   scal(q * a1 * v / u, e(1, 0)))
        for i in range(4):
            T[3 + i] = scal(P[1] * v / p, e(1, 3 + i))
        self.T = T

        def Tc(a, b, c):
            if b == c:
                return 0
            val = T[a].get((1 << b) | (1 << c), 0)
            return val if b < c else -val

        def Tl(a, b, c):
            return ETA[a] * Tc(a, b, c)

        th = {}
        for a in range(D):
            for b in range(D):
                for c in range(D):
                    val = sp.Rational(1, 2) * (Tl(a, b, c) + Tl(b, c, a) - Tl(c, a, b))
                    if val != 0:
                        th[(a, b, c)] = sp.simplify(val)
        self.ok_metric = all(sp.simplify(x + th.get((b, a, c), 0)) == 0 for (a, b, c), x in th.items())
        self.comp = {(a, b, c): ETA[a] * x for (a, b, c), x in th.items()}      # theta^a_{bc}
        self.theta = self.matrix(self.comp)
        self.ok_torsion = all(
            sp.simplify(c) == 0 for a in range(D)
            for c in add(T[a], *[wedge(self.theta[a][b], e(b)) for b in range(D)]).values())
        k = U[1] * v / u                                  # omega^0_1 = omega^1_0 = k e^0
        self.w2 = Zm()
        self.w2[0][1] = scal(k, e(0))
        self.w2[1][0] = scal(k, e(0))
        Rref = Zm()
        R01 = scal(-Dr(k * u) * v / u, e(0, 1))
        Rref[0][1] = R01
        Rref[1][0] = R01
        for i in range(4):
            for j in range(4):
                f = {}
                for kk in range(4):
                    for l in range(kk + 1, 4):
                        x = rhat(i, j, kk, l, hol)
                        if x:
                            f = add(f, scal(x / p**2, e(3 + kk, 3 + l)))
                Rref[3 + i][3 + j] = f
        self.Rref = Rref

    @staticmethod
    def matrix(comp):
        M = Zm()
        for (a, b, c), x in comp.items():
            M[a][b] = add(M[a][b], scal(x, e(c)))
        return M

    def covD(self, comp):
        """D_ref of the matrix-valued 1-form X^a_b = X^a_{bc} e^c, X built from functions of r and parallel
        tensors of CP2 (the CP2 connection drops out): D X^a_b = nabla X^a_{bc} ^ e^c + X^a_{bc} T^c."""
        def X(a, b, c):
            return comp.get((a, b, c), 0)
        out = Zm()
        w2 = self.w2
        for a in range(D):
            for b in range(D):
                acc = {}
                for c in range(D):
                    one = scal(Dr(X(a, b, c)) * v, e(1)) if X(a, b, c) != 0 else {}
                    for d in range(D):
                        if w2[a][d] and X(d, b, c):
                            one = add(one, scal(X(d, b, c), w2[a][d]))
                        if w2[d][b] and X(a, d, c):
                            one = add(one, scal(-X(a, d, c), w2[d][b]))
                        if w2[d][c] and X(a, b, d):
                            one = add(one, scal(-X(a, b, d), w2[d][c]))
                    if one:
                        acc = add(acc, wedge(one, e(c)))
                    if X(a, b, c) != 0 and self.T[c]:
                        acc = add(acc, scal(X(a, b, c), self.T[c]))
                out[a][b] = acc
        return out


def ads_subs(F=None, G=None, R1=None, R2=None, a=0):
    F = 1 + r**2 if F is None else F
    G = 1 + r**2 if G is None else G
    R1 = r if R1 is None else R1
    R2 = r if R2 is None else R2
    sub = {}
    for J, f in ((U, sp.sqrt(F)), (V, sp.sqrt(G)), (P, R1), (Q, R2)):
        for kk in range(NJ + 1):
            sub[J[kk]] = sp.diff(f, r, kk)
    for kk in range(1, NJ + 1):
        sub[A[kk]] = sp.diff(a, r, kk)
    return sub


def density(geo, alpha, beta, delta=None):
    """2d density Lt (per dt dr, per pi^3) of 4 int_0^1 ds P(theta', R_s'), P = alpha trR^4 + beta (trR^2)^2,
    relative to omega_ref' = omega_ref + delta (delta given in components, default 0)."""
    if delta:
        dM = Geometry.matrix(delta)
        thc = dict(geo.comp)
        for key, x in delta.items():
            thc[key] = thc.get(key, 0) - x
        thc = {k_: x for k_, x in thc.items() if sp.simplify(x) != 0}
        th = Geometry.matrix(thc)
        Rref = madd(geo.Rref, geo.covD(delta), mmul(dM, dM))
        Dth = madd(geo.covD(thc), mmul(dM, th), mmul(th, dM))
    else:
        th, Rref, Dth = geo.theta, geo.Rref, geo.covD(geo.comp)
    Rs = mexpand(madd(Rref, mscal(s, Dth), mscal(s**2, mmul(th, th))))
    R2m = mexpand(mmul(Rs, Rs))
    R3m = mexpand(mmul(R2m, Rs))
    t1 = tr(mmul(th, R3m)).get(FULL, 0)
    t2 = wedge(tr(mmul(th, Rs)), tr(R2m)).get(FULL, 0)
    y = 4 * sp.integrate(sp.expand(alpha * t1 + beta * t2), (s, 0, 1))
    return sp.expand(y * u * q * p**4 / v)


def charge(L):
    return sp.expand(sp.diff(L, A[1]) - Dr(sp.diff(L, A[2])) + Dr(Dr(sp.diff(L, A[3]))))


ALPHA, BETA = sp.Rational(1, 192), sp.Rational(-1, 768)       # (2pi)^4 X8 = trR^4/192 - (trR^2)^2/768

# ---------------------------------------------------------------------------------------------------------------
print('== A  connection and curvature of the ansatz')
geo = Geometry()
claim('omega_ref + theta is metric compatible and torsion free', geo.ok_metric and geo.ok_torsion)
SV = ads_subs()


def ads_curvature_ok(g):
    R = madd(g.Rref, g.covD(g.comp), mmul(g.theta, g.theta))
    for a in range(D):
        for b in range(D):
            target = scal(-ETA[b], e(a, b)) if a != b else {}
            for c in add(R[a][b], scal(-1, target)).values():
                if sp.simplify(sp.sympify(c).subs(SV)) != 0:
                    return False
    return True


claim('global AdS7 (F = G = 1 + r^2, R1 = R2 = r): R^a_b = -e^a ^ e_b exactly', ads_curvature_ok(geo))
control('Fubini--Study with holomorphic curvature 2', not ads_curvature_ok(Geometry(hol=2)))
control('fibration d eta = J', not ads_curvature_ok(Geometry(fibre=1)))
# Einstein--Hilbert normalization of the Kaluza--Klein charge: J = dL/da' gives J = M a for slow Kerr
th_, ph_, M_, aK = sp.symbols('theta phi M a_K', positive=True)
pK = (1 / (16 * sp.pi)) * sp.integrate(sp.integrate(r**2 * sp.sin(th_) * (r * sp.sin(th_))**2, (th_, 0, sp.pi)),
                                       (ph_, 0, 2 * sp.pi)) * sp.diff(-2 * M_ * aK / r**3, r)
claim('Einstein--Hilbert: dL/da\' = J = M a on slowly rotating Kerr (sign and normalization of the KK charge)',
      sp.simplify(pK - M_ * aK) == 0, f'{sp.simplify(pK)}')

# ---------------------------------------------------------------------------------------------------------------
_stop_before('B')
print('== B  Kaluza--Klein Hopf charge of global AdS7')
La, Lb = density(geo, 1, 0), density(geo, 0, 1)
qa, qb = charge(La), charge(Lb)
qX = sp.expand(ALPHA * qa + BETA * qb)
cA, cB = sp.simplify(qa.subs(SV)), sp.simplify(qb.subs(SV))
cX = sp.simplify(qX.subs(SV))
claim('charge of Lt on global AdS7 = 1/8, independent of r', cX == sp.Rational(1, 8), f'{cX}')
print(f'      J_KK(vac) = -(N s_o/8) x {cX} = {-cX / 8} s_o N')
claim('J_KK(vac) = -s_o N/64', -cX / 8 == sp.Rational(-1, 64))
# nut localization: weights w = (1,1,1) of xi on R^6 = C^3, mu = diag of 2x2 rotation blocks
w = (1, 1, 1)
trmu2, trmu4 = -2 * sum(x**2 for x in w), 2 * sum(x**4 for x in w)
claim('trR^4 part = -8 tr(mu^4)/e(w)  (= -48)', cA == -8 * trmu4, f'{cA}')
claim('(trR^2)^2 part = -8 (tr mu^2)^2/e(w)  (= -288)', cB == -8 * trmu2**2, f'{cB}')
p1w, p2w = sum(x**2 for x in w), w[0]**2 * w[1]**2 + w[0]**2 * w[2]**2 + w[1]**2 * w[2]**2
X8w = sp.Rational(1, 48) * (sp.Rational(p1w**2, 4) - p2w)
claim('J_KK(vac) = s_o N X8(w)/e(w) with X8 = (p1^2/4 - p2)/48 at w = (1,1,1) (= -1/64)', -cX / 8 == X8w,
      f'X8(w) = {X8w}')
control('weight of (trR^2)^2 changed from -1/768 to -1/512',
        sp.simplify((qa / 192 - qb / 512).subs(SV)) != sp.Rational(1, 8),
        f'{sp.simplify((qa / 192 - qb / 512).subs(SV))}')
qsq = sp.simplify(qX.subs(ads_subs(R2=r * sp.sqrt(1 + 1 / r))))
control('squashed S^5 (R2 = r sqrt(1 + 1/r)): the charge depends on r', sp.diff(qsq, r) != 0)

# ---------------------------------------------------------------------------------------------------------------
_stop_before('C')
print('== C  falloffs: which deformations of the state change the charge at infinity')
eps, z = sp.symbols('epsilon z', positive=True)


def prof_subs(prof):
    sub = {}
    for J, f in zip((U, V, P, Q), prof[:4]):
        for kk in range(NJ + 1):
            sub[J[kk]] = sp.diff(f, r, kk)
    for kk in range(1, NJ + 1):
        sub[A[kk]] = sp.diff(prof[4], r, kk)
    return sub


base = [sp.sqrt(1 + r**2), sp.sqrt(1 + r**2), r, r, 0]
lin_zero = True
for k in range(1, 8):
    for i in range(5):
        prof = list(base)
        if i < 2:
            prof[i] = sp.sqrt((1 + r**2) * (1 + eps / r**k))
        elif i < 4:
            prof[i] = r * (1 + eps / r**k)
        else:
            prof[4] = eps / r**k
        val = qX.subs(prof_subs(prof))
        if sp.simplify(sp.diff(val, eps).subs(eps, 0)) != 0:
            lin_zero = False
claim('linear response of the charge around AdS7 vanishes for every profile and falloff r^-1 .. r^-7', lin_zero)
fF, gG, xX, yY, jJ, Om = sp.symbols('f g x y j Omega')


def lead_power(k, order=3):
    prof = [sp.sqrt((1 + r**2) * (1 + fF / r**k)), sp.sqrt((1 + r**2) * (1 + gG / r**k)), r * (1 + xX / r**k),
            r * (1 + yY / r**k), Om + jJ / r**k]
    val = (qX.subs(prof_subs(prof)) - sp.Rational(1, 8)).subs(r, 1 / z)
    ser = sp.expand(sp.series(val, z, 0, order).removeO())
    terms = [t for t in sp.Add.make_args(ser) if t != 0]
    return min((t.as_coeff_exponent(z)[1] for t in terms), default=None)


lp1 = lead_power(1)
control('a relative r^-1 deformation (a change of boundary data) shifts the charge at infinity', lp1 == 0,
        f'leading z^{lp1}')
lp2 = lead_power(2)
claim('relative r^-2 deformations of all profiles: charge - 1/8 = O(r^-2)', lp2 == 2, f'z^{lp2}')
lp3 = lead_power(3)
claim('relative r^-3 deformations: no term through O(r^-2)', lp3 is None, f'{lp3}')
# high-precision scaling at large radius in the rational coordinate r = (x^2 - 1)/(2x), sqrt(1 + r^2) = (x^2 + 1)/(2x)
import random
XX = sp.Symbol('x', positive=True)
RR, WW = (XX**2 - 1) / (2 * XX), (XX**2 + 1) / (2 * XX)
DRDX = sp.diff(RR, XX)


def jets_x(f):
    out = [f]
    for _ in range(NJ):
        out.append(sp.cancel(sp.diff(out[-1], XX) / DRDX))
    return out


mp.mp.dps = 200
FQ = sp.lambdify([s_ for J in (U, V, P, Q) for s_ in J] + A[1:], qX - sp.Rational(1, 8), 'mpmath')


def slopes(prof, xs=(10**4, 10**5, 10**6)):
    fs = []
    for f in prof[:4]:
        fs += [sp.lambdify(XX, g, 'mpmath') for g in jets_x(f)]
    fs += [sp.lambdify(XX, g, 'mpmath') for g in jets_x(prof[4])[1:]]
    vals = [FQ(*[g(mp.mpf(x0)) for g in fs]) for x0 in xs]
    return [mp.log(abs(vals[i + 1] / vals[i])) / mp.log(10) for i in range(len(vals) - 1)], vals


random.seed(11)


def rnd(n):
    return [sp.Rational(random.randint(-10**3, 10**3), random.randint(1, 10**3)) for _ in range(n)]


for k, expect in ((3, -5), (4, -8)):
    c = rnd(5)
    sl, _ = slopes([WW * (1 + c[0] / XX**k), WW * (1 + c[1] / XX**k), RR * (1 + c[2] / XX**k),
                    RR * (1 + c[3] / XX**k), c[4] / XX**k])
    claim(f'relative r^-{k} deformations (random rational point, 200 digits): charge - 1/8 ~ r^{expect}',
          all(abs(x_ - expect) < 1e-6 for x_ in sl), ', '.join(mp.nstr(x_, 8) for x_ in sl))
ok_bh, info = True, []
for trial in range(3):
    f4, f6, g4, g6, x4, x6, y6, j6, Om_ = rnd(9)
    sl, vals = slopes([WW * (1 + f4 / XX**4 + f6 / XX**6), WW * (1 + g4 / XX**4 + g6 / XX**6),
                       RR * (1 + x4 / XX**4 + x6 / XX**6), RR * (1 + x4 / XX**4 + y6 / XX**6), Om_ + j6 / XX**6])
    ok_bh = ok_bh and all(x_ < -11.99 for x_ in sl)
    info.append(mp.nstr(sl[-1], 6))
claim('black-hole falloffs (r^-4 warp, r^-6 mass, squashing, rotation; 3 random rational points): '
      'charge - 1/8 = O(r^-12)', ok_bh, 'slopes ' + ', '.join(info))

# ---------------------------------------------------------------------------------------------------------------
_stop_before('D')
print('== D  representative independence (dimension count)')
phi = P[1] * Q[0]**2 / U[0] + V[1] * P[0]**3          # arbitrary field-dependent functions
chi = Q[1] * U[1] / P[0] + Q[0]
delta2d = {(0, 1, 0): phi, (1, 0, 0): phi, (0, 1, 1): chi, (1, 0, 1): chi}   # so(1,1) change of the 2d block
Ld = density(geo, ALPHA, BETA, delta2d)
qd = charge(Ld)
claim('arbitrary field-dependent change of the 2d block of omega_ref: same charge for every state',
      sp.simplify(qd - qX) == 0)
claim('... while the 2d densities differ (the representatives are not equal)', sp.simplify(Ld - (ALPHA * La + BETA * Lb)) != 0)
deltaF = {}
for i in range(4):
    for j in range(4):
        if JC[i][j]:
            deltaF[(3 + i, 3 + j, 2)] = JC[i][j] * Q[1] / P[0]       # rotation of CP2 along the fibre
Lf = density(geo, ALPHA, BETA, deltaF)
qf = charge(Lf)
dqf = sp.simplify((qf - qX).subs(ads_subs(R2=r * (1 + 1 / r**6))) - (qf - qX).subs(SV))
control('a reference with a component along the fibre (not basic): charge changes with the state', dqf != 0)

# ---------------------------------------------------------------------------------------------------------------
_stop_before('E')
print('== E  entropy function: a term linear in omega is a constant shift of the Hopf charge')
om, Jp, Qe, lam, n0 = sp.symbols('omega J_psi Q lambda n0')
Dl = (3 * om + 2 * sp.pi * sp.I * n0) / 2
Ifun = Dl**4 / (24 * om**3)
EF = lambda J, lm: -Ifun - lm * om - om * J + Dl * Qe
claim('-I - lambda omega - omega J_psi + Delta Q  =  (same with lambda = 0) at J_psi + lambda (exact)',
      sp.simplify(EF(Jp, lam) - EF(Jp + lam, 0)) == 0)
IT = sp.Rational(1, 48) * (-(3 * om**4) + (3 * om**2)**2 / 4) / om**3      # T-only part of I8^(1) / e at w = om(1,1,1)
claim('T-only part of the order-N anomaly polynomial at equal rotations: I_N^T/N = -omega/64',
      sp.simplify(IT + om / 64) == 0)
DlN = sp.Symbol('Delta')
I8N = sp.Rational(1, 48) * (-DlN**4 - 3 * om**4 + (3 * om**2 - 2 * DlN**2)**2 / 4) / om**3   # order-N part
claim('order-N part (N I8(1) - N p2(N)/24)/e: -Delta^2/(16 omega) - omega/64',
      sp.simplify(I8N - (-DlN**2 / (16 * om) - om / 64)) == 0)
lin = sp.series((-DlN**2 / (16 * om)).subs(DlN, (3 * om - 2 * sp.pi * sp.I) / 2), om, 0, 2).removeO()
claim('on 2 Delta - 3 omega = -2 pi i the mixed part gives -9 omega/64, the T-only part -omega/64, total -5/32',
      sp.simplify(lin.coeff(om, 1) + sp.Rational(9, 64)) == 0 and sp.Rational(-9, 64) - sp.Rational(1, 64) == sp.Rational(-5, 32))
# gravity: S(J_phys) = S_KK(J_KK) with J_KK = J_phys + c; the index requires c = lambda = -N/64 (BDHM sign)
cK = sp.Symbol('c')
claim('S_KK(J_phys + c) equals the Legendre transform with -c omega in I: c = J_KK(vac) enters like lambda',
      sp.simplify(EF(Jp + cK, 0) - EF(Jp, cK)) == 0)
mp.mp.dps = 40
# numerical first-order check at delta = 0.4 (printed charges; per plane J, per charge Q, units N^3)
ROWS = load_rows()


def S0(Jpl, Qc, guess):
    f = lambda w_: -((3 * w_ - 2j * mp.pi) / 2)**4 / (24 * w_**3) - 3 * w_ * Jpl + (3 * w_ - 2j * mp.pi) / 2 * Qc
    df = lambda w_: mp.diff(f, w_)
    ws = mp.findroot(df, guess)
    return f(ws), ws


if ROWS is None:
    print('SKIP  envelope: dS/dJ (per plane) = -3 omega* at delta = 0.4 (needs %s, not distributed)'
          % ROWS_FILE.relative_to(VERIFICATION))
else:
    J04, Q04 = mp.mpf(ROWS['0.4']['J']), mp.mpf(ROWS['0.4']['Q'])
    Sa, wa = S0(J04, Q04, mp.mpc('0.38', '0.54'))
    hJ = mp.mpf('1e-12')
    Sb, wb = S0(J04 + hJ, Q04, wa)
    claim('envelope: dS/dJ (per plane) = -3 omega* at delta = 0.4 (40 digits)',
          abs((Sb - Sa) / hJ + 3 * wa) < mp.mpf('1e-9'), mp.nstr((Sb - Sa) / hJ + 3 * wa, 3))
    print(f'      omega*(0.4) from the printed charges: {mp.nstr(wa, 8)};  Im S0/N^3 = {mp.nstr(Sa.imag, 3)}')

# ---------------------------------------------------------------------------------------------------------------
_stop_before('F')
print('== F  comparison with printed black-hole data (opened after B-E were recorded)')


def INN(w_, n0_=-1):
    return (1j * mp.pi**3 * n0_ / (4 * w_**2) + 3 * mp.pi**2 / (8 * w_) - 3j * mp.pi * n0_ / 16 - 5 * w_ / 32)


if ROWS is None:
    print('SKIP  part F: 6 claims and 2 controls (needs %s, not distributed)' % ROWS_FILE.relative_to(VERIFICATION))
else:
    rows = [(r['delta'], r['J'], r['Q'], r['omega_re'], r['omega_im'], r['minus_Re_IN_over_N'], r['residual'])
            for r in ROWS.values()]
    for d_, Js, Qs, wr, wi, reI, res in rows:
        S_, ws = S0(mp.mpf(Js), mp.mpf(Qs), mp.mpc(wr, wi))
        w_print = mp.mpc(wr, wi)
        claim(f'delta = {d_}: omega* from (J, Q) agrees with the printed value to its digits',
              abs(ws - w_print) < 5e-6 * max(1, abs(w_print)), mp.nstr(ws, 8))
        val = -INN(ws).real
        claim(f'delta = {d_}: -Re I_N/N = {reI} reproduced', abs(val - mp.mpf(reI)) < 2e-6 * abs(mp.mpf(reI)) + 1e-6,
              mp.nstr(val, 10))
        sh = ws.real / 64
        print(f'      delta = {d_}: vacuum term Re omega*/64 = {mp.nstr(sh, 6)};  residual {res} = '
              f'{mp.nstr(abs(mp.mpf(res)) / sh, 2)} of it; as an error of the omega^1 coefficient: '
              f'{mp.nstr(abs(mp.mpf(res)) / ws.real, 2)} (absolute, against 5/32)')
        if d_ == '0.9':
            lc = ROWS['0.9']['last_change']
            print(f'      delta = 0.9: last TP_NH change {lc} = {mp.nstr(mp.mpf(lc) / sh, 2)} of the vacuum term; '
                  f'as a coefficient error {mp.nstr(mp.mpf(lc) / ws.real, 2)}')
    w04 = mp.mpc(ROWS['0.4']['omega_re'], ROWS['0.4']['omega_im'])
    r04 = mp.mpf(ROWS['0.4']['residual'])
    control('omitted vacuum term: residual at delta = 0.4 is Re omega*/64, not %s' % mp.nstr(-r04, 2),
            abs(r04 - w04.real / 64) > 100 * abs(r04))
    control('reversed vacuum term (coefficient -1/8): residual at delta = 0.4 is 2 Re omega*/64',
            abs(r04 - 2 * w04.real / 64) > 100 * abs(r04))

print(f'\n{NPASS} PASS, {NFAIL} FAIL   ({time.time() - T0:.0f} s)'
      + ('' if ROWS is not None else '; 7 claims and 2 controls skipped (black-hole data not distributed)'))
sys.exit(1 if NFAIL else 0)
