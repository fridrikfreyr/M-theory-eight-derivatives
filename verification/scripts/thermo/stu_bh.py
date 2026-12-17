#!/usr/bin/python3
"""stu_bh.py -- static magnetic BPS black holes of the STU model with unequal fluxes (AdS4 x S^7/Z_k), order N^{1/2}.

Regression script (PASS/FAIL claims with controls).  Units as in universal_twist.py:
    Lambda = k N dS/S0 + (3/2)(k^2-1)/24.
Configurations are parametrized by rational y_a with y1 y2 y3 y4 = 1: horizon scalars X_a = y_a^2 (Cvetic et al.,
hep-th/9903214), Delta_a = 2 X_a / sum X, fluxes n_a = 2(1-g) p_a with p_a proportional to Delta_a (1 - Delta_a).
    A: y = (1, 1, 3/2, 2/3)      two equal fluxes, p = (3492, 3492, 567, 2192)/9743
    B: y = (1, 2/3, 6/5, 5/4)    four different fluxes
(these are not the points A16, B16 of stu_unequal.py).

Parts (default A--D; --slow adds E, F; with --slow 21 claims, 366 s, 1.7 GB, one core):
  A  field theory: the twisted index (2210.09318v4 (4.44), (4.36)) at its real critical point Delta_a; Lambda_FT exact.
  B  four-dimensional near horizon: X_a = Delta_a (Pi Delta)^(-1/4), v1, v2 rational; scalar and Einstein
     equations exact; S0 proportional to v2 as the index.
  C  eleven-dimensional uplift (Cvetic et al. hep-th/9903214, U(1)^4 truncation; equation numbers not checked):
     metric, G4 and nabla G at a point of S^7 to 90 digits; Einstein and Maxwell equations to < 1e-80 (control: wrong sign of the flux term).
  D  rational structure: g/Dt^(2/3), R/Dt^(2/3), G, nabla G have rational coordinate components at rational points.
  E  (--slow) exact pointwise value of the local action on the uplift (frame data in Q(sqrt q), mapped to F_p by one
     root per prime q): the universal twist gives 149760 at an internal point (control: reversed orientation 172800).
  F  (--slow) configuration A at mu = (1/3, 2/5, 1/4): the stored exact value of L(R', G', DG') (reconstructed from
     20 primes and checked at 12 more; that reconstruction is not part of this script) agrees with 4 fresh primes.
Run (from the verification directory): OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/stu_bh.py [--slow]
"""
import itertools, sys, time
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np
import mpmath as mp
import sympy as sp

FOURD = Path(__file__).resolve().parents[1] / 'fourd'
sys.path.insert(0, str(FOURD))
import geometry as geo

mp.mp.dps = 90
D = 11
NPASS = NFAIL = 0
CONFIGS = {'T': (1, 1, 1, 1), 'A': (1, 1, Fr(3, 2), Fr(2, 3)), 'B': (1, Fr(2, 3), Fr(6, 5), Fr(5, 4))}
MU0 = [Fr(1, 3), Fr(2, 5), Fr(1, 4)]
# exact L(R', G', DG') of configuration A at MU0 (20 primes, checked at 12 more; denominator 2^21 3^14 5 59^8 311^8,
# 59 * 311 = 18349 = numerator of Dt = 18349/25920)
LA_MU0 = Fr(-3002526932242417531162804198970237211661808704257564919471, 644461065071597961700874216124767412460128829440)


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


# ------------------------------------------------------------------ A. field theory
def lambda_ft(Dl):
    Dl = [sp.Rational(x) for x in Dl]
    w = [d * (1 - d) for d in Dl]
    p = [x / sum(w) for x in w]
    P = sp.Mul(*Dl)
    c = [sp.Mul(*[Dl[a] + Dl[b] for b in range(4) if b != a]) / (8 * P) * sum(Dl[b] for b in range(4) if b != a)
         for a in range(4)]
    A = sum(p[a] / Dl[a] for a in range(4))
    L = -sp.Rational(1, 16) + sum(1 / x for x in Dl) / 8 - sum(p[a] * c[a] / Dl[a] for a in range(4)) / A
    return p, sp.nsimplify(L), sp.sqrt(P) * A


def config(y):
    y = [sp.Rational(a) for a in y]
    assert sp.Mul(*y) == 1
    X = [a ** 2 for a in y]
    Dl = [2 * a / sum(X) for a in X]
    p, L, S0 = lambda_ft(Dl)
    Q = [-2 * a for a in p]                     # F^a = Q_a vol(H2, unit), sum Q = -2 (twist, g = 1/2, L = 1)
    V = -sum(X[i] * X[j] for i in range(4) for j in range(i + 1, 4))
    K = sum(Q[i] ** 2 / X[i] ** 2 for i in range(4))
    w = sp.Symbol('w', positive=True)
    ws = sp.solve(sp.Eq(-w, V / 2 + K * w ** 2 / 4), w)
    assert len(ws) == 1
    v2 = 1 / ws[0]
    v1 = 1 / (-(V / 2 - K * ws[0] ** 2 / 4))
    return dict(y=y, X=X, Delta=Dl, p=p, Q=Q, Lambda=L, S0=S0, v1=sp.nsimplify(v1), v2=sp.nsimplify(v2), w=ws[0])


def part_A():
    for name in ('A', 'B'):
        c = config(CONFIGS[name])
        Dl, p = c['Delta'], c['p']
        # stationarity of log(sum p/Delta) + (1/2) sum log Delta on sum Delta = 2
        gr = [sp.Rational(1, 2) / d - p[a] / (d ** 2 * sum(p[b] / Dl[b] for b in range(4))) for a, d in enumerate(Dl)]
        claim('A1%s Delta = %s is a critical point of the twisted index for p = %s' % (name, Dl, p),
              all(sp.simplify(g - gr[0]) == 0 for g in gr) and sum(Dl) == 2)
        claim('A2%s Lambda_FT = %s = %.10f' % (name, c['Lambda'], float(c['Lambda'])), c['Lambda'].is_Rational)
    cT = config(CONFIGS['T'])
    claim('A3 control: y = (1,1,1,1) gives the universal twist, Lambda_FT = -33/16', cT['Lambda'] == sp.Rational(-33, 16))
    Dbad = [sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(2, 3)]
    pA = config(CONFIGS['A'])['p']
    gr = [sp.Rational(1, 2) / d - pA[a] / (d ** 2 * sum(pA[b] / Dbad[b] for b in range(4))) for a, d in enumerate(Dbad)]
    claim('A4 control: another Delta is not critical for the fluxes of A', not all(sp.simplify(g - gr[0]) == 0 for g in gr))


# ------------------------------------------------------------------ B. 4d near horizon
def part_B():
    a = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    ph = sp.symbols('q1:4')
    for name in ('A', 'B'):
        c = config(CONFIGS[name])
        X, Q, ws = c['X'], c['Q'], c['w']
        Xs = [sp.exp(-sum(a[i][k] * ph[k] for k in range(3)) / 2) for i in range(4)]
        Veff = (-sum(Xs[i] * Xs[j] for i in range(4) for j in range(i + 1, 4))
                + sum((Q[i] * ws) ** 2 / Xs[i] ** 2 for i in range(4)) / 2)
        sol = sp.solve([sp.Eq(Xs[i], X[i]) for i in range(3)], ph, dict=True)[0]
        res = [sp.simplify(sp.diff(Veff, q).subs(sol)) for q in ph]
        claim('B1%s scalar equations exact at X = %s; v1 = %s, v2 = %s' % (name, X, c['v1'], c['v2']),
              all(r == 0 for r in res) and c['v1'].is_Rational and c['v2'].is_Rational)
        ratio = [X[i] / c['Delta'][i] for i in range(4)]
        claim('B2%s X_a proportional to Delta_a, and S0/S0(twist) = v2/(1/2) = 2 sqrt(Pi Delta) sum p/Delta'
              % name, len(set(ratio)) == 1 and sp.simplify(c['v2'] - c['S0']) == 0)
    # control: the non-BPS branch -- flip one flux sign keeps the equations solvable but breaks the twist sum
    c = config(CONFIGS['A'])
    claim('B3 control: sum of fluxes = -2 (twist); flipping one flux violates it', sum(c['Q']) == -2 and
          sum(c['Q']) - 2 * c['Q'][0] != -2)


# ------------------------------------------------------------------ C. 11d uplift (Cvetic et al. hep-th/9903214)
CO = sp.symbols('t rho x yy u1 u2 u3 f1 f2 f3 f4', real=True)


def build(Xv, Qv, v1, v2, sG=1, sT=-1, angles=False):
    t, rho, x, yy, u1, u2, u3 = CO[:7]
    X = [sp.nsimplify(a) for a in Xv]
    Q = [sp.nsimplify(a) for a in Qv]
    mu = ([sp.cos(u1), sp.sin(u1) * sp.cos(u2), sp.sin(u1) * sp.sin(u2) * sp.cos(u3), sp.sin(u1) * sp.sin(u2) * sp.sin(u3)]
          if angles else [u1, u2, u3, sp.sqrt(1 - u1 ** 2 - u2 ** 2 - u3 ** 2)])
    Dt = sum(X[i] * mu[i] ** 2 for i in range(4))
    A = [Q[i] * (1 / yy - 1) for i in range(4)]          # A^i_x, F^i = Q_i dx^dyy/yy^2, A = 0 at the point
    d = lambda fn: [sp.diff(fn, cc) for cc in CO]
    Dphi = [[int(j == 7 + i) + (A[i] / 2 if j == 2 else 0) for j in range(D)] for i in range(4)]   # dphi_i + g A^i
    dmu = [d(m) for m in mu]
    g = sp.zeros(D, D)
    w4 = Dt ** sp.Rational(2, 3)
    g[0, 0] = -w4 * v1 * rho ** 2
    g[1, 1] = w4 * v1 / rho ** 2
    g[2, 2] += w4 * v2 / yy ** 2
    g[3, 3] += w4 * v2 / yy ** 2
    wi = 4 * Dt ** sp.Rational(-1, 3)                     # g^-2 = 4
    for i in range(4):
        for a in range(D):
            for b in range(D):
                g[a, b] += wi / X[i] * (dmu[i][a] * dmu[i][b] + mu[i] ** 2 * Dphi[i][a] * Dphi[i][b])
    U = sum(X[i] ** 2 * mu[i] ** 2 - Dt * X[i] for i in range(4))
    Gc = {}

    def add(idx, val):
        s, idx = 1, list(idx)
        for i in range(4):
            for j in range(3 - i):
                if idx[j] > idx[j + 1]:
                    idx[j], idx[j + 1] = idx[j + 1], idx[j]
                    s = -s
        if len(set(idx)) == 4:
            Gc[tuple(idx)] = Gc.get(tuple(idx), 0) + s * val
    add((0, 1, 2, 3), -sG * U * v1 * v2 / yy ** 2)        # -2 g U eps4
    for i in range(4):
        sF = Q[i] * v1 / v2                                 # *F^i = sF dt ^ drho
        dm2 = d(mu[i] ** 2)
        for a in range(D):
            for b in range(D):
                cc = dm2[a] * Dphi[i][b]
                if cc != 0:
                    add((a, b, 0, 1), sT * 2 / X[i] ** 2 * cc * sF)   # (1/2g^2) X^-2 d(mu^2) ^ Dphi ^ *F
    return g, Gc, Dt


def numeric_point(g, Gc, pt):
    sub = dict(zip(CO, pt))
    f = lambda e: mp.mpf(sp.N(e.subs(sub), 100)) if e != 0 else mp.mpf(0)
    z = lambda *s: np.full(s, mp.mpf(0), dtype=object)
    g0 = np.array([[f(g[a, b]) for b in range(D)] for a in range(D)], dtype=object)
    dg, ddg = z(D, D, D), z(D, D, D, D)
    for a in range(D):
        for b in range(a, D):
            if g[a, b] == 0:
                continue
            for c in range(D):
                e1 = sp.diff(g[a, b], CO[c])
                dg[a, b, c] = dg[b, a, c] = f(e1)
                for e in range(c, D):
                    v = f(sp.diff(e1, CO[e])) if e1 != 0 else mp.mpf(0)
                    ddg[a, b, c, e] = ddg[b, a, c, e] = ddg[a, b, e, c] = ddg[b, a, e, c] = v
    G, dG = z(D, D, D, D), z(D, D, D, D, D)
    for idx, val in Gc.items():
        v0, dv = f(val), [f(sp.diff(val, c)) for c in CO]
        for p in itertools.permutations(range(4)):
            s = geo.perm_sign(p)
            ii = tuple(idx[k] for k in p)
            G[ii] = s * v0
            for c in range(D):
                dG[(c,) + ii] = s * dv[c]
    return g0, dg, ddg, G, dG


def curvature(g0, dg, ddg):
    gi = np.array(mp.inverse(mp.matrix(g0.tolist())).tolist(), dtype=object)
    low = np.einsum('knm->kmn', dg) + np.einsum('kmn->kmn', dg) - np.einsum('mnk->kmn', dg)
    Gam = np.einsum('lk,kmn->lmn', gi, low) / 2
    dlow = np.einsum('knms->kmns', ddg) + ddg - np.einsum('mnks->kmns', ddg)
    dgi = -np.einsum('la,abs,bk->lks', gi, dg, gi)
    dGam = (np.einsum('lks,kmn->lmns', dgi, low) + np.einsum('lk,kmns->lmns', gi, dlow)) / 2
    Rup = (np.einsum('lmns->lmsn', dGam) - dGam + np.einsum('lsk,kmn->lmsn', Gam, Gam)
           - np.einsum('lnk,kms->lmsn', Gam, Gam))
    return Gam, np.einsum('ak,kmsn->amsn', g0, Rup)


def cov_dG(Gam, G, dG):
    corr = np.einsum('kpm,kabc->pmabc', Gam, G)
    return dG - (corr - np.einsum('pnmrs->pmnrs', corr) + np.einsum('prmns->pmnrs', corr)
                 - np.einsum('psmnr->pmnrs', corr))


def frame_numeric(g0):
    M = mp.matrix(g0.tolist())
    S = mp.matrix(D - 1, D - 1)
    for a in range(1, D):
        for b in range(1, D):
            S[a - 1, b - 1] = M[a, b]
    Li = mp.inverse(mp.cholesky(S))
    E = np.full((D, D), mp.mpf(0), dtype=object)
    E[0, 0] = 1 / mp.sqrt(-M[0, 0])
    for a in range(1, D):
        for b in range(1, D):
            E[a, b] = Li.T[a - 1, b - 1]
    return E


def to_frame(T, E):
    for _ in range(T.ndim):
        T = np.tensordot(T, E, axes=([0], [0]))
    return T


def coord_data(name, mu, sT=-1, angles=False):
    c = config(CONFIGS[name])
    g, Gc, Dt = build(c['X'], c['Q'], c['v1'], c['v2'], 1, sT, angles)
    g0, dg, ddg, G, dG = numeric_point(g, Gc, [0, 1, 0, 1] + list(mu) + [0] * 4)
    Gam, R = curvature(g0, dg, ddg)
    return g0, R, G, cov_dG(Gam, G, dG), mp.mpf(sp.N(Dt.subs(dict(zip(CO[4:7], mu))), 100))


def part_C():
    for name in ('A', 'B'):
        g0, R, G, DG, Dt = coord_data(name, MU0)
        E = frame_numeric(g0)
        ein, mx = geo.eom_residuals(to_frame(R, E), to_frame(G, E), to_frame(DG, E))
        r = (max(abs(x) for x in ein.flat), max(abs(x) for x in mx.flat))
        claim('C1%s 11d Einstein and Maxwell equations at mu = (1/3, 2/5, 1/4): residuals %s' % (name, [mp.nstr(x, 3) for x in r]),
              max(r) < mp.mpf(10) ** -80)
    g0, R, G, DG, Dt = coord_data('A', MU0, sT=1)
    E = frame_numeric(g0)
    ein, mx = geo.eom_residuals(to_frame(R, E), to_frame(G, E), to_frame(DG, E))
    claim('C2 control: opposite sign of the flux term violates the Maxwell equation', max(abs(x) for x in mx.flat) > 1)
    return


# ------------------------------------------------------------------ D, E, F. exact pointwise values
def rec(z, tol=80):
    q = Fr(mp.nstr(z, 88)).limit_denominator(10 ** 40)
    if abs(z - mp.mpf(q.numerator) / q.denominator) >= mp.mpf(10) ** -tol:
        raise ValueError('not rational: %s' % mp.nstr(z, 20))
    return q


def exact_coord(name, mu, angles=False):
    g0, R, G, DG, Dt = coord_data(name, mu, angles=angles)
    w = Dt ** (mp.mpf(2) / 3)
    V = np.vectorize(rec, otypes=[object])
    return V(g0 / w), V(R / w), V(G), V(DG), rec(Dt)


def ldl(gh):
    n = gh.shape[0]
    L = [[Fr(int(i == j)) for j in range(n)] for i in range(n)]
    d = [Fr(0)] * n
    for j in range(n):
        d[j] = gh[j, j] - sum(L[j][k] ** 2 * d[k] for k in range(j))
        for i in range(j + 1, n):
            L[i][j] = (gh[i, j] - sum(L[i][k] * L[j][k] * d[k] for k in range(j))) / d[j]
    return np.array(L, dtype=object), d


def sqrt_mod(a, p):
    a %= p
    if a == 0:
        return 0
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    zz = next(z for z in range(2, p) if pow(z, (p - 1) // 2, p) == p - 1)
    m, c, t, r = s, pow(zz, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i, tt = 0, t
        while tt != 1:
            tt = tt * tt % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, b * b % p, t * b * b % p, r * b % p
    return r


def sqfree(x):
    n = abs(x).numerator * abs(x).denominator
    c = 1
    for q, e in sp.factorint(n).items():
        if e % 2:
            c *= q
    return c


def primes_ok(d, n, skip=0):
    qs = {q for x in d for q in sp.factorint(sqfree(x))}
    out, p = [], 700000
    while len(out) < n + skip:
        p -= 1
        if p % 4 == 1 and sp.isprime(p) and all(sqrt_mod(q % p, p) for q in qs):
            out.append(p)
    return out[skip:]


def density_mod_p(gh, Rc, Gc, DGc, Dt, p, orient=-1):
    """L(R', G', DG') mod p.  The orthonormal frame is L^-T diag(1/sqrt|d|); sqrt|d_a| = s_a prod sqrt(q),
    one root per prime q (a ring homomorphism to F_p).  orient = -1 reverses frame vector 1: the u-coordinates are
    oppositely oriented to the angle coordinates in which the uplift reproduces the orientation of the GV uplift."""
    import evaluate as ev
    import fit
    L, d = ldl(gh)
    croot, roots = {}, []
    for x in d:
        c = sqfree(x)
        s_a = sp.sqrt(sp.Rational(abs(x).numerator, abs(x).denominator) / c)
        rc = 1
        for q in sp.factorint(c):
            croot.setdefault(q, sqrt_mod(q % p, p))
            rc = rc * croot[q] % p
        roots.append(fit.modq(Fr(int(s_a.p), int(s_a.q)), p) * rc % p)
    if orient < 0:
        roots[1] = p - roots[1]
    Linv = np.array(sp.Matrix(L.tolist()).inv().tolist(), dtype=object).T
    Ei = np.array([[Fr(int(sp.Rational(Linv[a, b]).p), int(sp.Rational(Linv[a, b]).q)) for b in range(D)]
                   for a in range(D)], dtype=object)
    F = ev.Field(p)
    inv = [pow(r, p - 2, p) for r in roots]

    def tomod(T):
        out = np.zeros(T.shape)
        for idx, v in np.ndenumerate(T):
            if v:
                val = fit.modq(v, p)
                for k in idx:
                    val = val * inv[k] % p
                out[idx] = val * pow(F.i, sum(1 for k in idx if k == 0), p) % p
        return out
    tens = {'R': tomod(to_frame(Rc, Ei)), 'G': tomod(to_frame(Gc, Ei) / Dt), 'D': tomod(to_frame(DGc, Ei) / Dt)}
    w = ev.weights()
    tot = 0
    for name in ev.CLASSES:
        cl = 0
        for cf, fs in ev.read(name):
            cl = (cl + F.fr(cf) * ev.run(ev.prepare(fs), tens, F)) % p
        tot = (tot + fit.modq(w[name], p) * cl) % p
    return tot


def part_D():
    for name in ('A', 'B'):
        try:
            gh, Rc, Gc, DGc, Dt = exact_coord(name, MU0)
            ok = True
        except ValueError as e:
            ok, Dt = False, str(e)
        claim('D1%s rescaled coordinate data rational at mu = (1/3, 2/5, 1/4) (90 digits, denominators < 1e40); Dt = %s'
              % (name, Dt), ok)
    gh, Rc, Gc, DGc, Dt = exact_coord('A', MU0)
    L, d = ldl(gh)
    det = sp.prod([sp.Rational(x.numerator, x.denominator) for x in d])
    claim('D2 |det g^| is a rational square (so the parity-odd part is rational)', sp.sqrt(abs(det)).is_Rational)


def part_E():
    import fit
    gh, Rc, Gc, DGc, Dt = exact_coord('T', MU0)
    L, d = ldl(gh)
    ps = primes_ok(d, 4)
    res = {p: density_mod_p(gh, Rc, Gc, DGc, Dt, p) for p in ps}
    v = fit.rational({p: res[p] for p in ps[:3]}, {ps[3]: res[ps[3]]})
    claim('E1 universal twist on the STU uplift at an internal point: L = 149760 exactly (= scripts/fourd value)', v == 149760, v)
    r2 = density_mod_p(gh, Rc, Gc, DGc, Dt, ps[0], orient=1)
    claim('E2 control: reversed orientation gives 172800 (the parity-odd classes change sign)', r2 == 172800, r2)


def part_F():
    import fit
    gh, Rc, Gc, DGc, Dt = exact_coord('A', MU0)
    L, d = ldl(gh)
    ps = primes_ok(d, 4, skip=32)
    ok = all(density_mod_p(gh, Rc, Gc, DGc, Dt, p) == fit.modq(LA_MU0, p) for p in ps)
    claim('F1 configuration A at mu = (1/3,2/5,1/4): L(R\',G\',DG\') = %.10g (stored rational, 2^21 3^14 5 59^8 311^8 '
          'in the denominator) agrees at 4 fresh primes %s' % (float(LA_MU0), ps), ok)
    claim('F2 control: the stored value + 1 does not', density_mod_p(gh, Rc, Gc, DGc, Dt, ps[0]) != fit.modq(LA_MU0 + 1, ps[0]))


def main():
    t0 = time.time()
    part_A()
    part_B()
    part_C()
    part_D()
    if '--slow' in sys.argv:
        part_E()
        part_F()
    print('%d passed, %d failed (%.0f s)' % (NPASS, NFAIL, time.time() - t0))
    sys.exit(1 if NFAIL else 0)


if __name__ == '__main__':
    main()
