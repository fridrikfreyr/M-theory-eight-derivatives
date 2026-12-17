#!/usr/bin/python3
"""fit.py -- from the point values of points.py to the four-dimensional Lagrangian.

Usage: /usr/bin/python3 -B scripts/fourd/fit.py --set s7 LOGS...
Steps (all exact: residues mod each prime, rationals by CRT and reconstruction, checked at every prime):
  1. per configuration, separate the orders lambda^0..lambda^8 (lambda^0 from the configuration-
     independent run at lambda = 0); check that the odd orders vanish where lambda < 0 was run;
  2. fit lambda^2 to {F2, FFd} and lambda^4 to the nine invariants of fourd.BASIS4 over all
     configurations (rank and consistency reported);
  3. the Chern-Simons term: Y1 = d phi fitted to gradients of F2, FFd (lambda^3) and of the four
     quartic F invariants (lambda^5), *F^Y2 fitted like the local scalar; its lambda^2, lambda^4
     densities are added;
  4. reduce modulo total derivatives and the field equations:
        (nabla F)^2 = W.F.F + 4 F2,  W2 = E - 24 + trF4/2 - F2sq/8   (fourd.py, check_fourd.py)
     and test the supersymmetric form u (24 + F2) + beta E.
"""
import argparse, itertools, sys
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
import fourd
import points as pts
from geometry import weyl_basis_4d, maxwell_jet_basis, bochner_basis, hodge4, zeros
from cs import wedge22

CS_UNIT = 6 * 40320          # 3! 8!


# ----------------------------------------------------------------- modular linear algebra
def solve_mod(A, b, p):
    """Least-squares-free exact solve of the overdetermined A x = b mod p.
    Returns (x, rank, consistent)."""
    m, n = len(A), len(A[0])
    M = [[a % p for a in row] + [bb % p] for row, bb in zip(A, b)]
    piv, r = [], 0
    for c in range(n):
        k = next((i for i in range(r, m) if M[i][c]), None)
        if k is None:
            continue
        M[r], M[k] = M[k], M[r]
        inv = pow(M[r][c], p - 2, p)
        M[r] = [x * inv % p for x in M[r]]
        for i in range(m):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(x - f * y) % p for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    consistent = all(M[i][n] == 0 for i in range(r, m))
    x = [0] * n
    for i, c in enumerate(piv):
        x[c] = M[i][n]
    return x, r, consistent


def solve_q(A, b):
    """Exact rational solve of an overdetermined system; returns (x, rank, consistent)."""
    m, n = len(A), len(A[0])
    M = [[Q(a) for a in row] + [Q(bb)] for row, bb in zip(A, b)]
    piv, r = [], 0
    for c in range(n):
        k = next((i for i in range(r, m) if M[i][c]), None)
        if k is None:
            continue
        M[r], M[k] = M[k], M[r]
        inv = 1 / M[r][c]
        M[r] = [x * inv for x in M[r]]
        for i in range(m):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    consistent = all(M[i][n] == 0 for i in range(r, m))
    x = [Q(0)] * n
    for i, c in enumerate(piv):
        x[c] = M[i][n]
    return x, r, consistent


def crt(res):
    """res: dict p -> residue. Returns (x, N)."""
    x, N = 0, 1
    for p, r in res.items():
        t = (r - x) * pow(N, -1, p) % p
        x, N = x + N * t, N * p
    return x % N, N


def ratrec(x, N):
    """Rational reconstruction with |num|, den < sqrt(N/2); None if none."""
    a0, a1, b0, b1 = N, x % N, 0, 1
    while 2 * a1 * a1 > N:
        q = a0 // a1
        a0, a1, b0, b1 = a1, a0 - q * a1, b1, b0 - q * b1
    if b1 == 0 or 2 * b1 * b1 > N:
        return None
    return Q(a1, b1)


def rational(res, check=None):
    """Reconstruct from the primes in res; if check is given (dict p -> residue at unused primes),
    verify there.  Returns the Fraction or a string flagging failure."""
    x, N = crt(res)
    q = ratrec(x, N)
    if q is None:
        return 'unreconstructed'
    for p, r in (check or {}).items():
        if (q.numerator - r * q.denominator) % p:
            return 'FAILED-CHECK(%s)' % q
    return q


def modq(q, p):
    q = Q(q)
    return q.numerator % p * pow(q.denominator % p, p - 2, p) % p


# ----------------------------------------------------------------- data
def parse(files):
    vals, csd = {}, {}
    for f in files:
        for line in open(f):
            w = line.split()
            if not w:
                continue
            if w[0] == 'VAL':
                _, s, k, lam, mu, p, c, v = w
                vals[(s, int(k), Q(lam), Q(mu), int(p), c)] = int(v)
            elif w[0] == 'CS':
                _, s, k, lam, mu, *x = w
                csd[(s, int(k), Q(lam), Q(mu))] = [Q(y) for y in x]
    return vals, csd


def grad(I, F, T):
    """d_mu of a polynomial invariant I(F) (degree <= 4) along T_mu = nabla_mu F, exactly."""
    out = []
    for m in range(4):
        g = {t: I(F + t * T[m]) for t in (1, -1, 2, -2)}
        out.append((8 * (g[1] - g[-1]) - (g[2] - g[-2])) / 12)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='s7')
    ap.add_argument('--mu', default='1')
    ap.add_argument('--check-primes', default='')
    ap.add_argument('--configs', default='')
    ap.add_argument('--cs-only', action='store_true')
    ap.add_argument('logs', nargs='+')
    a = ap.parse_args()
    vals, csd = parse(a.logs)
    S, MU = a.set, Q(a.mu)
    w = ev.weights()
    primes = sorted({key[4] for key in vals})
    checkp = [int(x) for x in a.check_primes.split(',') if x]
    fitp = [p for p in primes if p not in checkp]
    classes = [c for c in ev.CLASSES]
    bases = (weyl_basis_4d(), maxwell_jet_basis(), bochner_basis())
    configs = sorted({key[1] for key in vals if key[0] == S and key[3] == MU and key[2] > 0})
    if a.cs_only:
        configs = sorted({key[1] for key in csd if key[0] == S and key[3] == MU})
    if a.configs:
        configs = [k for k in configs if k in [int(x) for x in a.configs.split(',')]]
    S0 = 's7' if S != 'se7' else S
    if not a.cs_only:     # primes with at least five nonzero lambdas for every configuration
        primes = [p for p in primes if all(len({key[2] for key in vals if key[0] == S and key[1] == k
                                                 and key[3] == MU and key[4] == p and key[2] != 0}) >= 5
                                            for k in configs)]
        fitp = [p for p in primes if p not in checkp]
    print('primes', primes, 'fit at', fitp, 'check at', checkp, '; configurations', configs)

    def total(key):
        return sum(modq(w[c], key[4]) * vals[key + (c,)] for c in classes) % key[4]

    def V(k, lam, p, c=None):
        key = (S, k, lam, MU, p)
        if lam == 0:
            key = (S0, 1, Q(0), Q(1) if S != 'se7' else MU, p)
        if c is None:
            return total(key)
        return modq(w[c], p) * vals[key + (c,)] % p

    # ---- step 1: orders in lambda.  Under W -> l^2 W, F -> l F, T -> l^2 T one has R, nabla G = O(l^2),
    # G = O(l), so a class (nR, nG, nD) is a polynomial of degree <= 8 + nD <= 11 in l.
    MAXDEG = 11

    def lamset(k, p):
        return sorted({key[2] for key in vals if key[0] == S and key[1] == k and key[3] == MU and key[2] != 0
                       and key[4] == p})

    def orders(k, p, c=None):
        """Coefficients P_0..P_11 (dict degree -> residue).  With only l > 0 the odd degrees are
        assumed absent (tested on the configurations with l < 0, below).  Returns (coeffs, nchecks, ok)."""
        L = lamset(k, p)
        degs = [d for d in range(1, MAXDEG + 1) if d % 2 == 0 or (any(l < 0 for l in L) and len(L) > MAXDEG)]
        P0 = V(k, Q(0), p, c)
        A = [[modq(l ** d, p) for d in degs] for l in L]
        b = [(V(k, l, p, c) - P0) % p for l in L]
        x, r, ok = solve_mod(A, b, p)
        assert r == len(degs), ('too few lambda values', k, L, degs)
        out = {0: P0}
        out.update(dict(zip(degs, x)))
        return out, len(L) - len(degs), ok

    print('\n== step 1: polynomial in lambda; odd orders on configurations with lambda < 0')
    for k in configs:
        for p in primes:
            L = lamset(k, p)
            o, nchk, ok = orders(k, p)
            oddv = {d: v for d, v in o.items() if d % 2 and v}
            msg = 'config %d p %d lambdas %s: %d redundant values %s' % (k, p, [str(l) for l in L], nchk,
                                                                        'consistent' if ok else 'INCONSISTENT')
            if any(l < 0 for l in L) and len(L) > MAXDEG:
                bad = [c for c in classes if any(v for d, v in orders(k, p, c)[0].items() if d % 2)]
                msg += '; odd orders of every class vanish: %s' % ('PASS' if not bad and not oddv else 'FAIL %s' % bad)
            print(msg)

    # ---- step 2: invariants
    inv = {}
    for k in configs:
        W, F, T, RK = pts.config(S, k, 1, MU, bases)
        inv[k] = fourd.invariants(W, F, T)
        inv[k]['E'] = fourd.euler(W, F)
        inv[k]['_F'], inv[k]['_T'], inv[k]['_W'] = F, T, W

    loc = {}
    if not a.cs_only:
        results = {}

        def fit_orders(c=None, label='total'):
            out = {}
            for p in primes:
                P = {k: orders(k, p, c)[0] for k in configs}
                x2, r2, ok2 = solve_mod([[modq(inv[k][b], p) for b in fourd.BASIS2] for k in configs],
                                        [P[k][2] for k in configs], p)
                x4, r4, ok4 = solve_mod([[modq(inv[k][b], p) for b in fourd.BASIS4] for k in configs],
                                        [P[k][4] for k in configs], p)
                c0s = {P[k][0] for k in configs}
                out[p] = dict(c0=P[configs[0]][0], c0_same=len(c0s) == 1, x2=x2, r2=r2, ok2=ok2, x4=x4, r4=r4, ok4=ok4,
                              high={d: [P[k].get(d, 0) for k in configs] for d in (6, 8, 10)})
            return out

        print('\n== step 2: fits (total of the local action)')
        tot = fit_orders()
        for p in primes:
            t = tot[p]
            print('p', p, ': lambda^2 rank %d/%d consistent %s; lambda^4 rank %d/%d consistent %s; c0 same for all configs %s'
                  % (t['r2'], 2, t['ok2'], t['r4'], 9, t['ok4'], t['c0_same']))
            print('      configurations with nonzero lambda^6, lambda^8, lambda^10 parts: %s of %d'
                  % ([sum(1 for x in t['high'][d] if x) for d in (6, 8, 10)], len(configs)))

        def rec(getter, data):
            res = {p: getter(data[p]) for p in fitp}
            chk = {p: getter(data[p]) for p in checkp}
            return rational(res, chk)

        loc = {'c0': rec(lambda t: t['c0'], tot)}
        for i, b in enumerate(fourd.BASIS2):
            loc[b] = rec(lambda t, i=i: t['x2'][i], tot)
        for i, b in enumerate(fourd.BASIS4):
            loc[b] = rec(lambda t, i=i: t['x4'][i], tot)
        print('local action, coefficients:')
        for k_, v_ in loc.items():
            print('   %-6s %s' % (k_, v_))

        print('\n== per class (contributions with their weights):')
        percls = {}
        for c in classes:
            o = fit_orders(c)
            d = {'c0': rec(lambda t: t['c0'], o)}
            for i, b in enumerate(fourd.BASIS2):
                d[b] = rec(lambda t, i=i: t['x2'][i], o)
            for i, b in enumerate(fourd.BASIS4):
                d[b] = rec(lambda t, i=i: t['x4'][i], o)
            percls[c] = d
            print('   %-7s' % c, ' '.join('%s=%s' % (k_, v_) for k_, v_ in d.items() if v_ != 0))

    # ---- step 3: Chern-Simons term (exact)
    print('\n== step 3: Chern-Simons term C^X8 (exact)')
    sG, sT, sA, sJ = pts.SIGNS
    have_cs = all(len([1 for (s_, k_, l, m_) in csd if s_ == S and k_ == k and m_ == MU]) >= 11 for k in configs)
    csres = {}
    if have_cs:
        def lam_orders(k, sl, maxdeg):
            """Exact coefficients (degree 0..maxdeg) of the CS pieces sl at configuration k from all lambdas run."""
            L = sorted(l for (s_, k_, l, m_) in csd if s_ == S and k_ == k and m_ == MU)
            A = [[l ** d for d in range(maxdeg + 1)] for l in L]
            out = []
            for comp in range(*sl.indices(6)):
                x, r, ok = solve_q(A, [csd[(S, k, l, MU)][comp] for l in L])
                assert r == maxdeg + 1, ('too few lambdas for the CS pieces', k, L)
                checks.append(ok)
                out.append(x)
            return out          # out[comp][d] coefficient of lambda^d
        checks = []
        rowsY3, rhsY3, rowsY5, rhsY5, rowsS2, rhsS2, rowsS4, rhsS4 = [], [], [], [], [], [], [], []
        Y1deg, sdeg = {}, {}
        for k in configs:
            F, T = inv[k]['_F'], inv[k]['_T']
            Y = lam_orders(k, slice(0, 4), 8)         # Xi = R^4: degree <= 8
            Y1deg[k] = Y
            s = lam_orders(k, slice(4, 5), 9)[0]      # *F ^ Y2: degree <= 9
            gF2 = grad(lambda X: fourd.invariants(zeros(4, 4, 4, 4), X, T)['F2'], F, T)
            gFFd = grad(lambda X: fourd.invariants(zeros(4, 4, 4, 4), X, T)['FFd'], F, T)
            g4 = [grad(lambda X, b=b: fourd.invariants(zeros(4, 4, 4, 4), X, T)[b], F, T)
                  for b in ('F2sq', 'trF4', 'F2FFd')]
            for m in range(4):
                rowsY3.append([gF2[m], gFFd[m]])
                rhsY3.append(Y[m][3])
                rowsY5.append([g[m] for g in g4])
                rhsY5.append(Y[m][5])
            rowsS2.append([inv[k][b] for b in fourd.BASIS2]); rhsS2.append(s[2])
            rowsS4.append([inv[k][b] for b in fourd.BASIS4]); rhsS4.append(s[4])
            sdeg[k] = s
        print('lambda polynomials of the CS pieces: redundant values consistent', all(checks), '(%d fits)' % len(checks))
        bad = [(k, m, d) for k in configs for m in range(4) for d in (0, 1, 2, 4, 6, 8) if Y1deg[k][m][d]]
        print('Y1 has only the orders lambda^3, 5, 7 (charge conjugation, no 1-form at lambda^1):', 'PASS' if not bad else 'FAIL %s' % bad[:5])
        bad = [(k, d) for k in configs for d in (0, 1, 3, 5, 7, 9) if sdeg[k][d]]
        print('*F^Y2 has only even orders:', 'PASS' if not bad else 'FAIL %s' % bad[:5])
        print('Y1 at lambda^7 nonzero on %d configurations; *F^Y2 at lambda^6, 8 on %d, %d (six- and eight-derivative 4d terms)'
              % (sum(1 for k in configs if any(Y1deg[k][m][7] for m in range(4))),
                 sum(1 for k in configs if sdeg[k][6]), sum(1 for k in configs if sdeg[k][8])))
        k3, r3, ok3 = solve_q(rowsY3, rhsY3)
        k5, r5, ok5 = solve_q(rowsY5, rhsY5)
        u2, rs2, oks2 = solve_q(rowsS2, rhsS2)
        u4, rs4, oks4 = solve_q(rowsS4, rhsS4)
        print('Y1 = d phi at lambda^3: rank %d/2, exact gradient %s; phi_2 = %s F2 + %s FFd' % (r3, ok3, k3[0], k3[1]))
        print('Y1 = d phi at lambda^5: rank %d/3, exact gradient %s; phi_4 = %s (F2sq, trF4, F2FFd)' % (r5, ok5, k5))
        print('*F^Y2 lambda^2: rank %d consistent %s: %s' % (rs2, oks2, dict(zip(fourd.BASIS2, u2))))
        print('*F^Y2 lambda^4: rank %d consistent %s: %s' % (rs4, oks4, dict(zip(fourd.BASIS4, u4))))
        # F ^ *F in terms of F2
        F = inv[configs[0]]['_F']
        cF = wedge22(F, hodge4(F)) / inv[configs[0]]['F2']
        # density (units of the local Lagrangian):  3!8! [ phi * domega + (sT/2) *F^Y2 ]
        # domega = 3 sG - (sT sA/4) cF F2 ; phi = phi_2 + phi_4 ;
        # lambda^2: 3 sG phi_2 + (sT/2) s_2 ; lambda^4: 3 sG phi_4 - (sT sA/4) cF F2 phi_2 + (sT/2) s_4
        cs2 = {'F2': CS_UNIT * (3 * sG * k3[0] + Q(sT, 2) * u2[0]),
               'FFd': CS_UNIT * (3 * sG * k3[1] + Q(sT, 2) * u2[1])}
        cs4 = {b: CS_UNIT * Q(sT, 2) * u4[i] for i, b in enumerate(fourd.BASIS4)}
        # 3 sG phi_4: F2sq, trF4, F2FFd
        cs4['F2sq'] += CS_UNIT * 3 * sG * k5[0]
        cs4['trF4'] += CS_UNIT * 3 * sG * k5[1]
        cs4['F2FFd'] += CS_UNIT * 3 * sG * k5[2]
        # - (sT sA/4) cF F2 (k3 F2 + k3' FFd)
        cs4['F2sq'] += -CS_UNIT * Q(sT * sA, 4) * cF * k3[0]
        cs4['F2FFd'] += -CS_UNIT * Q(sT * sA, 4) * cF * k3[1]
        print('Chern-Simons density, lambda^2:', cs2)
        print('Chern-Simons density, lambda^4:', cs4)
        csres = dict(cs2, **cs4)
    else:
        print('no CS data for all configurations; CS local terms omitted')

    # ---- step 4: reduction and supersymmetry test
    print('\n== step 4: reduction modulo total derivatives and field equations')
    if a.cs_only:
        return
    # (a) modulo each prime (no reconstruction needed): the conditions are linear in the coefficients
    names = ['c0'] + fourd.BASIS2 + fourd.BASIS4
    for label, extra in (('local terms only', {}), ('local + C^X8', csres)):
        for p in primes:
            t = tot[p]
            c = dict(zip(names, [t['c0']] + t['x2'] + t['x4']))
            for k_, v_ in extra.items():
                c[k_] = (c[k_] + modq(v_, p)) % p
            i8, i2 = pow(8, p - 2, p), pow(2, p - 2, p)
            b1, b2, b3, b4, b5 = c['W2'], c['WFF'], c['F2sq'], c['trF4'], c['DF2']
            alpha = (c['F2'] + 4 * b5) % p
            res = [(b2 + b5) % p, (b3 - b1 * i8) % p, (b4 + b1 * i2) % p, (c['c0'] - 24 * b1 - 24 * alpha) % p]
            odd = [c[b] for b in ('FFd',) + tuple(fourd.ODD4)]
            ab = ratrec((alpha + b1) % p, p)
            print('%-18s p %d: residues of the four conditions %s %s; parity-odd %s; alpha + beta = %s mod p (%s)'
                  % (label, p, res, 'PASS' if not any(res) else 'FAIL', 'PASS' if not any(odd) else 'FAIL',
                     (alpha + b1) % p, ab))
    # (b) exact, once every coefficient is reconstructed
    for label, extra in (('local terms only', {}), ('local + C^X8', csres)):
        c = {k_: v_ for k_, v_ in loc.items()}
        if any(isinstance(v_, str) for v_ in c.values()):
            print(label, ': some coefficients not reconstructed; skip'); continue
        for k_, v_ in extra.items():
            c[k_] = c.get(k_, 0) + v_
        b1, b2, b3, b4, b5 = c['W2'], c['WFF'], c['F2sq'], c['trF4'], c['DF2']
        alpha = c['F2'] + 4 * b5
        conds = {'W.F.F (b2 + b5)': b2 + b5, '(F.F)^2 (b3 - b1/8)': b3 - b1 / 8,
                 'trF^4 (b4 + b1/2)': b4 + b1 / 2, 'constant vs F^2 (c0 - 24 b1 - 24 alpha)': c['c0'] - 24 * b1 - 24 * alpha}
        odd = {b: c[b] for b in ('FFd',) + tuple(fourd.ODD4)}
        print(label + ':')
        for k_, v_ in conds.items():
            print('   condition %-42s residual %s  %s' % (k_, v_, 'PASS' if v_ == 0 else 'FAIL'))
        print('   parity-odd coefficients', odd, 'PASS' if all(v_ == 0 for v_ in odd.values()) else 'FAIL')
        print('   => beta (coefficient of E) = %s,  alpha (coefficient of 24 + F2) = %s,  alpha + beta = %s'
              % (b1, alpha, alpha + b1))


if __name__ == '__main__':
    main()
