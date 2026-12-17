#!/usr/bin/python3
"""stu_unequal.py -- regression script: the unequal-flux STU horizons A16, B16 (sec:W3-ads4, app:W2-tests).

A16: n = -(7/20, 3/5, 9/20, 3/5), B16: n = -(1/5, 1/2, 3/5, 7/10), genus 2, k = 1 (the rational examples A, B of
stu_bh.py are other configurations).  Only A16 is integrated over S^7 (part F); B16 enters parts A and B only.

  A  exact BPS branch from the fluxes (sympy): A16 in Q(sqrt 193), B16 rational; one pair of real branches; Lambda_FT;
     near-horizon data at 60 digits; S0 ratio = index ratio; controls (other branch, rounded data)
  B  uplift at nodes (mp, 60 digits): 11d field equations, Wick parity, the measure sqrt(-g11) = 128 v1 v2 Dt^(2/3) mu1mu2mu3;
     control: the opposite sign of the fibre flux violates the Maxwell equation
  C  float64 evaluator: the stored exact density of rational A at (1/3, 2/5, 1/4); the twist 149760 / reversed 172800;
     the U(2) twin at A16; control: one G^8 coefficient changed
  D  A3 ^ X8: twist L_ex = 2880, Phi_h = 1/192 (sigma7 = -1); A16 fibre residual and mu-independent G_coh;
     controls: c2 dropped, wrong potential
  E  quadrature: Hermite-Genocchi for rule3, rule2 = rule3 on the A16 slice; control: too few nodes
  F  (reads data/R7/A16_nodes.json and A16_summary.json, checked by SHA-256) stored per-rule totals and the
     CRT-certified node
Run (from the verification directory): OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/stu_unequal.py
(about 5 min, 1.3 GB); selected parts: scripts/thermo/stu_parts.py
"""
import itertools, json, sys, time
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np
import mpmath as mp
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stu_eval as se      # noqa: E402
import stu_cs as cs        # noqa: E402
import stu_quad as sq      # noqa: E402
import stu_nodes as sn     # noqa: E402

mp.mp.dps = 60
ROOT = HERE.parents[1]                                      # the verification directory
DATA = ROOT / 'data/R7'
SUMMARY = DATA / 'A16_summary.json'
NODES = DATA / 'A16_nodes.json'
SHA256 = {'A16_nodes.json': '675e7dae916dab8cca94d8ece0d0cb2b1cdcc01e1d0cda417e2c8d8948382fa9',
          'A16_summary.json': 'ca4e49ade7ff3beed4362b65ec935b314c37365e6b6de2d3b86d980227087a16'}
NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def lam_ft(Dl):
    """2210.09318 (4.44)/(4.36) at the critical point, as stu_bh.lambda_ft but without rational conversion."""
    w = [d * (1 - d) for d in Dl]
    p = [x / sum(w) for x in w]
    P = sp.Mul(*Dl)
    c = [sp.Mul(*[Dl[a] + Dl[b] for b in range(4) if b != a]) / (8 * P) * sum(Dl[b] for b in range(4) if b != a)
         for a in range(4)]
    A = sum(p[a] / Dl[a] for a in range(4))
    return p, -sp.Rational(1, 16) + sum(1 / x for x in Dl) / 8 - sum(p[a] * c[a] / Dl[a] for a in range(4)) / A


# ------------------------------------------------------------------ A
def part_A():
    r = sp.sqrt(193)
    exact = {'A16': [(1 + 9 / r) / 2, (1 - 1 / r) / 2, (1 - 7 / r) / 2, (1 - 1 / r) / 2],
             'B16': [sp.Rational(12, 13), sp.Rational(3, 13), sp.Rational(4, 13), sp.Rational(7, 13)]}
    target = {'A16': -sp.Rational(63601, 24192) + sp.Rational(77495, 4669056) * r, 'B16': -sp.Rational(781, 312)}
    for name, Dl in exact.items():
        p, L = lam_ft(Dl)
        okp = all(sp.simplify(-2 * p[a] - sn.FLUX[name][a]) == 0 for a in range(4)) and sp.simplify(sum(Dl) - 2) == 0
        gr = [sp.Rational(1, 2) / d - p[a] / (d ** 2 * sum(p[b] / Dl[b] for b in range(4))) for a, d in enumerate(Dl)]
        okc = all(sp.simplify(g - gr[0]) == 0 for g in gr)
        claim('A1%s exact critical point of sqrt(prod Delta) sum p/Delta on sum Delta = 2 with -2p = n' % name, okp and okc)
        claim('A2%s Lambda_FT = %s = %s' % (name, target[name], sp.N(target[name], 25)),
              sp.simplify(sp.radsimp(L - target[name])) == 0)
        br = se.branch(sn.FLUX[name], 60)
        Dn = [mp.mpf(sp.N(d, 70)) for d in Dl]
        mine = [b for b in br if b[2][0] == 1]
        claim('A3%s one pair of real branches (Delta, 1 - Delta); the one with Delta_1 > 1/2 is the exact one above'
              % name, len(br) == 2 and len(mine) == 1 and max(abs(a - b) for a, b in zip(mine[0][0], Dn)) < mp.mpf(10) ** -55)
        _, Lo = lam_ft([1 - d for d in Dl])
        claim('A4%s control: the other branch gives a different Lambda (%s)' % (name, sp.N(Lo, 12)),
              abs(sp.N(Lo - target[name], 30)) > 1e-3)
    _, LT = lam_ft([sp.Rational(1, 2)] * 4)
    claim('A5 the twist: Lambda_FT = -33/16', LT == sp.Rational(-33, 16))
    quoted = {'A16': ('0.209774', '0.506079', ['1.79890', '1.01310', '0.54161', '1.01310']),
              'B16': ('0.187864', '0.529150', ['2.12969', '0.53242', '0.70990', '1.24232'])}
    for name in ('A16', 'B16'):
        h = sn.bps_horizon(name)
        q1, q2, qx = quoted[name]
        agree = lambda v, q: abs(v - mp.mpf(q)) <= mp.mpf(10) ** -(len(q.split('.')[1])) / 2   # within the last quoted digit
        same = (agree(h['v1'], q1) and agree(h['v2'], q2) and all(agree(x, q) for x, q in zip(h['X'], qx))
                and abs(mp.fprod(h['X']) - 1) < mp.mpf(10) ** -55)
        ratio = 2 * mp.sqrt(mp.fprod(h['Delta'])) * sum(h['p'][a] / h['Delta'][a] for a in range(4))
        claim('A6%s near horizon v1 = %s, v2 = %s, X = %s: every digit of six-digit reference values; prod X = 1; '
              'S0/S0(twist) = 2 v2 = index ratio (%s)' % (name, mp.nstr(h['v1'], 15), mp.nstr(h['v2'], 15),
                                                          [mp.nstr(x, 10) for x in h['X']], mp.nstr(2 * h['v2'] - ratio, 3)),
              same and abs(2 * h['v2'] - ratio) < mp.mpf(10) ** -55)
    h = sn.bps_horizon('B16')
    claim('A7 B16: v2 = sqrt(7)/5', abs(h['v2'] - mp.sqrt(7) / 5) < mp.mpf(10) ** -55)
    # control: rationalizing the rounded 10-digit Delta* gives a configuration whose fluxes are not n
    Dq = [Fr('0.8239170878'), Fr('0.4640092125'), Fr('0.2480644872'), Fr('0.4640092125')]
    s = sum(Dq)
    Dq = [d * 2 / s for d in Dq]
    w = [d * (1 - d) for d in Dq]
    nq = [-2 * x / sum(w) for x in w]
    dev = max(abs(float(a - b)) for a, b in zip(nq, [Fr(-7, 20), Fr(-3, 5), Fr(-9, 20), Fr(-3, 5)]))
    claim('A8 control: the 10-digit Delta* rationalized gives fluxes off by %.1e (an exact computation on it is of '
          'another configuration)' % dev, dev > 1e-12)


# ------------------------------------------------------------------ B
X_A = [mp.mpf('0.21'), mp.mpf('0.17'), mp.mpf('0.33'), mp.mpf('0.29')]


def part_B():
    for name in ('A16', 'B16'):
        h = sn.bps_horizon(name)
        mu = [mp.sqrt(v) for v in X_A[:3]]
        fr = se.node_frame(h, mu)
        e = se.eom(fr)
        claim('B1%s 11d Einstein and Maxwell equations at x = (0.21, 0.17, 0.33, 0.29): %s' % (name, [mp.nstr(r, 3) for r in e]),
              max(e) < mp.mpf(10) ** -50)
        claim('B2%s Wick parity: G, nabla G odd and R even in the time index (defect %s)' % (
            name, mp.nstr(se.parity_ok(fr, mp.mpf(0)), 3)), se.parity_ok(fr, mp.mpf(10) ** -50) == 0)
        det = mp.det(mp.matrix(fr['g0'].tolist()))
        m = mp.sqrt(-det) / (128 * h['v1'] * h['v2'] * fr['Dt'] ** (mp.mpf(2) / 3) * mu[0] * mu[1] * mu[2])
        claim('B3%s measure: sqrt(-g11) / (128 v1 v2 Dt^(2/3) mu1 mu2 mu3) - 1 = %s' % (name, mp.nstr(m - 1, 3)),
              abs(m - 1) < mp.mpf(10) ** -50)
    h = sn.bps_horizon('A16')
    fr = se.node_frame(h, [mp.sqrt(v) for v in X_A[:3]], sT=1)
    claim('B4 control: the opposite sign of the fibre flux violates the Maxwell equation (%s)' % mp.nstr(se.eom(fr)[1], 3),
          se.eom(fr)[1] > mp.mpf(10) ** -3)


# ------------------------------------------------------------------ C
def part_C():
    import stu_bh
    c = stu_bh.config(stu_bh.CONFIGS['A'])
    h = dict(X=[mp.mpf(sp.N(x, 80)) for x in c['X']], Q=[mp.mpf(sp.N(x, 80)) for x in c['Q']],
             v1=mp.mpf(sp.N(c['v1'], 80)), v2=mp.mpf(sp.N(c['v2'], 80)))
    fr = se.node_frame(h, stu_bh.MU0)
    L = se.ftotal(se.fevaluate(se.real_tensors(fr)))
    Lp = L * float(fr['Dt'] ** (mp.mpf(8) / 3))
    rel = (Lp - float(stu_bh.LA_MU0)) / float(stu_bh.LA_MU0)
    claim('C1 float64 on rational A at mu = (1/3, 2/5, 1/4): Dt^(8/3) L = %.6f against the exact %.6f (rel %.1e)'
          % (Lp, float(stu_bh.LA_MU0), rel), abs(rel) < 1e-9)
    hT = sn.bps_horizon('T')
    muT = [mp.sqrt(mp.mpf(v)) for v in ('0.13', '0.29', '0.21')]
    frT = se.node_frame(hT, muT)
    LT = se.ftotal(se.fevaluate(se.real_tensors(frT)))
    frR = se.node_frame(hT, muT, orient=1)
    LR = se.ftotal(se.fevaluate(se.real_tensors(frR)))
    claim('C2 twist: L = %.4f (149760), reversed frame %.4f (172800)' % (LT, LR),
          abs(LT - 149760) < 0.2 and abs(LR - 172800) < 0.2)
    hA = sn.bps_horizon('A16')
    Ls = []
    for x in (X_A, [X_A[0], X_A[3], X_A[2], X_A[1]]):
        Ls.append(se.ftotal(se.fevaluate(se.real_tensors(se.node_frame(hA, [mp.sqrt(v) for v in x[:3]])))))
    spread = abs(Ls[0] - Ls[1]) / abs(Ls[0])
    claim('C3 A16: U(2) twins (x2 <-> x4) agree, L = %.4f, %.4f (rel %.1e)' % (Ls[0], Ls[1], spread), spread < 1e-10)
    frA = se.node_frame(hA, [mp.sqrt(v) for v in X_A[:3]])
    Lb = se.ftotal(se.fevaluate(se.real_tensors(frA), perturb=('g080', 0, 1 + 1e-6)))
    claim('C4 control: the first G^8 coefficient times (1 + 1e-6) moves L by %.3g (float noise ~ %.2g)'
          % (Lb - Ls[0], abs(Ls[0] - Ls[1])), abs(Lb - Ls[0]) > 100 * abs(Ls[0] - Ls[1]))


# ------------------------------------------------------------------ D
def part_D():
    mp.mp.dps = 40
    hT = sn.bps_horizon('T')
    vals = []
    for x in (('0.13', '0.29', '0.21'), ('0.4', '0.1', '0.25')):
        mu = [mp.sqrt(mp.mpf(v)) for v in x]
        fr = se.node_frame(hT, mu)
        Lex, res, kap = cs.exact_part(hT, fr, mu)
        T7 = cs.transgression(hT, fr, mu)
        vals.append((Lex, cs_phi(T7, mu), res))
    claim('D1 twist: L_ex = 2880 at two nodes (%s, %s): Lambda_ex = -5/128' % (mp.nstr(vals[0][0], 30), mp.nstr(vals[1][0], 30)),
          all(abs(v[0] - 2880) < mp.mpf(10) ** -30 for v in vals))
    claim('D2 twist: Phi_h = sigma7 <T7r>/48 = 1/192 at two nodes (%s): Lambda_Phi = 1/128' % mp.nstr(vals[0][1], 30),
          all(abs(v[1] - mp.mpf(1) / 192) < mp.mpf(10) ** -30 for v in vals))
    mu = [mp.sqrt(mp.mpf(v)) for v in ('0.13', '0.29', '0.21')]
    fr = se.node_frame(hT, mu)
    T7b = cs.transgression(hT, fr, mu, c2=mp.mpf(0))
    claim('D3 control: without the (tr R^2)^2 term Phi_h = %s, not 1/192' % mp.nstr(cs_phi(T7b, mu), 12),
          abs(cs_phi(T7b, mu) - mp.mpf(1) / 192) > mp.mpf(10) ** -6)
    hA = sn.bps_horizon('A16')
    ks, rs = [], []
    for x in (X_A, [mp.mpf('0.05'), mp.mpf('0.6'), mp.mpf('0.15'), mp.mpf('0.2')]):
        mu = [mp.sqrt(v) for v in x[:3]]
        fr = se.node_frame(hA, mu)
        Lex, res, kap = cs.exact_part(hA, fr, mu)
        ks.append(kap)
        rs.append(res)
    claim('D4 A16: G - dA_ex has no fibre part (residual %s) and G_coh is mu-independent (%s, spread %s)'
          % (mp.nstr(max(rs), 3), mp.nstr(ks[0], 20), mp.nstr(abs(ks[0] - ks[1]), 3)),
          max(rs) < mp.mpf(10) ** -35 and abs(ks[0] - ks[1]) < mp.mpf(10) ** -35)
    # control: mu instead of mu^2 in the potential leaves a fibre part
    c = [2 * (-1) * hA['Q'][i] * hA['v1'] / (hA['v2'] * hA['X'][i] ** 2) for i in range(4)]
    mu = [mp.sqrt(v) for v in X_A[:3]]
    fr = se.node_frame(hA, mu)
    wrong = abs(fr['Gcoord'][4, 7, 0, 1] - c[0] * 1)       # d(mu1) instead of d(mu1^2) = 2 mu1 du1
    claim('D5 control: the potential with mu_i instead of mu_i^2 does not reproduce the fibre flux (%s)' % mp.nstr(wrong, 3),
          wrong > mp.mpf(10) ** -3)
    mp.mp.dps = 60


def cs_phi(T7, mu):
    return -T7 / (mu[0] * mu[1] * mu[2]) / 48


# ------------------------------------------------------------------ E
def part_E():
    X = [mp.mpf('2.1297'), mp.mpf('0.5324'), mp.mpf('0.7099'), mp.mpf('1.2423')]
    ex = sq.hermite_genocchi(X, 12)
    nodes, w = sq.rule3(X, 12, 8)
    I = sum(wi * sum(X[i] * x[i] for i in range(4)) ** -12 for x, wi in zip(nodes, w))
    claim('E1 rule3 (12, 8): <Dt^-12> against Hermite-Genocchi, rel %s' % mp.nstr(I / ex - 1, 3), abs(I / ex - 1) < 1e-11)
    nodes, w = sq.rule3(X, 4, 3)
    I4 = sum(wi * sum(X[i] * x[i] for i in range(4)) ** -12 for x, wi in zip(nodes, w))
    claim('E2 control: rule3 (4, 3) misses it (rel %s)' % mp.nstr(I4 / ex - 1, 3), abs(I4 / ex - 1) > 1e-6)
    h = sn.bps_horizon('A16')
    XA = h['X']
    f2 = lambda x1, x3, s: (XA[0] * x1 + XA[2] * x3 + XA[1] * s) ** -11 * (1 + 3 * x1 * x3 * s ** 2)
    n2, w2 = sq.rule2(XA[0], XA[2], XA[1], 16, 10)
    I2 = sum(wi * f2(*x) for x, wi in zip(n2, w2))
    n3, w3 = sq.rule3(XA, 16, 10)
    I3 = sum(wi * f2(x[0], x[2], x[1] + x[3]) for x, wi in zip(n3, w3))
    claim('E3 rule2 on the A16 slice = rule3 on the 3-simplex (%s)' % mp.nstr(I2 / I3 - 1, 3), abs(I2 / I3 - 1) < 1e-14)


# ------------------------------------------------------------------ F
def _action_input():
    """scripts/action_input.py, loaded by path (checks of the supplied data before they are read)."""
    import importlib.util
    name = 'verification_action_input'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / 'action_input.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


RULES = ['8,8', '12,10', '16,12']


def totals(rows, v1):
    """The three pieces from a rule's node rows (the formulas with which data/R7/A16_summary.json was produced)."""
    k = -4 * v1 / 73728
    loc = ex = t7 = plain = mp.mpf(0)
    err2 = errabs = mp.mpf(0)
    nplain, per = 0, {}
    W8 = {c: mp.mpf(w.numerator) / w.denominator for c, w in se.ev.weights().items()}
    for r in rows:
        w = mp.mpf(r['w'])
        wd = w * mp.mpf(r['Dt']) ** (mp.mpf(2) / 3)
        loc += wd * r['L']
        ex += wd * mp.mpf(r['Lex'])
        t7 += w * mp.mpf(r['T7r'])
        if 'Lplain' in r:
            plain += wd * r['Lplain']
            nplain += 1
        if 'twinLplain' in r:
            d = (r['Lplain'] - r['twinLplain']) / 2
            err2 += (wd * d) ** 2
            errabs += abs(wd * d)
        for c, v in r['vals'].items():
            per[c] = per.get(c, 0) + wd * W8[c] * v
    Phi = -t7 / 48
    return dict(loc=k * loc, ex=k * ex, Phi=Phi, LPhi=mp.mpf(3) / 2 * Phi, rms=abs(k) * mp.sqrt(err2), abs=abs(k) * errabs,
                plain=k * plain if nplain == len(rows) else None, per={c: k * v for c, v in per.items()})


def part_F():
    ai = _action_input()
    try:
        for p in (NODES, SUMMARY):
            ai.frozen(p, SHA256[p.name])
    except ai.SetupError as e:
        claim('F0 stored A16 node table and summary present and unchanged (%s)' % e, False)
        return
    T = json.loads(NODES.read_text())
    S = json.loads(SUMMARY.read_text())
    v1 = mp.mpf(T['v1'])
    h = sn.bps_horizon('A16')
    claim('F1 the stored table is A16 (v1 = %s)' % T['v1'][:16], abs(v1 - h['v1']) < mp.mpf(10) ** -35)
    res = {}
    for rule in RULES:
        rows = T['rules'].get(rule, [])
        nd, ny = map(int, rule.split(','))
        full = len(rows) == 2 * nd * ny and all('L' in r and 'Lex' in r for r in rows)
        eom = max((r['eom'] for r in rows), default=1)
        kap = [mp.mpf(r['kappa']) for r in rows]
        okk = bool(kap) and max(kap) - min(kap) < mp.mpf(10) ** -35 and max(r['fibre_res'] for r in rows) < 1e-35
        claim('F2 rule %s: %d nodes, local and A3^X8 at each; field equations < %.0e; G_coh constant, no fibre residual'
              % (rule, len(rows), eom), full and eom < 1e-45 and okk)
        if full:
            res[rule] = totals(rows, v1)
            r = res[rule]
            print('      rule %-6s Lambda_loc = %s   Lambda_Phi = %s   Lambda_ex = %s   (float roundoff: rms %s, sum %s)' % (
                rule, mp.nstr(r['loc'], 14), mp.nstr(r['LPhi'], 14), mp.nstr(r['ex'], 14),
                mp.nstr(r['rms'], 2), mp.nstr(r['abs'], 2)))
    if len(res) == 3:
        a, b, c = (res[r] for r in RULES)
        for key, name in (('loc', 'local'), ('LPhi', 'Page'), ('ex', 'exact part')):
            d1, d2 = abs(b[key] - a[key]), abs(c[key] - b[key])
            claim('F3 %s converges: |(12,10) - (8,8)| = %s, |(16,12) - (12,10)| = %s' % (name, mp.nstr(d1, 2), mp.nstr(d2, 2)),
                  d2 < mp.mpf(10) ** -6 and (d2 < d1 / 10 or d2 < mp.mpf(10) ** -9))
        claim('F4 float64 roundoff of Lambda_loc, rule 12,10: U(2) twins rms %s, absolute sum %s; exact against plain '
              'summation of the coefficients %s; all < 1e-6' % (mp.nstr(b['rms'], 2), mp.nstr(b['abs'], 2),
                                                               mp.nstr(b['plain'] - b['loc'], 2)),
              b['abs'] < mp.mpf(10) ** -6 and abs(b['plain'] - b['loc']) < mp.mpf(10) ** -6)
        tot = sum(c['per'].values())
        claim('F7 rule 16,12: the classes add up to the total (%s); the G^8 class alone gives %s, the largest |class| %s'
              % (mp.nstr(tot - c['loc'], 2), mp.nstr(c['per']['g080'], 10), mp.nstr(max(abs(v) for v in c['per'].values()), 3)),
              abs(tot - c['loc']) < mp.mpf(10) ** -6)
        print('      per class (rule 16,12; 12,10):')
        for cl in c['per']:
            print('        %-7s %24s %24s' % (cl, mp.nstr(c['per'][cl], 15), mp.nstr(b['per'][cl], 15)))
    C = S.get('crt')
    if C:
        tot, flo = mp.mpf(C['total']), C['float_total']
        rel = (flo - tot) / tot
        claim('F5 certified node %s of rule %s (K = %d, %d primes, stable %s): L = %s; float64 %.6f (rel %s)' % (
            C['node'], C['rule'], C['K'], C['primes'], C['stable'], mp.nstr(tot, 30), flo, mp.nstr(rel, 2)),
            C['stable'] and abs(rel) < 1e-9)
        g8, f8 = mp.mpf(C['exact']['g080']), C['float_vals']['g080']
        claim('F6 the same node, class G^8 directly contracted: %s (float64 %.6f, rel %s)' % (
            mp.nstr(g8, 30), f8, mp.nstr((f8 - g8) / g8, 2)), abs((f8 - g8) / g8) < 1e-9)
    else:
        claim('F5 certified node present in the summary', False)


def main():
    t0 = time.time()
    part_A()
    part_B()
    part_C()
    part_D()
    part_E()
    part_F()
    print('%d passed, %d failed (%.0f s)' % (NPASS, NFAIL, time.time() - t0))
    sys.exit(1 if NFAIL else 0)


if __name__ == '__main__':
    main()
