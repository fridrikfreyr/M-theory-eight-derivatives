#!/usr/bin/env python3
"""check_fourd.py -- regression script for the reduction to four dimensions (scripts/fourd).

Run from the verification directory (--slow after python3 setup_action.py):
      OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/fourd/check_fourd.py [--slow]
Fast claims (about 1 min): uplift solves the 11d field equations; the 4d identities used by fit.py.
--slow adds (about 1 min, 1.7 GB): the whole action on AdS4 x S7 at F = 0 gives the
Freund-Rubin constant 31104 (a_0 of eq:W2-a0SE at W_7 = 0), with a control that changes one weight.
--fit refits the stored point values (data/R5/points, about 2 min): the frozen four-dimensional numbers.
--closure (about 6 min, 0.4 GB): integration by parts on AdS4 (two-, three- and four-field currents; weight4.py), the
field-counting data (data/R5/points/fs_*.log, f4_*.log), (C2), and F^4 against BCHR plus the D-term.
The stored point values of --fit and --closure, and the modules closure.py, fs_fit.py, f4_fit.py, weight4.py of
--closure, are not distributed with this package; both options stop with a message before any claim.
"""
import argparse, itertools, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import (Q, zeros, weyl_basis_4d, maxwell_jet_basis, bochner_basis, cp3_curvature,
                      Config, uplift, eom_residuals, X4)
import fourd
import points as pts

NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def rnd_config(rng, bases, withB=True):
    Wb, Tb, Bb = bases
    W = sum((Q(rng.randint(-5, 5)) * b for b in Wb), zeros(4, 4, 4, 4))
    T = sum((Q(rng.randint(-5, 5)) * b for b in Tb), zeros(4, 4, 4))
    F = zeros(4, 4)
    for m, n in itertools.combinations(X4, 2):
        v = Q(rng.randint(-5, 5), rng.randint(1, 4))
        F[m, n], F[n, m] = v, -v
    RK = cp3_curvature()
    if withB:
        RK = RK + sum((Q(rng.randint(-2, 2), 3) * b for b in Bb), zeros(6, 6, 6, 6))
    return W, F, T, RK


def sympy_box_identity():
    """F^{bc} box F_{bc} = -R_{abcd}F^{ab}F^{cd} + 2 R_{ab} F^a_c F^{bc} for a dyonic Maxwell field on
    ds^2 = -f dt^2 + dr^2/f + r^2 dOmega^2 with generic f (Maxwell holds for any f)."""
    import sympy as sp
    t, r, th, ph = sp.symbols('t r theta phi')
    q, pm, m, k = sp.symbols('q p m k')
    X = [t, r, th, ph]
    f = 1 - 2 * m / r + k * r ** 2 + q ** 2 / r ** 2 + r ** 3 / 7
    g = sp.diag(-f, 1 / f, r ** 2, r ** 2 * sp.sin(th) ** 2)
    gi = g.inv()
    n = 4
    Gam = [[[sp.simplify(sum(gi[l, s] * (sp.diff(g[s, a], X[b]) + sp.diff(g[s, b], X[a]) - sp.diff(g[a, b], X[s]))
                             for s in range(n)) / 2) for b in range(n)] for a in range(n)] for l in range(n)]

    def Rup(l, mm, s, nn):
        return (sp.diff(Gam[l][mm][nn], X[s]) - sp.diff(Gam[l][mm][s], X[nn])
                + sum(Gam[l][s][kk] * Gam[kk][mm][nn] - Gam[l][nn][kk] * Gam[kk][mm][s] for kk in range(n)))
    Rl = [[[[sp.simplify(sum(g[a, l] * Rup(l, b, c, d) for l in range(n))) for d in range(n)] for c in range(n)]
           for b in range(n)] for a in range(n)]
    Ric = [[sp.simplify(sum(gi[a, c] * Rl[a][b][c][d] for a in range(n) for c in range(n))) for d in range(n)]
           for b in range(n)]
    F = sp.zeros(4, 4)
    F[0, 1], F[1, 0] = q / r ** 2, -q / r ** 2
    F[2, 3], F[3, 2] = pm * sp.sin(th), -pm * sp.sin(th)
    Fu = gi * F * gi
    maxwell = [sp.simplify(sum(sp.diff(r ** 2 * sp.sin(th) * Fu[a, b], X[a]) for a in range(n))) for b in range(n)]

    def DF(a, b, c):
        return sp.diff(F[b, c], X[a]) - sum(Gam[kk][a][b] * F[kk, c] + Gam[kk][a][c] * F[b, kk] for kk in range(n))
    DFt = [[[sp.simplify(DF(a, b, c)) for c in range(n)] for b in range(n)] for a in range(n)]

    def DDF(d, a, b, c):
        return sp.diff(DFt[a][b][c], X[d]) - sum(Gam[kk][d][a] * DFt[kk][b][c] + Gam[kk][d][b] * DFt[a][kk][c]
                                                 + Gam[kk][d][c] * DFt[a][b][kk] for kk in range(n))
    box = [[sp.simplify(sum(gi[d, a] * DDF(d, a, b, c) for a in range(n) for d in range(n))) for c in range(n)]
           for b in range(n)]
    lhs = sp.simplify(sum(Fu[b, c] * box[b][c] for b in range(n) for c in range(n)))
    RFF = sum(Rl[a][b][c][d] * Fu[a, b] * Fu[c, d] for a, b, c, d in itertools.product(range(n), repeat=4))
    F2ab = Fu * g * Fu.T
    RicF2 = sum(Ric[a][b] * F2ab[a, b] for a in range(n) for b in range(n))
    return maxwell, sp.simplify(lhs - (-RFF + 2 * RicF2)), sp.simplify(lhs - (-RFF - 2 * RicF2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--slow', action='store_true')
    ap.add_argument('--fit', action='store_true', help='refit the stored point values in data/R5/points')
    ap.add_argument('--closure', action='store_true', help='integration by parts on AdS4; (C2); F^4 with the D-term')
    a = ap.parse_args()
    stored = Path(__file__).resolve().parents[2] / 'data/R5/points'
    missing = [m for m in ('closure', 'fs_fit', 'f4_fit', 'weight4') if not (Path(__file__).parent / (m + '.py')).exists()]
    if (a.fit or a.closure) and not stored.is_dir():
        sys.exit('--fit and --closure replay stored evaluations of the action (data/R5/points), which are not '
                 'distributed with this package; see the guide 04-holography/4.2-minimal/README.md')
    if a.closure and missing:
        sys.exit('--closure needs %s, not distributed with this package' % ', '.join(m + '.py' for m in missing))
    t0 = time.time()
    rng = random.Random(20261214)
    bases = (weyl_basis_4d(), maxwell_jet_basis(), bochner_basis())
    claim('dimensions of the bases (Weyl 10, Maxwell jets 16, Bochner 27)',
          [len(b) for b in bases] == [10, 16, 27], [len(b) for b in bases])

    # --- the uplift solves the 11d field equations exactly at a generic point
    W, F, T, RK = rnd_config(rng, bases)
    sG, sT, sA, sJ = pts.SIGNS
    R, G, DG, _ = uplift(Config(W, F, T, RK, sG, sT, sA, sJ))
    ein, mx = eom_residuals(R, G, DG)
    claim('uplift of a generic 4d solution (W, F, nabla F, Bochner B) solves the 11d Einstein equation exactly',
          all(x == 0 for x in ein.flat))
    claim('... and the 11d Maxwell equation with the Chern-Simons source exactly', all(x == 0 for x in mx.flat))
    R2, G2, DG2, _ = uplift(Config(W, F, T, RK, sG, sT, -sA, sJ))
    ein2, mx2 = eom_residuals(R2, G2, DG2)
    claim('control: the opposite sign of A in eta violates the 11d Maxwell equation',
          any(x != 0 for x in mx2.flat))

    # --- 4d identities used in the reduction (exact, generic points)
    ok_e = ok_ibp = ok_ffd = True
    for _ in range(3):
        W, F, T, _ = rnd_config(rng, bases, withB=False)
        I = fourd.invariants(W, F, T)
        E = fourd.euler(W, F)
        ok_e &= I['W2'] == E - 24 + I['trF4'] / 2 - I['F2sq'] / 8
        ok_ibp &= fourd.ibp_rhs(W, F) == I['WFF'] + 4 * I['F2']
        ok_ffd &= I['FFd2'] == 4 * I['trF4'] - 2 * I['F2sq']
    claim('on-shell W.W = E - 24 + trF^4/2 - (F.F)^2/8', ok_e)
    claim('on-shell R_abcd F^ab F^cd - 2 R_ab (F F)^ab = W.F.F + 4 F.F', ok_ibp)
    claim('(F.Ftilde)^2 = 4 trF^4 - 2 (F.F)^2 in four dimensions', ok_ffd)
    claim('control: W.W = E - 24 + trF^4/2 + (F.F)^2/8 fails',
          I['W2'] != E - 24 + I['trF4'] / 2 + I['F2sq'] / 8)
    mw, res, ctrl = sympy_box_identity()
    claim('dyonic field on a generic static metric solves Maxwell', all(x == 0 for x in mw))
    claim('F.box F = -R_abcd F^ab F^cd + 2 R_ab (F F)^ab (so (nabla F)^2 = W.F.F + 4 F.F up to a divergence)',
          res == 0)
    claim('control: the opposite sign of the Ricci term fails', ctrl != 0)

    if a.slow:
        import evaluate as ev
        Fp = ev.Field(699961)
        W, F, T, RK = pts.config('s7', 1, 0, 1, bases)
        R, G, DG, _ = uplift(Config(W, F, T, RK, sG, sT, sA, sJ))
        vals = ev.evaluate(R, G, DG, Fp)
        w = ev.weights()
        tot = ev.total(vals, Fp, w)
        claim('whole action on AdS4 x S7 (F = 0, W = 0) = Freund-Rubin constant 31104 (mod 699961)',
              tot == 31104, tot)
        w2 = dict(w)
        w2['g080'] = w['g080'] + 1
        claim('control: changing the weight of g080 by 1 moves the total', ev.total(vals, Fp, w2) != 31104)

    if a.fit:
        import subprocess, glob
        root = Path(__file__).resolve().parents[2]
        logs = sorted(glob.glob(str(root / 'data/R5/points/s7*.log')))
        out = subprocess.run([sys.executable, '-B', str(Path(__file__).parent / 'fit.py'), '--set', 's7',
                              '--check-primes', '699757'] + logs, capture_output=True, text=True).stdout
        lines = out.splitlines()
        coef = {l.split()[0]: l.split()[1] for l in lines if l.startswith('   ') and len(l.split()) == 2}
        claim('stored points: constant 31104 and W^2 coefficient 3456 (Freund-Rubin values at F != 0)',
              coef.get('c0') == '31104' and coef.get('W2') == '3456', (coef.get('c0'), coef.get('W2')))
        claim('stored points: every coefficient reconstructed and confirmed at the check prime',
              'FAILED-CHECK' not in out and 'unreconstructed' not in out)
        claim('stored points: odd orders in lambda vanish for every class (configuration 1)',
              sum('odd orders of every class vanish: PASS' in l for l in lines) >= 2)
        c1 = [l for l in lines if 'constant vs F^2' in l]
        claim('stored points: (C1) c0 - 24 a2 - 24 alpha = 0 exactly, with and without C^X8',
              len(c1) == 2 and all('residual 0  PASS' in l for l in c1))
        claim('stored points: alpha + beta = 1296', out.count('alpha + beta = 1296') >= 2)
        claim('stored points: parity-odd four-dimensional terms vanish', 'parity-odd coefficients' in out and
              all('PASS' in l for l in lines if 'parity-odd coefficients' in l))
        claim('stored points: C^X8 density -27/4 (F.F)^2 + 27 trF^4 at lambda^4, nothing at lambda^2',
              "'F2sq': Fraction(-27, 4), 'trF4': Fraction(27, 1)" in out and
              "lambda^2: {'F2': Fraction(0, 1), 'FFd': Fraction(0, 1)}" in out)
        claim('control: the W.F.F condition (lambda^4 slice only) is nonzero, -5508',
              any('W.F.F' in l and 'residual -5508' in l for l in lines))
    if a.closure:
        import glob
        import numpy as np
        import closure as cl
        import fourfield as ff
        import fs_fit
        import f4_fit
        root = Path(__file__).resolve().parents[2]
        # --- integration by parts on AdS4: two-field control, W.T.T space, three-field relation
        j2 = cl.Jets(weyl_in_commutator=True, seed=11)
        rel2, ok2 = cl.relations([(['F', 'T'], ['', 'F'])], [('DF2', cl.DF2), ('F2', cl.F2), ('WFF', cl.WFF),
                                 ('DFDFd', cl.DFDFd), ('FFd', cl.FFd), ('WFFd', cl.WFFd)], 12, j2, 'two-field')
        claim('IBP on AdS4, two-field currents: (nabla F)^2 ~ 4 F.F + W.F.F, the only relation',
              ok2 and [[str(x) for x in r] for r in rel2] == [['1', '-4', '-1', '0', '0', '0']], rel2)
        j3 = cl.Jets(weyl_in_commutator=False, seed=12)
        r, rb, rab = cl.wtt_space(j3, npts=24)
        claim('W.T.T invariants on the Maxwell jets: dimension 2, spanned by W_abcd T_e^ab T^ecd and its F-dual',
              (r, rb, rab) == (2, 2, 2), (r, rb, rab))
        fam3 = [(['W', 'F', 'T'], ['', 'F', 'W']), (['F', 'F', 'V'], ['', 'W'])]
        tg = [('WTT', cl.WTT), ('WFF', cl.WFF), ('WTTd', cl.WTTd), ('WFFd', cl.WFFd)]
        rel3, ok3 = cl.relations(fam3, tg, 40, j3, 'three-field')
        claim('IBP on AdS4, three-field currents W.F.T and F.F.nabla W: W.T.T ~ W.F.F (and dual), nothing else',
              ok3 and [[str(x) for x in r] for r in rel3] == [['1', '-1', '0', '0'], ['0', '0', '1', '-1']], rel3)
        claim('control: W.T.T ~ 2 W.F.F is not among the relations',
              not any(x == [1, -2, 0, 0] for x in [[int(y) for y in r] for r in rel3]))
        # --- the three-field sector of the data (field counting) and (C2)
        fsl = sorted(glob.glob(str(root / 'data/R5/points/fs_*.log')))
        res = fs_fit.main(fsl)
        claim('field counting: W.F.F coefficient of every class equals the frozen lambda^4 fit; eps, mu checks pass',
              res['_ok'])
        wtt = {c: v['WTT'] for c, v in res.items() if c not in ('_ok', 'total') and v['WTT'] != 0}
        claim('field counting: W.T.T only in (1,4,2), coefficient 5508; odd structures absent',
              wtt == {'g142': 5508} and res['total']['WTT'] == 5508 and res['total']['WFFd'] == 0
              and res['total']['WTTd'] == 0, wtt)
        fr = fs_fit.FROZEN_WFF
        gam = sum(fr[c].get('WFF', 0) + fr[c].get('DF2', 0) for c in fr) + res['total']['WTT']
        claim('(C2): gamma = W.F.F + (nabla F)^2 + W.T.T coefficients = 0 exactly', gam == 0, gam)
        claim('control: without the W.T.T relation gamma = -5508', gam - res['total']['WTT'] == -5508)
        # --- the four-field sector: total derivatives, completeness, BCHR + D-term
        red = ff.reduction(699961, 240, verbose=False)
        claim('four-field jets: free parts 16, 30, 48, 70; invariants of (F, T) rank 10; total derivatives rank 2',
              [len(red['jets'].N[k]) for k in (1, 2, 3, 4)] == [16, 30, 48, 70] and red['rI'] == 10
              and red['rTD'] == 2)
        claim('completeness: flat-space four-photon amplitude ranks 2 + 3 + 3 = quotient dimension 8',
              ff.flat_ranks(699961) == [2, 3, 3] and red['rI'] - red['rTD'] == 8)
        F = zeros(4, 4)
        for m, n in itertools.combinations(X4, 2):
            F[m, n] = Q(rng.randint(-5, 5), rng.randint(1, 3))
            F[n, m] = -F[m, n]
        I = fourd.invariants(zeros(4, 4, 4, 4), F, zeros(4, 4, 4))
        AAb = (I['F2sq'] + I['FFd2']) / 4
        E = fourd.euler(zeros(4, 4, 4, 4), F)
        E2 = fourd.euler(zeros(4, 4, 4, 4), 2 * F)
        E0 = fourd.euler(zeros(4, 4, 4, 4), 0 * F)
        gb4 = (E2 - 4 * E + 3 * E0) / 12
        Fd = fourd.dual2(F)
        Ric = fourd.ricci4(F) - fourd.ricci4(0 * F)
        from geometry import raise4
        RicU = raise4(Ric)
        from geometry import ETA4
        Fm = np.array([[F[c, b] * ETA4[b] for b in X4] for c in X4], dtype=object)     # F_c^b
        Fdm = np.array([[Fd[c, b] * ETA4[b] for b in X4] for c in X4], dtype=object)
        # Re[F-_ab R^ac F+_c^b] with F(+/-) = (F -/+ i Fd)/2
        cross = sum((F[a_, b_] * RicU[a_, c_] * Fm[c_, b_] + Fd[a_, b_] * RicU[a_, c_] * Fdm[c_, b_]) / 4
                    for a_ in X4 for b_ in X4 for c_ in X4)
        lw2 = AAb / 2 - 4 * cross
        claim('F^4 parts of the Weyl-squared and Gauss-Bonnet invariants on shell are both -A Abar/2 (exact)',
              lw2 == -AAb / 2 and gb4 == -AAb / 2, (lw2 / AAb, gb4 / AAb))
        f4l = sorted(glob.glob(str(root / 'data/R5/points/f4_*.log')))
        r4 = f4_fit.main(f4l)
        claim('W^4: 96 |W+.W+|^2 from t8t8R^4 alone, no same-chirality part (D-term normalization s_D = 1)',
              r4['W4'] == [24, 24, 0] and r4['sD'] == 1, r4['W4'])
        tot = dict(zip(r4['labels'], r4['canon']['total+CS']))
        claim('F^4 data: every configuration fit consistent (c02 check, invariant fits)', r4['ok'])
        claim('F^4 = BCHR + D-term in (F.F)^2, (F.Fd)^2, dA.dAbar, boxA.boxAbar: 816, 816, -816, 24 (x = y = 0)',
              all(r4['diff'][l] == 0 for l in ('(F2)^2', '(FFd)^2', 'dA.dAb', 'boxA.boxAb')),
              [tot[l] for l in ('(F2)^2', '(FFd)^2', 'dA.dAb', 'boxA.boxAb')])
        claim('F^4: no same-chirality Re(dA.dA), no further eight-derivative structure',
              tot['Re dA.dA'] == 0 and all(tot[l] == 0 for l in r4['labels'][6:]))
        claim('F^4 at W = 0: the stress-tensor structure X = T^ab nabla_a F_cd nabla_b F^cd has coefficient 2754',
              tot['T.dF.dF'] == 2754, tot['T.dF.dF'])
        claim('control: the opposite sign of the D-term misses (F.F)^2 by 2 x 1248',
              tot['(F2)^2'] - (-Q(3456, 2) - (96 * 36 + 1536)) / 4 == 2496)
        # --- weight 4 (W ~ F^2): the source of the second Bianchi identity in nabla W (weight4.py)
        import weight4 as w4
        full = w4.reduction(699961, 300)
        co = full['co']
        claim('weight 4: free nabla W 24, free nabla nabla W 42; invariants rank 13; total derivatives rank 3',
              (full['nV'], full['nZ'], full['rI'], full['rTD']) == (24, 42, 13, 3))
        claim('weight 4: W.dF.dF ~ W.F.F - X/2 (all 235 currents, p = 699961)', w4.coefficient_of_X(full) == Q(1, 2),
              w4.coefficient_of_X(full))
        tot4 = (5508 * (co['WdFdF'] - co['WFF']) + 2754 * co['TdFdF']) % 699961
        claim('F^4: 5508 W.dF.dF + 2754 X ~ 5508 W.F.F, so X cancels: the four-field action is BCHR + D-term exactly',
              w4.independent(full, [tot4]) == 0)
        claim('controls: X, (F.F)^2, W.W, W.F.F are each independent modulo total derivatives',
              all(w4.independent(full, [co[k]]) == 1 for k in ('TdFdF', 'F2sq', 'WW', 'WFF')))
        three = w4.reduction(699953, 200, w4.THREE_FIELD, seed=5)
        claim('weight 4: the relation comes from the 15 three-field currents W.F.dF, dW.F.F alone (p = 699953)',
              three['ncur'] == 15 and w4.coefficient_of_X(three) == Q(1, 2))
        nosrc = w4.reduction(699961, 200, w4.THREE_FIELD, src=False)
        claim('control: with the Bianchi source dropped, W.dF.dF ~ W.F.F without X (the relation of closure.py)',
              w4.coefficient_of_X(nosrc) == 0)
        four = w4.reduction(699961, 300, w4.FOUR_FIELD)
        claim('control: the four-field currents (F^3 dF, F dF^3, F^2 dF ddF, F^3 dddF, W dW) do not reduce X',
              w4.coefficient_of_X(four) is None and w4.independent(four, [four['co']['TdFdF']]) == 1)
    print('%d passed, %d failed (%.0f s)' % (NPASS, NFAIL, time.time() - t0))
    sys.exit(1 if NFAIL else 0)


if __name__ == '__main__':
    main()
