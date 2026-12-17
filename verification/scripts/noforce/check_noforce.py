"""check_noforce.py -- regression for the no-force test on smeared M2 _|_ M2 (sec:W4-branes).

Claims, one PASS/FAIL line each, every one with a control that must fail:
  1. the smeared M2 _|_ M2, isolated M2 and isolated M5 backgrounds of branes.py solve the field equations exactly
     for traceless Hessians (control: a Hessian with a trace);
  2. the hand divergence D_i(H1^-8 H2^-1 u_i (u.u)^3) = -8 (u.u)^4 + 6 (uAu)(u.u)^2 - (u.u)^3 (u.v)
     (control: 6 -> 7);
  3. the coupling -> structure matrix data/R8/coupling_structures.txt reproduces all 319 operators of
     L_(1,6,0) and L_(0,8,0) at a jet point and a prime not used in the fit (control: one entry changed);
  4. dim K_div = 20, the coupling image S_V has dimension 17 and meets K_div in 2 dimensions, pointwise rank 15
     (G^6R alone 15, G^8 alone 6), exact rationals (control: hand divergence with 6 -> 7 is not in K_div);
  5. the integrals over R^6 (data/R8/integrals.txt): every divergence of K_div and every total-derivative
     coupling integrates to zero; the interaction rows have rank 15 on S_V and rank 5 on the five G^8 directions
     with zero single-brane coefficient, gap of at least 10^10 below the smallest kept singular value
     (controls: hand divergence 6 -> 7, and a G^8 monomial added to a total-derivative coupling, do not vanish);
  6. the smeared single-centre integral of H^-9 (u.u)^4 equals pi^3 4^7 B(17/2,1/2) q^(-1/2)
     (control: exponent -1/2 -> -1/4).
Run from the verification directory:
      OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/noforce/check_noforce.py [--fast]
      (--fast skips claim 3).  Cost: see the reader guide, appendices/D/D.6-branes/README.md.
The two data files are read only after their SHA-256 checksums are verified (pointwise.py, integrated.py).
"""
import argparse, random, sys, time
from fractions import Fraction as Q
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import branes                                            # noqa: E402
import structures as S                                   # noqa: E402
import integrated                                        # noqa: E402
from pointwise import load_matrix                        # noqa: E402

RESULTS = []


def claim(name, ok, detail=''):
    RESULTS.append(ok)
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''), flush=True)


def rnd(rng):
    return Q(rng.randint(-9, 9), rng.randint(1, 5))


def sym(rng, n, traceless):
    M = [[Q(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            M[i][j] = M[j][i] = rnd(rng)
    if traceless:
        t = sum(M[i][i] for i in range(n)) / n
        for i in range(n):
            M[i][i] -= t
    return M


def check_eom():
    rng = random.Random(5)
    out = {}
    for tl in (True, False):
        u, v = [rnd(rng) for _ in range(6)], [rnd(rng) for _ in range(6)]
        res = [branes.g4.eom_residuals(*branes.m2m2(u, v, sym(rng, 6, tl), sym(rng, 6, tl))),
               branes.g4.eom_residuals(*branes.m2([rnd(rng) for _ in range(8)], sym(rng, 8, tl))),
               branes.g4.eom_residuals(*branes.m5([rnd(rng) for _ in range(5)], sym(rng, 5, tl)))]
        out[tl] = [max(max(abs(x) for x in e.flat), max(abs(x) for x in m.flat)) for e, m in res]
    claim('field equations: smeared M2 _|_ M2, M2, M5 exact for traceless Hessians', all(x == 0 for x in out[True]),
          f'residuals {out[True]}')
    claim('control: a Hessian with a trace violates the field equations on all three',
          all(x != 0 for x in out[False]), f'residuals {[str(x) for x in out[False]]}')


def check_hand():
    st = S.m2m2_structures()
    names = [S.name(m) for m in st]
    idx = {nm: k for k, nm in enumerate(names)}
    vec = ('', 'u', (('c', 'u', '', 'u'),) * 3)            # H1^-8 H2^-1 u_i (u.u)^3
    assert vec in S.vectors(7, 'uv', 'AB')
    ok = {}
    for c6 in (6, 7):
        target = {idx['uu.uu.uu.uu']: -8, idx['uu.uu.uAu']: c6, idx['uu.uu.uu.uv']: -1}
        bad = 0
        for seed in range(5):
            pt = S.Point(6, 2, 300 + seed)
            d = S.divergence(vec, pt)
            J = pt.J
            pred = sum(c * S.eval_mono(st[k], J) for k, c in target.items()) % S.P
            bad += (d - pred) % S.P != 0
        ok[c6] = bad
    claim('hand divergence D_i(H1^-8 H2^-1 u_i (u.u)^3) = -8 (u.u)^4 + 6 (uAu)(u.u)^2 - (u.u)^3 (u.v)', ok[6] == 0, f'{ok[6]}/5 points off')
    claim('control: coefficient 6 -> 7 fails', ok[7] == 5, f'{ok[7]}/5 points off')


def check_couplings(prime=699733, seed=101):
    import importlib.util
    spec = importlib.util.spec_from_file_location('fourd_evaluate', HERE.parent / 'fourd' / 'evaluate.py')
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    from points import jets
    u, v, A, B = jets(seed)
    R, G, DG = branes.m2m2(u, v, A, B)
    F = ev.Field(prime)
    tens = {'R': F.tensor(R), 'G': F.tensor(G), 'D': F.tensor(DG)}
    st = S.m2m2_structures()
    J = {'u': u, 'v': v, 'A': A, 'B': B}
    cache = {}
    sv = [S.eval_mono(m, J, cache) for m in st]
    M = load_matrix()
    bad, ctrl = 0, 0
    for cls in ('g160', 'g080'):
        terms = ev.read(cls)
        assert len(terms) == len(M[cls])
        jc = next(j for j in range(len(terms)) if any(M[cls][j][k] and sv[k] for k in range(51)))
        for j, (c, fs) in enumerate(terms):
            val = ev.run(ev.prepare(fs), tens, F)
            pred = sum(M[cls][j][k] * sv[k] for k in range(51) if M[cls][j][k])
            bad += (pred.numerator - val * pred.denominator) % prime != 0
            if j == jc:                                   # control: one nonzero entry changed by 1
                k = next(k for k in range(51) if M[cls][j][k] and sv[k])
                pert = pred + sv[k]
                ctrl += (pert.numerator - val * pert.denominator) % prime != 0
    claim(f'coupling -> structure matrix reproduces all 319 operators at a fresh point (seed {seed}, p = {prime})',
          bad == 0, f'{bad} mismatches')
    claim('control: one matrix entry changed by 1 is detected in both classes', ctrl == 2)


def rank_q(rows):
    return len(integrated.row_reduce_rational([list(r) for r in rows])) if rows else 0


def check_pointwise():
    K = integrated.kdiv_rational()
    M = load_matrix()
    names = [S.name(m) for m in S.m2m2_structures()]
    kd = len(K)
    out = {}
    for nm, rows in (('both', M['g160'] + M['g080']), ('g160', M['g160']), ('g080', M['g080'])):
        rV = rank_q(rows)
        rVK = rank_q(rows + K)
        out[nm] = (rV, rV + kd - rVK, rVK - kd)
    claim('dim K_div = 20; S_V: dim 17, 2 inside K_div, pointwise rank 15; G^6R alone 15; G^8 alone 6',
          kd == 20 and out['both'] == (17, 2, 15) and out['g160'][2] == 15 and out['g080'][2] == 6,
          f'K_div {kd}; (image, inside K_div, pointwise rank): {out}')
    hand = [Q(0)] * 51
    hand[names.index('uu.uu.uu.uu')] = Q(-8)
    hand[names.index('uu.uu.uu.uv')] = Q(-1)
    ok = {}
    for c6 in (6, 7):
        hand[names.index('uu.uu.uAu')] = Q(c6)
        ok[c6] = rank_q(K + [hand]) == kd
    claim('the hand divergence lies in K_div; control: 6 -> 7 does not', ok[6] and not ok[7], f'{ok}')


def check_integrated():
    res = integrated.analyse([str(integrated.DATA)])
    claim('integrals: every divergence of K_div and the hand divergence vanish (relative < 1e-25)',
          res['ctrl_div'] < mp.mpf(10) ** -25, mp.nstr(res['ctrl_div'], 3))
    claim('control: hand divergence 6 -> 7 does not integrate to zero', res['ctrl_fail'] > mp.mpf(10) ** -3,
          mp.nstr(res['ctrl_fail'], 3))
    claim('integrated no-force rows: rank 15 on S_V (= pointwise rank), rank 5 on the five G^8 directions',
          res['rank_SV'] == 15 and res['rank_W5'] == 5 and res['rank_G8'] == 6 and res['rank_G6R'] == 15,
          f"S_V {res['rank_SV']}, five G^8 {res['rank_W5']}, G^8 {res['rank_G8']}, G^6R {res['rank_G6R']}")
    claim('gap: smallest kept singular value on S_V exceeds the largest dropped by 10^10',
          res['gap_SV'][0] > 10 ** 10 * res['gap_SV'][1], f"{mp.nstr(res['gap_SV'][0], 3)} vs {mp.nstr(res['gap_SV'][1], 3)}")
    claim('total-derivative couplings (S_V cap K_div, dim 2) have zero interaction energy',
          res['dim_cap'] == 2 and res['ctrl_cdiv'] < mp.mpf(10) ** -25, mp.nstr(res['ctrl_cdiv'], 3))
    claim('control: a G^8 monomial added to such a coupling has nonzero interaction energy',
          res['ctrl_cfail'] > mp.mpf(10) ** -3, mp.nstr(res['ctrl_cfail'], 3))
    claim('parallel pairs alone (no crossing branes) fix exactly the single-brane direction of G^8',
          res.get('rank_par') == 1, str(res.get('rank_par')))


def check_single():
    I, conf, _ = integrated.read_ints([str(integrated.DATA)])
    names = [S.name(m) for m in S.m2m2_structures()]
    k = names.index('uu.uu.uu.uu')
    worst = {}
    for e in (mp.mpf(-1) / 2, mp.mpf(-1) / 4):
        w = mp.mpf(0)
        for lab, cs in conf.items():
            if len(cs) == 1 and cs[0].startswith('1:'):
                qq = Q(cs[0].split(":")[2]); q = mp.mpf(qq.numerator) / qq.denominator
                exact = mp.pi ** 3 * 4 ** 7 * mp.beta(mp.mpf(17) / 2, mp.mpf(1) / 2) * q ** e
                w = max(w, abs(I[lab][k] / exact - 1))
        worst[e] = w
    a, b = worst.values()
    claim('single smeared M2: integral of H^-9 (u.u)^4 = pi^3 4^7 B(17/2,1/2) q^(-1/2)', a < mp.mpf(10) ** -30,
          mp.nstr(a, 3))
    claim('control: q^(-1/4) does not fit', b > mp.mpf(10) ** -3, mp.nstr(b, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fast', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    check_eom()
    check_hand()
    if not a.fast:
        check_couplings()
    check_pointwise()
    check_integrated()
    check_single()
    n = len(RESULTS)
    print(f'{sum(RESULTS)}/{n} PASS, {time.time() - t0:.0f} s')
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == '__main__':
    main()
