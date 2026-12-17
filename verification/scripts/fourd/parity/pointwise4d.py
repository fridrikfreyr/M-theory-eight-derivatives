#!/usr/bin/env python3
"""pointwise4d.py -- four-dimensional pointwise parity tests, exact mod p, on generic mixed-chirality data.

At a point, active parity acts on the oriented-frame data J = (W, F, T) by rho = diag(1, -1, 1, 1) on every index,
with eps_0123 = +1 fixed (see reflect.py for the eleven-dimensional side).  Checked:
  Q1  every even contraction of every density type (common.build_basis, seed 11) is invariant and every odd one
      (one epsilon, seed 111, as in data_fit.design) changes sign; in each of the four types where the fit of the stored
      data leaves odd directions open (WWTT, WFFTT, WWWFF, WWFFFF) a pseudoscalar is nonzero at the points used;
  Q2  the target P of target.py (BCHR + every line of eq:W2-LD) is invariant: P(rho J) = P(J);
  Q3  the primitive phi of the C ^ X8 density (cs_fit.fit_phi, exact): every coefficient of an odd invariant
      s^i q^j (q = F.*F, j odd) vanishes, so phi(rho F) = phi(F); with U4 of reflect.py the density is invariant;
controls:
  Q4  P plus one odd contraction of WFFTT fails the pointwise test;
  Q5  F.*F and W.*W are total derivatives (of the non-invariant currents A ^ F and the gravitational Chern-Simons
      current; on shell W.*W is the Pontryagin density) and are odd: a pointwise failure can be a divergence, so
      the pointwise test is a statement about the representative.  The reduced density L_red is the uplifted
      Lagrangian at the point, with no integration by parts, so the test applies to it directly.
Usage (from the verification directory): OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/fourd/parity/pointwise4d.py
    [--prime 699961]
Cost (measured): about 90 s (the odd bases), under 100 MB.
Q3 fits phi to the Chern-Simons pieces stored at the configurations of set s7 (CS lines of s7cs_*, s7_w*, s7neg*,
s7zero* in data/R5/points/, not distributed with this package).  Without them Q3 is reported as NOT RUN, is not
counted as passed, and the exit status is 3.
"""
import argparse, sys, time
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'mixed'))
sys.path.insert(0, str(HERE.parent))
import common as cm                                       # noqa: E402
import data_fit as dfit                                   # noqa: E402
from target import Target                                 # noqa: E402

AFFECTED = ['WWTT', 'WFFTT', 'WWWFF', 'WWFFFF']


def reflect(X, p, axis=1):
    """rho.X for rho = diag(..., -1 at axis, ...) acting on every index of X (mod p)."""
    s = np.ones(4, dtype=np.int64)
    s[axis] = -1
    out = X.copy()
    for ax in range(X.ndim):
        sh = [1] * X.ndim
        sh[ax] = 4
        out = out * s.reshape(sh)
    return out % p


def rj(d, p):
    return {k: reflect(v, p) for k, v in d.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--prime', type=int, default=699961)
    ap.add_argument('--npts', type=int, default=6)
    a = ap.parse_args(argv)
    p = a.prime
    claims = []

    def claim(name, ok):
        claims.append((name, bool(ok)))
        print('%s  %s' % ('PASS' if ok else 'FAIL', name), flush=True)

    t0 = time.time()
    gen = cm.Gen(p, seed=31)
    pts = [gen.point() for _ in range(a.npts)]
    rpts = [rj(d, p) for d in pts]
    eps = cm.eps_lower(p)
    odd_witness = {}
    ok_even, ok_odd, nodd, neven = True, True, 0, 0
    first_odd = {}
    for t in dfit.ALLTYPES:
        for pr in cm.build_basis(t, p, seed=11):
            neven += 1
            for d, e in zip(pts, rpts):
                ok_even &= cm.evaluate_pattern(list(t), pr, d, p) == cm.evaluate_pattern(list(t), pr, e, p)
        for pr in cm.build_basis(t, p, seed=111, odd=True):
            nodd += 1
            first_odd.setdefault(t, pr)
            for d, e in zip(pts, rpts):
                v, w = cm.evaluate_pattern(list(t), pr, d, p, eps), cm.evaluate_pattern(list(t), pr, e, p, eps)
                ok_odd &= w == (-v) % p
                if v and t not in odd_witness:
                    odd_witness[t] = v
    print('  bases and evaluations %.0f s' % (time.time() - t0))
    claim('Q1 %d even contractions invariant at %d points' % (neven, a.npts), ok_even and neven == 67)
    claim('Q1 %d odd contractions change sign at %d points' % (nodd, a.npts), ok_odd and nodd == 58)
    claim('Q1 nonzero pseudoscalar in each of %s (%s)' % (', '.join(AFFECTED),
                                                        ', '.join('%s %d' % (t, odd_witness.get(t, 0)) for t in AFFECTED)),
          all(t in odd_witness for t in AFFECTED))
    P = Target(p)
    pv = [P(d['W'], d['F'], d['T']) % p for d in pts]
    pr_ = [P(e['W'], e['F'], e['T']) % p for e in rpts]
    claim('Q2 P(rho J) = P(J) at %d points' % a.npts, pv == pr_)
    # Q3: the C ^ X8 primitive (needs the stored Chern-Simons pieces of set s7; see the docstring)
    import cs_fit
    notrun = []
    if not sorted(cm.LOGS.glob('s7cs_*.log')):
        notrun.append('Q3')
        print('NOT RUN  Q3 phi and its odd coefficients: needs the Chern-Simons pieces %s/s7cs_*.log (not distributed)'
              % cm.LOGS.relative_to(cm.ROOT), flush=True)
    else:
        phi, ok, _ = cs_fit.fit_phi(verbose=False)
        oddc = [c for deg in (2, 4, 6) for c, (i, j) in zip(phi[deg], cs_fit.monos(deg)) if j % 2]
        claim('Q3 phi fitted exactly (%s) and its odd coefficients vanish (%d of them)'
              % (', '.join('phi_%d %s' % (d, ok[d]) for d in (2, 4, 6)), len(oddc)),
              all(ok.values()) and all(c == 0 for c in oddc) and len(oddc) > 0)
    # Q4: an inserted odd scalar
    t = 'WFFTT'
    pr = first_odd[t]

    def bad(d):
        return (P(d['W'], d['F'], d['T']) + cm.evaluate_pattern(list(t), pr, d, p, eps)) % p
    claim('Q4 control: P + one odd WFFTT contraction is not invariant',
          any(bad(d) != bad(e) for d, e in zip(pts, rpts)))
    # Q5: odd total derivatives fail the pointwise test
    def FdF(d):
        return cm.evaluate_pattern(['F', 'F'], [(0, 4), (1, 5), (2, 6), (3, 7)], d, p, eps)

    def WdW(d):
        # W_ab^cd *W_cd^ab  ~  eps contractions; pattern: W(0..3) W(4..7) eps(8..11): (0,8),(1,9),(2,6),(3,7),(4,10),(5,11)
        return cm.evaluate_pattern(['W', 'W'], [(0, 8), (1, 9), (2, 6), (3, 7), (4, 10), (5, 11)], d, p, eps)
    fv = [(FdF(d), FdF(e)) for d, e in zip(pts, rpts)]
    wv = [(WdW(d), WdW(e)) for d, e in zip(pts, rpts)]
    claim('Q5 control: F.*F (a divergence) is odd and nonzero', all(x and y == (-x) % p for x, y in fv))
    claim('Q5 control: W.*W (Pontryagin on shell, a divergence) is odd and nonzero',
          all(x and y == (-x) % p for x, y in wv))
    npass = sum(ok for _, ok in claims)
    print('%d PASS, %d FAIL, %d NOT RUN (%.0f s)' % (npass, len(claims) - npass, len(notrun), time.time() - t0))
    main.notrun = notrun
    return claims


if __name__ == '__main__':
    cl = main()
    sys.exit(1 if not all(ok for _, ok in cl) else (3 if main.notrun else 0))
