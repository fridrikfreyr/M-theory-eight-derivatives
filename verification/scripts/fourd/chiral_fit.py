#!/usr/bin/env python3
"""chiral_fit.py -- field-counting coefficients c_{a,k} of the reduced Lagrangian on the chiral sector.

Reads stored VAL/CS lines of the chiral configurations (not distributed), forms the total (weights.txt) and solves, per (configuration, s, p),
    L(mu, eps) = sum_{(a,k) in MONO} c_{a,k} mu^a eps^k        (a Weyl tensors, k factors of F or nabla F)
on the 16-point grid mu in {0, +-1, +-2}, eps in {1, 2, 3} plus (0, 4), after subtracting c_{0,0} = 31104;
three redundant equations are a check.
MONO is every (a, k) with k even and weight 2a + k + #nablaF <= 8 that has a nonzero chiral invariant
(a = 1, k = 0 has none).  Prints the redundant residuals and, per (a, k), the configurations on which c_{a,k} != 0.
Returns the table c[(s, p, k)][(a, kk)] for the total-derivative test.
Usage: python3 -E -s -B scripts/fourd/chiral_fit.py LOGS...   (stored chi_*.log files; not distributed)
"""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev

C00 = 31104                  # vacuum constant (Freund-Rubin), subtracted: Q_0 is known at four eps only
MONO = [(0, 2), (0, 4), (0, 6), (0, 8), (1, 2), (1, 4), (1, 6), (2, 0), (2, 2), (2, 4), (3, 0), (3, 2), (4, 0)]


def parse(files):
    vals = defaultdict(dict)            # (k, s, mu, eps, p) -> {class: value}
    css = {}
    eom = []
    for f in files:
        for line in open(f):
            w = line.split()
            if not w:
                continue
            if w[0] == 'VAL':
                key = tuple(int(x) for x in w[2:7])
                vals[key][w[7]] = int(w[8])
            elif w[0] == 'CS':
                css[tuple(int(x) for x in w[2:7])] = [int(x) for x in w[7:]]
            elif w[0] == 'EOM':
                eom.append(w[7] == 'True')
    return vals, css, eom


def totals(vals, override=None):
    from fractions import Fraction
    wts = ev.weights()
    for cl, fac in (override or {}).items():
        wts[cl] = wts[cl] * Fraction(fac)
    out = {}
    for key, d in vals.items():
        if len(d) != len(ev.CLASSES):
            continue
        p = key[4]
        F = ev.Field(p)
        out[key] = sum(F.fr(wts[c]) * d[c] for c in ev.CLASSES) % p
    return out


def fit(tot, mono=MONO):
    """c[(k, s, p)] = {(a, kk): residue}; also the residuals of the redundant equations."""
    groups = defaultdict(dict)
    for (k, s, mu, eps, p), v in tot.items():
        groups[(k, s, p)][(mu, eps)] = v
    out, resid = {}, {}
    for g, pts in sorted(groups.items()):
        p = g[2]
        P = sorted(pts)
        if len(P) < len(mono):
            continue
        A = [[pow(mu, a, p) * pow(eps, kk, p) % p for (a, kk) in mono] for (mu, eps) in P]
        b = [(pts[q] - C00) % p for q in P]
        x, r = solve_check(A, b, p)
        out[g] = dict(zip(mono, x))
        resid[g] = r
    return out, resid


def solve_check(A, b, p):
    """Solve the overdetermined A x = b mod p (full column rank assumed); return x and the redundant residuals."""
    import numpy as np
    from fourfield import rref
    M = np.array([row + [bi] for row, bi in zip(A, b)], dtype=np.int64) % p
    R, piv = rref(M, p)
    n = len(A[0])
    assert piv[:n] == list(range(n)), 'grid does not determine the polynomial'
    inconsistent = n in piv
    x = [int(R[i, n]) for i in range(n)]
    res = [(sum(a * xi for a, xi in zip(row, x)) - bi) % p for row, bi in zip(A, b)]
    return x, (inconsistent, sum(1 for t in res if t))


def main(files):
    vals, css, eom = parse(files)
    tot = totals(vals)
    c, resid = fit(tot)
    print('evaluations %d (complete %d); EOM lines %d all exact: %s' % (len(vals), len(tot), len(eom), all(eom)))
    print('fits %d; redundant equations consistent on all: %s' % (len(c), all(not r[0] and r[1] == 0 for r in resid.values())))
    print('CS pieces (Y1, *F^Y2) zero at every point: %s (%d points)' % (all(not any(v[:5]) for v in css.values()), len(css)))
    for m in MONO:
        print('c%s nonzero on %d of %d fits' % (m, sum(1 for d in c.values() if d[m]), len(c)))
    return c


def predict(c, extra_files):
    """Compare points outside the fit grid (odd eps, |mu| = 3, eps = 5) with the fitted polynomial.
    Control: the same comparison with c_{0,6} shifted by one fails."""
    vals, _, _ = parse(extra_files)
    tot = totals(vals)
    n = bad = badc = 0
    for (k, s, mu, eps, p), v in sorted(tot.items()):
        g = c.get((k, s, p))
        if g is None:
            continue
        pred = (C00 + sum(x * pow(mu, a, p) * pow(eps, kk, p) for (a, kk), x in g.items())) % p
        ctrl = (pred + pow(eps, 6, p)) % p
        n += 1
        bad += pred != v
        badc += ctrl != v
    print('extra points %d: %d disagree with the fit; control (c06 + 1): %d disagree' % (n, bad, badc))
    return n, bad, badc


if __name__ == '__main__':
    args = sys.argv[1:]
    extra = [a for a in args if 'xchi_' in a]
    c = main([a for a in args if a not in extra])
    if extra:
        predict(c, extra)
