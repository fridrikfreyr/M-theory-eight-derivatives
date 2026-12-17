#!/usr/bin/env python3
"""data_fit.py -- the reduced Lagrangian L_red (local classes, unit weights of weights.txt, no C^X8) as a density
in (W, F, T) from the stored logs alone, exactly mod each prime.

Three families of stored evaluations share the base data (W, F, T) of points.config(k) (seeds 1000 + k):
  fs, configurations 1-6:  W -> mu W, (F, T) -> eps (F, T) on a grid; gives c_{a,k} per sector (chiral_fit.fit);
  f4, configurations 1-40: mu = 0, eps = 1..4; gives c_{0,2}, c_{0,4}, c_{0,6}, c_{0,8} (31104 subtracted);
  s7, configurations 1-12: W -> l^2 W, F -> l F, T -> l^2 T, l = 1..5; gives the weight-graded parts Lambda_w,
      w = 2, 4, 6, 8, 10.
The unknowns are the coefficients of L_red on bases of contractions of every density type of common.TYPES (parity even
by default; --odd adds the parity-odd contractions as unknowns).  Each datum is a linear equation; the system is solved
mod each prime with its rank, consistency and the undetermined directions per type reported.
Usage: python3 -E -s -B scripts/fourd/mixed/data_fit.py [--odd] [--primes ...] [--out FILE]
Needs the stored logs in data/R5/points/ and data/R5/mixed/fscs_*.log, which are not distributed with this package.
"""
import argparse, sys, time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import common as cm                                       # noqa: E402
import chiral_fit as cf                                   # noqa: E402
from fourfield import rref, rank_p, nullspace_p           # noqa: E402

ALLTYPES = [t for ts in cm.TYPES.values() for t in ts]
GROUPS = [['WWFF'], ['WWTT'], ['WFFFF'], ['WFFTT'], ['WWWFF'], ['FFFFFF'], ['FFFFTT'], ['WWFFFF'], ['WFFFFFF'],
          ['FFFFFFFF'], ['WWFFFF', 'WFFTT']]


def fs_sectors(tot, p):
    """c[(k)][(a, kk)] from the fs grid (configurations with a full grid)."""
    vals = {}
    for (s, k, lam, mu, pp), v in tot.items():
        if s == 'fs' and pp == p:
            vals[(k, 0, int(mu), int(lam), p)] = v
    c, resid = cf.fit(vals)
    ok = all(not r[0] and r[1] == 0 for r in resid.values())
    return {g[0]: d for g, d in c.items()}, ok


def f4_sectors(tot, p):
    """At mu = 0: L = 31104 + c2 e^2 + c4 e^4 + c6 e^6 + c8 e^8, e = 1..4 (exactly determined)."""
    by = defaultdict(dict)
    for (s, k, lam, mu, pp), v in tot.items():
        if s == 'fs' and pp == p and mu == 0 and lam != 0:
            by[k][int(lam)] = v
    out = {}
    for k, d in by.items():
        es = sorted(d)
        if len(es) < 4:
            continue
        A = [[pow(e, 2 * j, p) for j in (1, 2, 3, 4)] for e in es]
        b = [(d[e] - cm.C00) % p for e in es]
        x, r, cons = solve(A, b, p)
        assert r == 4 and cons
        out[k] = dict(zip([(0, 2), (0, 4), (0, 6), (0, 8)], x))
    return out


def s7_weights(tot, p):
    """Lambda_w (w = 2..10) from l = 1..5 (31104 subtracted); exactly determined."""
    by = defaultdict(dict)
    for (s, k, lam, mu, pp), v in tot.items():
        if s == 's7' and pp == p and lam > 0:
            by[k][int(lam)] = v
    out = {}
    for k, d in by.items():
        ls = [l for l in (1, 2, 3, 4, 5) if l in d]
        if len(ls) < 5:
            continue
        A = [[pow(l, w, p) for w in (2, 4, 6, 8, 10)] for l in ls]
        b = [(d[l] - cm.C00) % p for l in ls]
        x, r, cons = solve(A, b, p)
        assert r == 5
        out[k] = dict(zip((2, 4, 6, 8, 10), x))
    return out


def solve(A, b, p):
    M = np.array([list(r) + [bb] for r, bb in zip(A, b)], dtype=np.int64) % p
    R, piv = rref(M, p)
    n = len(A[0])
    x = [0] * n
    for i, c in enumerate(piv):
        if c < n:
            x[c] = int(R[i, n])
    return x, len([c for c in piv if c < n]), n not in piv


def design(p, odd=False, seed=11):
    """Bases of every type and their values at configurations 1..40 (dict type -> (pats, odd flag list, matrix))."""
    eps = cm.eps_lower(p)
    data = {k: cm.config_data(k, p) for k in range(1, 41)}
    bases = {}
    for t in ALLTYPES:
        pats = [(pr, False) for pr in cm.build_basis(t, p, seed=seed)]
        if odd:
            pats += [(pr, True) for pr in cm.build_basis(t, p, seed=seed + 100, odd=True)]
        vals = np.array([[cm.evaluate_pattern(list(t), pr, data[k], p, eps if o else None) for k in range(1, 41)]
                         for pr, o in pats], dtype=np.int64)
        bases[t] = (pats, vals)            # vals[i, k-1]
    return bases


def assemble(p, tot, bases):
    fs, okfs = fs_sectors(tot, p)
    f4 = f4_sectors(tot, p)
    s7 = s7_weights(tot, p)
    offs, n = {}, 0
    for t in ALLTYPES:
        offs[t] = n
        n += len(bases[t][0])
    rows, rhs, labels = [], [], []

    def add(types, k, value, label):
        row = np.zeros(n, dtype=np.int64)
        for t in types:
            row[offs[t]:offs[t] + len(bases[t][0])] = bases[t][1][:, k - 1]
        rows.append(row)
        rhs.append(value % p)
        labels.append(label)
    for k, d in fs.items():
        for sec, v in d.items():
            add(cm.TYPES[sec], k, v, ('fs', k, sec))
    for k, d in f4.items():
        if k in fs:
            continue                        # the fs grid contains the mu = 0 points of configurations 1-6
        for sec, v in d.items():
            add(cm.TYPES[sec], k, v, ('f4', k, sec))
    for k, d in s7.items():
        for w, v in d.items():
            types = [t for t in ALLTYPES if cm.weight(t) == w]
            if not types:
                labels.append(('s7-zero', k, w))
                rows.append(np.zeros(n, dtype=np.int64))
                rhs.append(v % p)
                continue
            add(types, k, v, ('s7', k, w))
    return np.array(rows, dtype=np.int64), np.array(rhs, dtype=np.int64), labels, offs, n, okfs, (fs, f4, s7)


def add_cs(tot, css, only=False, extra=None):
    """Add the Chern-Simons density at every stored point (pieces from the f4 logs, s7cs logs and
    data/R5/mixed/fscs_*.log); points without pieces are dropped and counted."""
    import glob
    import cs_fit
    _, more = cm.parse_vals(sorted(glob.glob(str(cm.ROOT / 'data/R5/mixed/fscs_*.log'))))
    css = {**css, **more}
    phi, ok, _ = cs_fit.fit_phi(verbose=False)
    assert all(ok.values())
    out, missing, cache = {}, 0, {}
    for key, v in tot.items():
        s, k, lam, mu, p = key
        pk = (s, k, lam, mu)
        if pk not in css:
            missing += 1
            continue
        if pk not in cache:
            W, F, T = cs_fit.base(k, s)
            cache[pk] = cs_fit.density_at(phi, F * lam, css[pk])
        c = cm.modq(cache[pk], p)
        out[key] = ((cm.C00 if only else v) + c) % p
    print('C^X8 density added at %d points (%d without Chern-Simons pieces dropped)' % (len(out), missing))
    return out


def solve_system(A, b, p):
    M = np.hstack([A % p, b.reshape(-1, 1) % p])
    R, piv = rref(M, p)
    n = A.shape[1]
    cons = n not in piv
    x = np.zeros(n, dtype=np.int64)
    for i, c in enumerate(piv):
        if c < n:
            x[c] = R[i, n]
    N = nullspace_p(A % p, p)
    return x, len([c for c in piv if c < n]), cons, N


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--odd', action='store_true')
    ap.add_argument('--primes', default=','.join(map(str, cm.PRIMES)))
    ap.add_argument('--logs', default=str(cm.LOGS))
    ap.add_argument('--out', default='')
    ap.add_argument('--cs', action='store_true', help='add the C^X8 density (cs_fit.py) at every point')
    ap.add_argument('--cs-only', action='store_true', help='fit the C^X8 density alone (31104 added)')
    a = ap.parse_args(argv)
    import glob
    files = sorted(glob.glob(a.logs + '/fs_*.log') + glob.glob(a.logs + '/f4_*.log') + glob.glob(a.logs + '/s7*.log'))
    vals, css = cm.parse_vals(files)
    tot = cm.totals(vals)
    if a.cs or a.cs_only:
        tot = add_cs(tot, css, only=a.cs_only)
    result = {}
    for p in map(int, a.primes.split(',')):
        t0 = time.time()
        bases = design(p, odd=a.odd)
        A, b, labels, offs, n, okfs, raw = assemble(p, tot, bases)
        x, r, cons, N = solve_system(A, b, p)
        print('p=%d: %d unknowns (%s), %d equations, rank %d, consistent %s, fs grids consistent %s (%.0f s)'
              % (p, n, 'even+odd' if a.odd else 'even', len(b), r, cons, okfs, time.time() - t0), flush=True)
        for t in ALLTYPES:
            m = len(bases[t][0])
            und = int(rank_p(N[:, offs[t]:offs[t] + m], p)) if len(N) else 0
            xt = x[offs[t]:offs[t] + m]
            print('  %-9s w%d %2d structures, undetermined directions %2d, %s'
                  % (t, cm.weight(t), m, und, 'zero' if not xt.any() else 'nonzero'))
        # per group of types: rows that involve it, and how many of them are not needed to fix it
        # (redundant = rows involving S minus the rank they add; rows of s7 at l = 1 coincide with fs points)
        for grp in GROUPS:
            S = np.concatenate([np.arange(offs[t], offs[t] + len(bases[t][0])) for t in grp])
            ES = np.nonzero((A[:, S] % p).any(axis=1))[0]
            rest = np.setdiff1d(np.arange(len(b)), ES)
            d = r - (rank_p(A[rest] % p, p) if len(rest) else 0)
            kinds = sorted(set(labels[i][0] for i in ES))
            print('  group %-14s unknowns %2d, rows involving it %3d (%s), rank they add %2d, redundant %3d'
                  % ('+'.join(grp), len(S), len(ES), ','.join(kinds), d, len(ES) - d))
        result[p] = dict(x=x, rank=r, cons=cons, N=N, offs=offs, bases=bases, raw=raw, A=A, b=b, labels=labels)
    return result


if __name__ == '__main__':
    main()
