#!/usr/bin/python3
"""points.py -- evaluate the action (every class, unit weights) on uplifted 4d configurations.

Usage: OPENBLAS_NUM_THREADS=1 nice -n 19 /usr/bin/python3 -B scripts/fourd/points.py \
           --set s7 --configs 1-12 --lams 1,2,3,4 --primes 699961,699953 --worker 0/6 > log
Configuration k of a set is drawn from random.Random(seed(set) + k): W, T = nabla F from exact bases
with integer coordinates in [-3, 3], F with integer entries in [-3, 3]; the sets 'se7', 'sew' add a Bochner
tensor B (coordinates in [-2, 2]) times --mu; 'w', 'sew' have F = T = 0. The set 'fs' (field counting) has the
base data of 's7' with W -> mu W (--mu) and (F, T) -> eps (F, T) (eps given as --lams).  lambda scales W -> l^2 W, F -> l F, T -> l^2 T.
Output lines: 'VAL set k lam mu p class value' (value mod p, class with unit weight), and
'CS set k lam mu Y1_0..Y1_3 sY2 domega' (exact rationals) for the Chern-Simons pieces.
About 60-80 s per (configuration, lambda, prime) on one core, 1.6 GB peak.
"""
import argparse, random, sys, time, resource
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import (Q, zeros, weyl_basis_4d, maxwell_jet_basis, bochner_basis, cp3_curvature,
                      Config, uplift, eom_residuals)
import evaluate as ev
import cs

SEEDS = {'s7': 1000, 'se7': 5000, 'w': 9000, 'sew': 7000, 'fs': 1000}
SIGNS = (1, 1, -1, 1)          # (sG, sT, sA, sJ): a solution of the 11d field equations (check_eom)


def config(setname, k, lam=1, mu=1, bases=None):
    Wb, Tb, Bb = bases
    rng = random.Random(SEEDS[setname] + k)
    W = sum((Q(rng.randint(-3, 3)) * b for b in Wb), zeros(4, 4, 4, 4))
    T = sum((Q(rng.randint(-3, 3)) * b for b in Tb), zeros(4, 4, 4))
    F = zeros(4, 4)
    for m in range(4):
        for n in range(m + 1, 4):
            v = Q(rng.randint(-3, 3))
            F[m, n], F[n, m] = v, -v
    if setname in ('w', 'sew'):   # Weyl tensor only (F = T = 0)
        F, T = zeros(4, 4), zeros(4, 4, 4)
    RK = cp3_curvature()
    if setname in ('se7', 'sew'):
        RK = RK + Q(mu) * sum((Q(rng.randint(-2, 2)) * b for b in Bb), zeros(6, 6, 6, 6))
    lam = Q(lam)
    if setname == 'fs':           # field counting: W -> mu W, (F, T) -> eps (F, T); same base data as 's7'
        return W * Q(mu), F * lam, T * lam, RK
    return W * lam ** 2, F * lam, T * lam ** 2, RK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', default='s7')
    ap.add_argument('--configs', default='1-12')
    ap.add_argument('--lams', default='1,2,3,4')
    ap.add_argument('--mu', default='1')
    ap.add_argument('--primes', default='699961')
    ap.add_argument('--worker', default='0/1')
    ap.add_argument('--classes', default=','.join(ev.CLASSES))
    ap.add_argument('--nocs', action='store_true')
    ap.add_argument('--csonly', action='store_true')
    a = ap.parse_args()
    lo, hi = map(int, a.configs.split('-')) if '-' in a.configs else (int(a.configs), int(a.configs))
    tasks = [(k, Q(l)) for k in range(lo, hi + 1) for l in a.lams.split(',')]
    wi, wn = map(int, a.worker.split('/'))
    tasks = tasks[wi::wn]
    bases = (weyl_basis_4d(), maxwell_jet_basis(), bochner_basis())
    fields = [ev.Field(int(p)) for p in a.primes.split(',')]
    classes = a.classes.split(',')
    terms = {c: ev.read(c) for c in classes}
    sG, sT, sA, sJ = SIGNS
    for k, lam in tasks:
        t0 = time.time()
        W, F, T, RK = config(a.set, k, lam, Q(a.mu), bases)
        R, G, DG, _ = uplift(Config(W, F, T, RK, sG, sT, sA, sJ))
        if not a.nocs:
            Y1, sY2, dom = cs.pieces(R, F, sG, sT, sA)
            print('CS', a.set, k, lam, a.mu, *Y1, sY2, dom, flush=True)
        for Fp in ([] if a.csonly else fields):
            vals = ev.evaluate(R, G, DG, Fp, classes, terms)
            for c in classes:
                print('VAL', a.set, k, lam, a.mu, Fp.p, c, vals[c], flush=True)
        print('TIME', a.set, k, lam, a.mu, '%.1f s' % (time.time() - t0),
              'maxrss %.0f MB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6), flush=True)


if __name__ == '__main__':
    main()
