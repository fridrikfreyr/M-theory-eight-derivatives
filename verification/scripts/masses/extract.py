#!/usr/bin/python3
"""extract.py -- reader and coefficient extraction for real-mass node tables.  Library; tests in check_extract.py.

Nothing here knows the predicted series: the target is passed in from data/R6/prediction_cc0.json by the caller.
All arithmetic is mpmath at mp.dps (default 40) unless the caller lowers it on purpose (roundoff tests).

INPUT FORMAT (one grid = one metadata JSON + one CSV; see the guide 04-holography/4.4-masses):
  metadata  {"grid": "M2", "radial_rule": "gauss-legendre", "n_radial": 6, "n_ang": 5, "M": 24, "rho0": "0.3",
             "sampled": "c" | "c2", "phase0": "0", "digits": 30, "classes": ["J_M", ..., "CS", "Page"],
             "local_classes": [...], "status": "complete" | "partial", "source": "<producer's file>"}
  rows      grid,rnode,r,w,m,class,re,im
            rnode  = 0..n_radial-1 (radial quadrature node), r, w = node and weight (as decimal strings),
            m      = 0..M-1, extraction point t_m = rho0 * exp(2 pi i (m + phase0)/M) of the sampled variable
                     (t = c or t = c^2),
            value  = re + i im: the class's integrand at (r_rnode, t_m), already integrated over the internal angles
                     with the grid's angular rule, NOT yet multiplied by w.
  A grid is complete when every (rnode, m, class) appears exactly once.  Missing or duplicated keys are errors;
  a partial grid can be summed only with allow_partial=True and the result is flagged partial, never an estimate.
"""
import csv
import json

import mpmath as mp

mp.mp.dps = 40


class GridError(Exception):
    pass


def load(meta_path, csv_path):
    with open(meta_path) as f:
        meta = json.load(f)
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    return Grid(meta, rows)


class Grid:
    def __init__(self, meta, rows):
        self.meta = meta
        self.name = meta['grid']
        self.nr, self.M = int(meta['n_radial']), int(meta['M'])
        self.rho0 = mp.mpf(meta['rho0'])
        self.phase0 = mp.mpf(meta.get('phase0', '0'))
        self.sampled = meta.get('sampled', 'c')
        if self.sampled not in ('c', 'c2'):
            raise GridError('sampled must be c or c2')
        self.classes = list(meta['classes'])
        self.vals = {}          # (rnode, m, class) -> mpc
        self.w = {}             # rnode -> weight
        dup = []
        for row in rows:
            if row.get('grid', self.name) != self.name:
                raise GridError('row of grid %s in grid %s' % (row['grid'], self.name))
            key = (int(row['rnode']), int(row['m']), row['class'])
            if key in self.vals:
                dup.append(key)
            if row['class'] not in self.classes:
                raise GridError('unknown class %s' % row['class'])
            self.vals[key] = mp.mpc(mp.mpf(row['re']), mp.mpf(row.get('im', '0') or '0'))
            wr = mp.mpf(row['w'])
            if key[0] in self.w and self.w[key[0]] != wr:
                raise GridError('inconsistent weight at rnode %d' % key[0])
            self.w[key[0]] = wr
        if dup:
            raise GridError('duplicated nodes: %s' % dup[:5])
        self.missing = [(i, m, k) for i in range(self.nr) for m in range(self.M) for k in self.classes
                        if (i, m, k) not in self.vals]
        extra = [key for key in self.vals if not (0 <= key[0] < self.nr and 0 <= key[1] < self.M)]
        if extra:
            raise GridError('nodes outside the grid: %s' % extra[:5])
        self.complete = not self.missing

    def point(self, m):
        return self.rho0 * mp.expjpi(2 * (m + self.phase0) / self.M)

    def integrated(self, cls, allow_partial=False):
        """radial sum F_cls(t_m) = sum_i w_i f_cls(r_i, t_m) for every m"""
        if not self.complete and not allow_partial:
            raise GridError('grid %s is partial (%d of %d values missing): no estimate'
                            % (self.name, len(self.missing), self.nr * self.M * len(self.classes)))
        out = []
        for m in range(self.M):
            out.append(mp.fsum(self.w[i] * self.vals[(i, m, cls)] for i in range(self.nr) if (i, m, cls) in self.vals))
        return out

    def coefficient(self, power_of_c, classes=None, allow_partial=False):
        """Taylor coefficient of c^power_of_c, summed over the given classes (default all)"""
        classes = self.classes if classes is None else classes
        if self.sampled == 'c2':
            if power_of_c % 2:
                raise GridError('odd power with sampled = c2')
            n = power_of_c // 2
        else:
            n = power_of_c
        tot = mp.mpc(0)
        for cls in classes:
            F = self.integrated(cls, allow_partial)
            tot += dft_coefficient(F, [self.point(m) for m in range(self.M)], n)
        return tot

    def aliases(self, power_of_c, qmax=2):
        """powers of c whose coefficients leak into c^power_of_c, with the factor rho0^(qM) (in the sampled variable)"""
        if self.sampled == 'c2':
            n = power_of_c // 2
            return [(2 * (n + q * self.M), self.rho0**(q * self.M)) for q in range(1, qmax + 1)]
        return [(power_of_c + q * self.M, self.rho0**(q * self.M)) for q in range(1, qmax + 1)]


def dft_coefficient(F, pts, n):
    """a_n from samples F(t_m) on t_m = rho e^{i theta_m}, equally spaced: (1/M) sum F t^-n.
    Exact for polynomials of degree < M (plus |n| < M); a_n picks up a_{n+qM} rho^{qM} otherwise."""
    M = len(F)
    return mp.fsum(F[m] * pts[m]**(-n) for m in range(M)) / M


def legendre_rule(n, a=0, b=1):
    """Gauss-Legendre nodes and weights on [a,b] at the current precision (Newton on P_n)"""
    xs, ws = [], []
    for i in range(1, n + 1):
        x = mp.cos(mp.pi * (i - mp.mpf(1) / 4) / (n + mp.mpf(1) / 2))
        for _ in range(100):
            p0, p1 = mp.mpf(1), x
            for kk in range(2, n + 1):
                p0, p1 = p1, ((2 * kk - 1) * x * p1 - (kk - 1) * p0) / kk
            dp = n * (x * p1 - p0) / (x**2 - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < mp.mpf(10)**(-mp.mp.dps + 3):
                break
        xs.append((a + b) / 2 + (b - a) / 2 * x)
        ws.append((b - a) / (1 - x**2) / dp**2)
    return xs, ws


def verdict(target, grids_values, floor, rel_inconclusive=mp.mpf('0.05')):
    """Pre-registered decision rule (fixed before any gravity value was compared with the prediction).
    grids_values: list of (name, value, angular_exact: bool, complete: bool).  floor: roundoff + aliasing bound.
    Returns (label, details).  Needs two complete, angular-exact grids; sigma = |difference|, raised to the floor."""
    ok = [(n, v) for n, v, ang, comp in grids_values if ang and comp]
    if len(ok) < 2:
        return 'insufficient convergence', 'fewer than two complete angular-exact grids (%d)' % len(ok)
    (n1, v1), (n2, v2) = ok[-2], ok[-1]
    sigma = max(abs(v1 - v2), floor)
    dev = v2 - target
    det = 'finest %s: deviation %s, sigma |%s-%s| = %s' % (n2, mp.nstr(dev, 6), n1, n2, mp.nstr(sigma, 4))
    if sigma > rel_inconclusive * abs(target):
        return 'insufficient convergence', det + ' (sigma above %s of the target)' % mp.nstr(rel_inconclusive, 2)
    if abs(dev) <= 2 * sigma:
        return 'agreement', det
    if abs(dev) > 3 * sigma:
        return 'tension', det
    return 'insufficient convergence', det + ' (between 2 and 3 sigma)'
