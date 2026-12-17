"""common.py -- shared pieces of scripts/fourd/mixed/: density types, bases of contractions, stored logs.

Field counting: W counts one field, F and T = nabla F one each; (a, k) = (number of W, number of
F or T); derivative weight w = 2a + #F + 2#T <= 8.  A density type is a multiset of factors from {W, F, T}; T occurs an
even number of times (a metric or single-epsilon contraction needs an even number of three-index factors).

Bases of contractions are spanned by random contraction patterns (metric only: parity even; with one epsilon: parity
odd) until the rank on random generic points mod p saturates.  The patterns are deterministic for a given seed, so a
basis can be rebuilt and evaluated on any data (W, F, T) mod p.
"""
import random, sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import fourfield as ff                                   # noqa: E402
from fourfield import rank_p                             # noqa: E402
from geometry import weyl_basis_4d, maxwell_jet_basis    # noqa: E402

LOGS = ROOT / 'data/R5/points'     # stored evaluations of points.py; not distributed with this package (see the guide)
C00 = 31104
PRIMES = (699817, 699953, 699961)                        # primes common to the fs, f4 and s7 logs

# every density type through weight 8, grouped by (a, k); the weight of each
TYPES = {
    (0, 2): ['FF', 'TT'], (2, 0): ['WW'], (1, 2): ['WFF', 'WTT'], (3, 0): ['WWW'],
    (0, 4): ['FFFF', 'FFTT', 'TTTT'], (2, 2): ['WWFF', 'WWTT'], (4, 0): ['WWWW'],
    (1, 4): ['WFFFF', 'WFFTT'], (3, 2): ['WWWFF'], (0, 6): ['FFFFFF', 'FFFFTT'],
    (2, 4): ['WWFFFF'], (1, 6): ['WFFFFFF'], (0, 8): ['FFFFFFFF'],
}
WT = {'W': 2, 'F': 1, 'T': 2}


def weight(t):
    return sum(WT[c] for c in t)


def sector(t):
    a = t.count('W')
    return (a, len(t) - a)


def modq(x, p):
    x = Fraction(x)
    return x.numerator % p * pow(x.denominator % p, p - 2, p) % p


def to_mod(X, p):
    return np.vectorize(lambda z: modq(z, p), otypes=[object])(X).astype(np.int64)


EPS = None


def eps_lower(p):
    """eps_{abcd} with eps_{0123} = +1 (geometry.eps4), as int64 mod p."""
    from geometry import eps4
    return to_mod(eps4(), p)


# ---------------------------------------------------------------- random generic data
class Gen:
    def __init__(self, p, seed=5):
        self.p = p
        self.rng = random.Random(seed)
        self.WB = [to_mod(w, p) for w in weyl_basis_4d()]
        self.TB = [to_mod(t, p) for t in maxwell_jet_basis()]

    def point(self):
        r, p = self.rng, self.p
        W = sum(r.randint(-50, 50) * b for b in self.WB) % p
        T = sum(r.randint(-50, 50) * b for b in self.TB) % p
        F = np.zeros((4, 4), dtype=np.int64)
        for a, b in ff.PAIRS:
            v = r.randint(-50, 50)
            F[a, b], F[b, a] = v % p, (-v) % p
        return {'W': W, 'F': F, 'T': T}


def random_pattern(names, nfree, rng, neps=0):
    """A random complete pairing of the slots of names (+ nfree free slots, + 4 slots of an epsilon if neps),
    no pair inside one factor.  Returns (pairs, free) or None."""
    owner = []
    for t, n in enumerate(names):
        owner += [t] * ff.RANK[n]
    if neps:
        owner += [len(names)] * 4
    N = len(owner)
    for _ in range(200):
        slots = list(range(N))
        rng.shuffle(slots)
        free = slots[:nfree]
        rest = slots[nfree:]
        pairs, ok = [], True
        while rest:
            a = rest.pop()
            cand = [b for b in rest if owner[b] != owner[a]]
            if not cand:
                ok = False
                break
            b = rng.choice(cand)
            rest.remove(b)
            pairs.append((a, b))
        if ok:
            return pairs, free
    return None


def evaluate_pattern(names, pairs, data, p, eps=None):
    ts = [data[n] for n in names] + ([eps] if eps is not None else [])
    return ff.contract(ts, pairs, p)


def build_basis(t, p, npts=None, seed=11, odd=False, stall=200, maxtry=4000):
    """Spanning contraction patterns of type t (string such as 'WFFTT'); parity odd if odd (one epsilon)."""
    names = list(t)
    gen = Gen(p, seed=seed)
    rng = random.Random(seed + 1)
    npts = npts or 60
    pts = [gen.point() for _ in range(npts)]
    eps = eps_lower(p) if odd else None
    rows, pats, r, last = [], [], 0, 0
    for k in range(maxtry):
        pr = random_pattern(names, 0, rng, neps=1 if odd else 0)
        if pr is None:
            continue
        row = [evaluate_pattern(names, pr[0], d, p, eps) for d in pts]
        M = np.array(rows + [row], dtype=np.int64) % p
        if rank_p(M, p) > r:
            rows.append(row)
            pats.append(pr[0])
            r += 1
            last = k
            if r == npts:
                raise RuntimeError('basis of %s not saturated with %d points' % (t, npts))
        elif k - last > stall:
            break
    return pats


# ---------------------------------------------------------------- stored logs
def parse_vals(files):
    """VAL lines -> {(set, k, lam, mu, p): {class: value}}; also the CS lines {(set, k, lam, mu): [...]}."""
    vals = defaultdict(dict)
    css = {}
    for f in files:
        for line in open(f):
            w = line.split()
            if not w:
                continue
            if w[0] == 'VAL':
                vals[(w[1], int(w[2]), Fraction(w[3]), Fraction(w[4]), int(w[5]))][w[6]] = int(w[7])
            elif w[0] == 'CS':
                css[(w[1], int(w[2]), Fraction(w[3]), Fraction(w[4]))] = [Fraction(x) for x in w[5:]]
    return vals, css


def totals(vals, override=None):
    import evaluate as ev
    wts = ev.weights()
    for cl, fac in (override or {}).items():
        wts[cl] = wts[cl] * Fraction(fac)
    out = {}
    for key, d in vals.items():
        if len(d) != len(ev.CLASSES):
            continue
        p = key[4]
        out[key] = sum(modq(wts[c], p) * d[c] for c in ev.CLASSES) % p
    return out


def config_data(k, p, setname='fs'):
    """Base data (W, F, T) of configuration k of points.py (sets fs and s7 share it) at unit scale, mod p."""
    import points as pts
    from geometry import bochner_basis
    W, F, T, _ = pts.config(setname, k, 1, 1, (weyl_basis_4d(), maxwell_jet_basis(), bochner_basis()))
    return {'W': to_mod(W, p), 'F': to_mod(F, p), 'T': to_mod(T, p)}
