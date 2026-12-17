"""evaluate.py -- every operator of the action at one point, exactly modulo a prime p = 1 mod 4, p < 700000.

Tensors are given in an orthonormal frame with lower indices (Lorentzian).  They are Wick-rotated
mod p (a component with z time indices is multiplied by i^z, i^2 = -1 mod p), so that every metric
contraction becomes a plain sum.  An epsilon monomial then comes out multiplied by i (exactly one
epsilon index takes the value 0) and is corrected by i^-1.

Contractions are float64 BLAS products of residues: a product is < p^2 < 2^39 and at most 11^4
products are summed before reduction, so every partial sum is an integer below 2^53 (exact).
The epsilon factor is carried as one packed axis over the sorted sets of its remaining letters
(C(11, m) entries); a factor sharing k letters with it splits the packed set into k and m - k (gather with signs) and is
contracted (the factor antisymmetrized and packed in those k letters).  The contraction order of each monomial is the cheapest tree found by dynamic
programming over subsets, under a cap on the size of every intermediate.
"""
import itertools, math
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]                # the verification directory
ACTION = ROOT / 'input/action'    # derivation conventions, written by setup_action.py; checked before the first read
D = 11
KMAX = 11 ** 4                    # maximal number of products summed before a reduction
CAP = 2.5e7                       # maximal entries of an intermediate (float64: 200 MB)
CLASSES = ['t8t8R4', 'E', 'B32', 'B33', 'Lodd', 'G2R3', 'g231', 'g142', 'g053',
           'g240', 'g151', 'g062', 'g160', 'g071', 'g080']
SLOTS = {'R': 4, 'G': 4, 'D': 5, 'E': 11, 'C': 3}


def _action_input():
    """scripts/action_input.py, loaded by path (the checks of input/action/ before it is read)."""
    import importlib.util
    import sys as _sys
    name = 'verification_action_input'
    if name not in _sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / 'action_input.py')
        mod = importlib.util.module_from_spec(spec)
        _sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return _sys.modules[name]


def weights():
    _action_input().require_action()
    w = {}
    for line in (ACTION / 'weights.txt').read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        name, val = line.split()
        w[name] = Fraction(val)
    w['C_trR4'] = w.pop('C_trR^4')
    w['C_trR2sq'] = w.pop('C_(trR^2)^2')
    w['t8t8R4'] = w.pop('t8t8R^4')
    return w


def read(name):
    _action_input().require_action()
    out = []
    for line in (ACTION / (name + '.txt')).read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        c, *fs = line.split()
        out.append((Fraction(c.replace('//', '/')), tuple(fs)))
    return out


# ------------------------------------------------------------------ modular helpers
class Field:
    def __init__(self, p):
        assert p % 4 == 1 and p < 700000
        self.p = p
        for x in range(2, p):
            if pow(x, (p - 1) // 2, p) == p - 1:
                self.i = pow(x, (p - 1) // 4, p)
                break
        assert self.i * self.i % p == p - 1

    def fr(self, q):
        q = Fraction(q)
        return q.numerator % self.p * pow(q.denominator % self.p, self.p - 2, self.p) % self.p

    def tensor(self, T):
        """Fraction object array (orthonormal, lower) -> Wick-rotated float64 residues."""
        p = self.p
        out = np.zeros(T.shape, dtype=np.float64)
        for idx, v in np.ndenumerate(T):
            if v:
                z = sum(1 for k in idx if k == 0)
                out[idx] = self.fr(v) * pow(self.i, z, p) % p
        return out


def mm(A, B, p):
    """(m,k) x (k,n) mod p, exact in float64."""
    k = A.shape[1]
    if k <= KMAX:
        return np.mod(A @ B, p)
    out = np.zeros((A.shape[0], B.shape[1]))
    for s in range(0, k, KMAX):
        out = np.mod(out + np.mod(A[:, s:s + KMAX] @ B[s:s + KMAX], p), p)
    return out


def contract2(A, la, B, lb, p):
    """Contract the shared letters of two regular operands; output letters in order la-rest + lb-rest."""
    shared = [c for c in la if c in lb]
    ra = [c for c in la if c not in shared]
    rb = [c for c in lb if c not in shared]
    Ap = np.transpose(A, [la.index(c) for c in ra] + [la.index(c) for c in shared])
    Bp = np.transpose(B, [lb.index(c) for c in shared] + [lb.index(c) for c in rb])
    m = int(np.prod([Ap.shape[i] for i in range(len(ra))]))
    k = int(np.prod([Ap.shape[len(ra) + i] for i in range(len(shared))]))
    n = int(np.prod([Bp.shape[len(shared) + i] for i in range(len(rb))]))
    out = mm(np.ascontiguousarray(Ap).reshape(m, k), np.ascontiguousarray(Bp).reshape(k, n), p)
    return out.reshape([Ap.shape[i] for i in range(len(ra))] + [Bp.shape[len(shared) + i] for i in range(len(rb))]), ra + rb


# ------------------------------------------------------------------ packed epsilon axis
SUBSETS = {m: list(itertools.combinations(range(D), m)) for m in range(D + 1)}
SUBIDX = {m: {s: i for i, s in enumerate(SUBSETS[m])} for m in range(D + 1)}


def perm_sign(seq):
    s = 1
    seq = list(seq)
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


@lru_cache(None)
def split_map(m, pos):
    """Split a packed axis of m letters into the letters at positions pos (packed, values ascending in
    the order of the letters) and the rest (packed).  Returns (src, sgn) of shape (C(11,k), C(11,m-k))."""
    k = len(pos)
    rest = [j for j in range(m) if j not in pos]
    shape = (len(SUBSETS[k]), len(SUBSETS[m - k]))
    src = np.zeros(shape, dtype=np.int64)
    sgn = np.zeros(shape, dtype=np.float64)
    for a, sk in enumerate(SUBSETS[k]):
        for b, s in enumerate(SUBSETS[m - k]):
            if set(sk) & set(s):
                continue
            vals = [0] * m
            for q, v in zip(pos, sk):
                vals[q] = v
            for q, v in zip(rest, s):
                vals[q] = v
            src[a, b] = SUBIDX[m][tuple(sorted(vals))]
            sgn[a, b] = perm_sign(vals)
    return src, sgn


@lru_cache(None)
def pack_index(k):
    """For each permutation sigma of k: (sign, flat indices into 11^k of the tuples s_sigma, s sorted)."""
    out = []
    if k == 0:
        return [(1, np.zeros(1, dtype=np.int64))]
    subs = np.array(SUBSETS[k], dtype=np.int64).reshape(-1, k)
    for sg in itertools.permutations(range(k)):
        cols = subs[:, list(sg)]
        flat = np.zeros(len(subs), dtype=np.int64)
        for j in range(k):
            flat = flat * D + cols[:, j]
        out.append((perm_sign(sg), flat))
    return out


def pack(B, lb, K, p):
    """Antisymmetrize the operand B in its letters K (in that order) and pack them into one axis.
    Returns (array with the packed axis first, remaining letters)."""
    k = len(K)
    rest = [c for c in lb if c not in K]
    Bp = np.transpose(B, [lb.index(c) for c in K] + [lb.index(c) for c in rest])
    sh = Bp.shape[k:]
    Bf = Bp.reshape((D ** k,) + sh)
    out = np.zeros((len(SUBSETS[k]),) + sh)
    for sg, flat in pack_index(k):
        out = out + sg * Bf[flat]
    return np.mod(out, p), rest


# ------------------------------------------------------------------ contraction plans
def prepare(fields):
    """Split a monomial into operands (type, letters) and pre-traces; returns list of (type, letters)."""
    ops = []
    for f in fields:
        t, s = f.split(':')
        ops.append((t, s))
    return ops


def plan(ops, sliced=()):
    """Cheapest contraction tree by dynamic programming over subsets (epsilon = packed operand),
    with the letters in `sliced` fixed (summed outside).  Returns None if no tree fits under CAP."""
    n = len(ops)
    eps = [i for i, (t, _) in enumerate(ops) if t == 'E']
    assert len(eps) <= 1
    e = eps[0] if eps else None
    letters = []
    for t, s in ops:
        letters.append([c for c in s if s.count(c) == 1 and c not in sliced])
    ends = {}
    for i, ls in enumerate(letters):
        for c in ls:
            ends.setdefault(c, []).append(i)
    for c, v in ends.items():
        assert len(v) == 2, (c, ops)
    full = (1 << n) - 1

    def legs(mask):
        return [c for c, (i, j) in ends.items() if ((mask >> i) & 1) != ((mask >> j) & 1)]

    def has_e(mask):
        return e is not None and (mask >> e) & 1

    def size(mask):
        L = legs(mask)
        if has_e(mask):
            pk = [c for c in L if c in letters[e]]
            return math.comb(D, len(pk)) * D ** (len(L) - len(pk))
        return D ** len(L)

    best = {1 << i: (0.0, size(1 << i), None) for i in range(n)}
    for mask in range(1, full + 1):
        if mask in best:
            continue
        cand = None
        sub = (mask - 1) & mask
        while sub:
            other = mask ^ sub
            if sub < other and not (has_e(sub) and has_e(other)):
                a, b = (sub, other) if not has_e(other) else (other, sub)   # a may hold epsilon
                ca, cb = best.get(a), best.get(b)
                if ca and cb:
                    La, Lb = legs(a), legs(b)
                    if has_e(a):
                        pk = [c for c in La if c in letters[e]]
                        rg = [c for c in La if c not in pk]
                        k = len([c for c in pk if c in Lb])
                        unpacked = math.comb(D, k) * math.comb(D, len(pk) - k) * D ** len(rg)
                        packedb = math.comb(D, k) * D ** (len(Lb) - k)
                        inv = set(rg) | set(Lb)
                        flops = math.comb(D, len(pk) - k) * math.comb(D, k) * D ** (len(inv) - k) + unpacked
                        flops += math.factorial(k) * packedb
                        peak = max(unpacked, packedb, size(mask))
                    else:
                        inv = set(La) | set(Lb)
                        flops = D ** len(inv)
                        peak = size(mask)
                    if peak <= CAP:
                        cost = ca[0] + cb[0] + flops
                        mx = max(ca[1], cb[1], peak)
                        if cand is None or cost < cand[0]:
                            cand = (cost, mx, (a, b))
            sub = (sub - 1) & mask
        if cand:
            best[mask] = cand
    if full not in best:
        return None
    return best, letters, e


def make_plan(ops):
    """A plan, slicing one or two non-epsilon letters if no tree fits under the cap."""
    P = plan(ops)
    if P:
        return (), P
    eps = set(next((s for t, s in ops if t == 'E'), ''))
    cand = sorted({c for t, s in ops if t != 'E' for c in s if c not in eps and s.count(c) == 1})
    for depth in (1, 2):
        best = None
        for sl in itertools.combinations(cand, depth):
            P = plan(ops, sl)
            if P and (best is None or P[0][(1 << len(ops)) - 1][0] < best[1][0][(1 << len(ops)) - 1][0]):
                best = (sl, P)
        if best:
            return best
    raise AssertionError(('no plan under the cap', ops))


def run(ops, tensors, F):
    """Value of one monomial mod p (epsilon monomials corrected by i^-1)."""
    key = tuple(ops)
    if key not in PLANS:
        PLANS[key] = make_plan(ops)
    sliced, (best, letters, e) = PLANS[key]
    p = F.p
    n = len(ops)

    def leaf(i, fix):
        t, s = ops[i]
        if t == 'E':
            return ('E', list(letters[i]), np.ones(1))
        A = tensors[t]
        if fix:
            idx = tuple(fix[c] if c in fix else slice(None) for c in s)
            A = A[idx]
            s = ''.join(c for c in s if c not in fix)
        if len(letters[i]) < len(s):            # internal trace
            keep = ''.join(letters[i])
            A = np.mod(np.einsum(s + '->' + keep, A), p)
        return ('T', list(letters[i]), A)

    def ev(mask, fix):
        if mask & (mask - 1) == 0:
            return leaf(mask.bit_length() - 1, fix)
        a, b = best[mask][2]
        A, B = ev(a, fix), ev(b, fix)
        if A[0] == 'T' and B[0] == 'E':
            A, B = B, A
        if A[0] == 'E':
            # A: packed letters pk (axis 0) + regular letters A[3]
            pk, arr = A[1], A[2]
            rg = A[3] if len(A) > 3 else []
            lb = B[1]
            pos = tuple(j for j, c in enumerate(pk) if c in lb)
            K = [pk[j] for j in pos]
            pk2 = [c for c in pk if c not in K]
            src, sgn = split_map(len(pk), pos)
            U = arr[src]                                   # (C(11,k), C(11,m-k)) + rest
            U = np.mod(U * sgn.reshape(sgn.shape + (1,) * (U.ndim - 2)), p)
            Bk, lbr = pack(B[2], lb, K, p)
            lu = ['%'] + ['#'] + rg
            out, lo = contract2(U, lu, Bk, ['%'] + lbr, p)
            j = lo.index('#')
            out = np.moveaxis(out, j, 0)
            lo = lo[:j] + lo[j + 1:]
            return ('E', pk2, out, lo)
        out, lo = contract2(A[2], A[1], B[2], B[1], p)
        return ('T', lo, out)

    tot = 0
    for vals in itertools.product(range(D), repeat=len(sliced)):
        r = ev((1 << n) - 1, dict(zip(sliced, vals)))
        if r[0] == 'E':
            assert r[1] == [] and r[3] == [] and r[2].shape == (1,)
            val = int(r[2][0]) % p
            val = val * pow(F.i, p - 2, p) % p
        else:
            assert r[1] == []
            val = int(r[2]) % p
        tot = (tot + val) % p
    return tot


PLANS = {}


def evaluate(R, G, DG, F, classes=CLASSES, terms=None):
    """Per-class values (unit weight, i.e. as in the files) mod p of the scalar at the point."""
    tensors = {'R': F.tensor(R), 'G': F.tensor(G), 'D': F.tensor(DG)}
    out = {}
    for name in classes:
        tot = 0
        for c, fs in (terms[name] if terms else read(name)):
            tot = (tot + F.fr(c) * run(prepare(fs), tensors, F)) % F.p
        out[name] = tot
    return out


def total(vals, F, w=None):
    w = w or weights()
    return sum(F.fr(w[k]) * v for k, v in vals.items()) % F.p
