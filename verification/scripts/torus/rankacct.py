"""rankacct.py -- exact row and rank accounting for constraint rows on real couplings.

Python standard library only (fractions). All arithmetic is exact: rows over Q or over the Gaussian rationals Q(i).

The question it answers (the eight-point selection rules on tori, sec:W4-torus of the paper): a set of complex amplitude rows A (one row per state, one
column per real coupling) is imposed as A c = 0 on real couplings c. How many independent real conditions is that,
how many does it add to a baseline B, and how many of them constrain a target block of couplings when other blocks
(nuisance columns, e.g. lower classes) are free?

Definitions used throughout (rank always over Q, i.e. of real rows):
  realify(A)            = [Re A; Im A]                  the real conditions carried by complex rows
  rank_C(A)             = rank of A over Q(i)           <= number of rows
  rank_R(A)             = rank(realify(A))              rank_C(A) <= rank_R(A) <= 2 rank_C(A)
  increment(B, A)       = rank([B; A]) - rank(B)        new independent conditions
  overlap(B, A)         = rank(A) + rank(B) - rank([B; A]) = dim(rowspace A  intersect  rowspace B)
  projected(M, N)       = rank(M) - rank(M[:, N])       conditions on the non-N columns with the N columns free
  projected_increment   = projected([B; A], N) - projected(B, N)
"""
from fractions import Fraction as F


# ---------------------------------------------------------------- Gaussian rationals
class G:
    """a + b i with a, b rational"""
    __slots__ = ("re", "im")

    def __init__(self, re=0, im=0):
        self.re = F(re); self.im = F(im)

    def __add__(self, o): o = _g(o); return G(self.re + o.re, self.im + o.im)
    __radd__ = __add__
    def __sub__(self, o): o = _g(o); return G(self.re - o.re, self.im - o.im)
    def __rsub__(self, o): return _g(o) - self
    def __mul__(self, o): o = _g(o); return G(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    __rmul__ = __mul__
    def __neg__(self): return G(-self.re, -self.im)

    def __truediv__(self, o):
        o = _g(o); d = o.re * o.re + o.im * o.im
        if d == 0: raise ZeroDivisionError
        return self * G(o.re / d, -o.im / d)

    def conj(self): return G(self.re, -self.im)
    def __eq__(self, o): o = _g(o); return self.re == o.re and self.im == o.im
    def __bool__(self): return self.re != 0 or self.im != 0
    def __repr__(self): return f"({self.re}{'+' if self.im >= 0 else '-'}{abs(self.im)}i)"


def _g(x): return x if isinstance(x, G) else G(x, 0)


# ---------------------------------------------------------------- exact elimination
def _echelon(rows, zero, one_like):
    """row echelon form of a list of rows (copied); returns (rank, pivot columns, pivot rows used)"""
    M = [list(r) for r in rows]
    if not M: return 0, [], []
    ncol = len(M[0]); piv_cols = []; piv_rows = []
    order = list(range(len(M)))          # original row indices, permuted alongside M
    r = 0
    for c in range(ncol):
        p = next((i for i in range(r, len(M)) if M[i][c]), None)
        if p is None: continue
        M[r], M[p] = M[p], M[r]; order[r], order[p] = order[p], order[r]
        inv = one_like / M[r][c]
        M[r] = [x * inv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        piv_cols.append(c); piv_rows.append(order[r]); r += 1
        if r == len(M): break
    return r, piv_cols, piv_rows


def rank_Q(rows):
    """rank over Q of rational rows"""
    return _echelon([[F(x) for x in r] for r in rows], F(0), F(1))[0]


def rank_C(rows):
    """rank over Q(i) of Gaussian-rational rows"""
    return _echelon([[_g(x) for x in r] for r in rows], G(0), G(1))[0]


def realify(rows):
    """[Re A; Im A] interleaved: row 2j = Re of row j, row 2j+1 = Im of row j"""
    out = []
    for r in rows:
        r = [_g(x) for x in r]
        out.append([x.re for x in r]); out.append([x.im for x in r])
    return out


def rank_R(rows):
    """number of independent real conditions carried by complex rows on real unknowns"""
    return rank_Q(realify(rows))


def witnesses(base, new):
    """indices of the rows of `new` that raise the rank of `base` (greedy, in order): the pivot witnesses"""
    out = []; cur = [list(r) for r in base]; rk = rank_Q(cur)
    for j, r in enumerate(new):
        if rank_Q(cur + [r]) > rk:
            cur.append(r); rk += 1; out.append(j)
    return out


def increment(base, new):
    return rank_Q(list(base) + list(new)) - rank_Q(base)


def overlap(base, new):
    """dim of the intersection of the row spaces"""
    return rank_Q(new) + rank_Q(base) - rank_Q(list(base) + list(new))


def cols(rows, idx):
    return [[r[i] for i in idx] for r in rows]


def projected(rows, nuis):
    """conditions on the columns outside `nuis` when the `nuis` columns are free: rank(M) - rank(M[:, nuis])"""
    if not rows: return 0
    return rank_Q(rows) - rank_Q(cols(rows, nuis))


def projected_increment(base, new, nuis):
    return projected(list(base) + list(new), nuis) - projected(base, nuis)


def col_transform(rows, T):
    """rows -> rows T (a change of basis of the couplings c -> T^{-1} c leaves A c invariant)"""
    n = len(T)
    return [[sum((r[k] * T[k][j] for k in range(n)), F(0) if not isinstance(r[0], G) else G(0)) for j in range(len(T[0]))]
            for r in rows]


# ---------------------------------------------------------------- the window of the selection rule
def window(n, q):
    """(allowed by the congruence, allowed by the bound): q = 0 mod 4 and |q| <= 4(n-4) (eq:W4-window of the paper)"""
    return q % 4 == 0, abs(q) <= 4 * (n - 4)


CHARGE = {"tau": 4, "taubar": -4, "dbl": 2, "dblbar": -2}


def charge(content):
    """total charge of a state given as {species: multiplicity}"""
    return sum(CHARGE[s] * m for s, m in content.items())


# ---------------------------------------------------------------- the matching bound (assumptions in the reader guide)
def perfect_matchings(pts):
    """all perfect matchings of the list pts, as tuples of sorted pairs"""
    if not pts: yield (); return
    a = pts[0]
    for j in range(1, len(pts)):
        rest = pts[1:j] + pts[j+1:]
        for m in perfect_matchings(rest):
            yield ((a, pts[j]),) + m


def matching_orbits(mult):
    """number of orbits of the perfect matchings of sum(mult) legs under S_mult[0] x S_mult[1] x ... (legs of one
    species interchangeable). An orbit is fixed by the symmetric matrix of pair counts between species."""
    species = [s for s, m in enumerate(mult) for _ in range(m)]
    seen = set()
    for m in perfect_matchings(list(range(len(species)))):
        key = tuple(sorted(tuple(sorted((species[a], species[b]))) for a, b in m))
        seen.add(key)
    return len(seen)
