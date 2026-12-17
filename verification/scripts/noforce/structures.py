"""structures.py -- invariant densities and currents of harmonic functions on flat R^n, exactly modulo a prime.

On a brane ansatz with harmonic functions H_1..H_m every eight-derivative scalar density sqrt(g) L_8 is
    sum_s c_s  prod_k H_k^(-1-n_k(s))  s(dH, ddH, ...),
where s is an O(n) invariant polynomial in the jets of total derivative order 8 and n_k(s) is the number of factors
of s built from H_k (scaling weight -1 in every H_k).  The prefactor is implicit here: a density or a
current is a polynomial in the jets, and the total derivative acts as
    D_i  =  (derivative of the jets)  +  sum_k (-1 - n_k) d_i H_k    (derivative of the prefactor).
It is evaluated with dual numbers: along direction i the jets carry their next-order jet as derivative and
H_k = 1 + eps d_iH_k.

Letters: vectors 'u','v','w' (first derivatives of H_1, H_2, H_3), matrices 'A','B','C' (second derivatives),
third-order jets 'T1','T2' are only needed as derivatives of 'A','B'.  An invariant is a product of atoms
    ('c', x, word, y) = x . W . y ,   ('t', word) = tr W   (words over the matrix letters).
"""
import itertools, random
from pathlib import Path

P = 2147483647            # 2^31 - 1

VEC = {'u': 0, 'v': 1, 'w': 2}
MAT = {'A': 0, 'B': 1, 'C': 2}
ORDER = {'u': 1, 'v': 1, 'w': 1, 'A': 2, 'B': 2, 'C': 2}
FUN = {'u': 0, 'A': 0, 'v': 1, 'B': 1, 'w': 2, 'C': 2}


# ------------------------------------------------------------------ atoms and their canonical forms
def canon_chain(x, w, y):
    a, b = (x, w, y), (y, w[::-1], x)
    return ('c',) + min(a, b)


def canon_trace(w):
    rots = [w[i:] + w[:i] for i in range(len(w))]
    rots += [r[::-1] for r in rots]
    return ('t', min(rots))


def atom_order(a):
    if a[0] == 'c':
        return 2 + 2 * len(a[2])
    return 2 * len(a[1])


def atom_letters(a):
    if a[0] == 'c':
        return a[1] + a[2] + a[3]
    return a[1]


def atoms(order, vecs, mats):
    """All canonical atoms of the given derivative order."""
    out = set()
    if order % 2:
        return []
    k = (order - 2) // 2                     # chain: word length
    if k >= 0:
        for w in itertools.product(mats, repeat=k):
            for x in vecs:
                for y in vecs:
                    out.add(canon_chain(x, ''.join(w), y))
    k = order // 2
    if k >= 2:
        for w in itertools.product(mats, repeat=k):
            out.add(canon_trace(''.join(w)))
    return sorted(out)


def scalars(order, vecs, mats, max_mats=None):
    """Monomials (sorted tuples of atoms) of total derivative order `order`."""
    pool = []
    for o in range(2, order + 1, 2):
        pool += atoms(o, vecs, mats)
    out = []

    def rec(start, rem, cur):
        if rem == 0:
            out.append(tuple(cur))
            return
        for i in range(start, len(pool)):
            o = atom_order(pool[i])
            if o <= rem:
                rec(i, rem - o, cur + [pool[i]])
    rec(0, order, [])
    if max_mats is not None:
        out = [m for m in out if sum(c in mats for a in m for c in atom_letters(a)) <= max_mats]
    return out


def counts(mono, nfun):
    n = [0] * nfun
    for a in mono:
        for c in atom_letters(a):
            n[FUN[c]] += 1
    return n


def name(mono):
    parts = []
    for a in mono:
        parts.append(a[1] + a[2] + a[3] if a[0] == 'c' else 'tr' + a[1])
    return '.'.join(parts)


# ------------------------------------------------------------------ dual numbers modulo P
class Dual:
    __slots__ = ('a', 'b')

    def __init__(self, a, b=0):
        self.a, self.b = a % P, b % P

    def __add__(self, o):
        if isinstance(o, Dual):
            return Dual(self.a + o.a, self.b + o.b)
        return Dual(self.a + o, self.b)
    __radd__ = __add__

    def __mul__(self, o):
        if isinstance(o, Dual):
            return Dual(self.a * o.a, self.a * o.b + self.b * o.a)
        return Dual(self.a * o, self.b * o)
    __rmul__ = __mul__


def dot(x, y):
    s = 0
    for a, b in zip(x, y):
        s = s + a * b
    return s


def matvec(M, x):
    return [dot(row, x) for row in M]


def matmul(M, N):
    n = len(M)
    return [[dot(M[i], [N[k][j] for k in range(n)]) for j in range(n)] for i in range(n)]


# ------------------------------------------------------------------ evaluation of invariants on jet data
def eval_atom(a, J):
    if a[0] == 'c':
        x = J[a[1]]
        for L in reversed(a[2]):
            x = matvec(J[L], x)
        return dot(J[a[3]], x)
    W = J[a[1][0]]
    for L in a[1][1:]:
        W = matmul(W, J[L])
    s = 0
    for i in range(len(W)):
        s = s + W[i][i]
    return s


def eval_mono(mono, J, cache=None):
    v = 1
    for a in mono:
        if cache is not None:
            if a not in cache:
                cache[a] = eval_atom(a, J)
            x = cache[a]
        else:
            x = eval_atom(a, J)
        v = v * x
    return v


def eval_vec(word, x, J):
    """(W x)_i as a list."""
    y = J[x]
    for L in reversed(word):
        y = matvec(J[L], y)
    return y


# ------------------------------------------------------------------ random harmonic jets modulo P
def rnd():
    return random.randrange(P)


def traceless2(n):
    M = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            M[i][j] = M[j][i] = rnd()
    t = sum(M[i][i] for i in range(n)) * pow(n, P - 2, P) % P
    for i in range(n):
        M[i][i] = (M[i][i] - t) % P
    return M


def traceless3(n):
    T = {}
    for idx in itertools.combinations_with_replacement(range(n), 3):
        T[idx] = rnd()
    full = [[[T[tuple(sorted((i, j, k)))] for k in range(n)] for j in range(n)] for i in range(n)]
    tr = [sum(full[i][i][k] for i in range(n)) % P for k in range(n)]
    c = pow(n + 2, P - 2, P)
    for i, j, k in itertools.product(range(n), repeat=3):
        full[i][j][k] = (full[i][j][k] - c * ((i == j) * tr[k] + (i == k) * tr[j] + (j == k) * tr[i])) % P
    return full


class Point:
    """Harmonic jets of m functions on R^n at a point, H_k = 1 there: first, second and third derivatives."""

    def __init__(self, n, m, seed):
        random.seed(seed)
        self.n, self.m = n, m
        self.u = [[rnd() for _ in range(n)] for _ in range(m)]
        self.A = [traceless2(n) for _ in range(m)]
        self.T = [traceless3(n) for _ in range(m)]
        vl, ml = 'uvw'[:m], 'ABC'[:m]
        self.J = {}
        for k in range(m):
            self.J[vl[k]] = self.u[k]
            self.J[ml[k]] = self.A[k]

    def dual(self, i):
        """Jets as dual numbers along direction i, and the H_k."""
        n, m = self.n, self.m
        J = {}
        vl, ml = 'uvw'[:m], 'ABC'[:m]
        for k in range(m):
            J[vl[k]] = [Dual(self.u[k][j], self.A[k][i][j]) for j in range(n)]
            J[ml[k]] = [[Dual(self.A[k][j][l], self.T[k][i][j][l]) for l in range(n)] for j in range(n)]
        H = [Dual(1, self.u[k][i]) for k in range(m)]
        return J, H


def powdual(h, e):
    """(1 + eps b)^e = 1 + eps e b for an integer e."""
    return Dual(1, e * h.b)


def divergence(vec, pt):
    """D_i V^i at the point, V^i = prod_k H_k^(-1-n_k) (W x)_i s; vec = (word, x, scalar monomial)."""
    word, x, mono = vec
    letters = word + x + ''.join(atom_letters(a) for a in mono)
    nk = [0] * pt.m
    for c in letters:
        nk[FUN[c]] += 1
    tot = 0
    for i in range(pt.n):
        J, H = pt.dual(i)
        val = eval_vec(word, x, J)[i] * eval_mono(mono, J)
        for k in range(pt.m):
            val = val * powdual(H[k], -1 - nk[k])
        tot = (tot + val.b) % P
    return tot


def vectors(order, vecs, mats, max_mats=None):
    """Currents (W x)_i s of total derivative order `order` (= 7 for eight-derivative densities)."""
    out = []
    for k in range(0, (order - 1) // 2 + 1):
        for w in itertools.product(mats, repeat=k):
            for x in vecs:
                for mono in scalars(order - 1 - 2 * k, vecs, mats):
                    nm = k + sum(c in mats for a in mono for c in atom_letters(a))
                    if max_mats is None or nm <= max_mats:
                        out.append((''.join(w), x, mono))
    return out


# ------------------------------------------------------------------ the 51 structures of L_(1,6,0) + L_(0,8,0) on M2 _|_ M2
def m2m2_structures():
    """Invariants of order 8 in u, v, A, B with at most one Hessian (all that G^6 R and G^8 can produce)."""
    return scalars(8, 'uv', 'AB', max_mats=1)


# ------------------------------------------------------------------ linear algebra modulo P (numpy int64)
def rank_mod(rows, p=None):
    import numpy as np
    p = p or P
    M = np.array(rows, dtype=np.int64) % p
    r = 0
    nr, nc = M.shape
    for c in range(nc):
        piv = None
        for i in range(r, nr):
            if M[i, c]:
                piv = i
                break
        if piv is None:
            continue
        M[[r, piv]] = M[[piv, r]]
        inv = pow(int(M[r, c]), p - 2, p)
        M[r] = (M[r] * inv) % p
        f = M[:, c].copy()
        f[r] = 0
        nzr = np.nonzero(f)[0]
        if len(nzr):
            M[nzr] = (M[nzr] - (f[nzr, None] * M[r][None, :]) % p) % p
        r += 1
        if r == nr:
            break
    return r, M[:r]


def nullspace_mod(rows, p=None):
    """Basis of {x : rows . x = 0} modulo p (rows: list of lists)."""
    import numpy as np
    p = p or P
    r, R = rank_mod(rows, p)
    nc = len(rows[0])
    pivots = []
    for i in range(r):
        pivots.append(int(np.nonzero(R[i])[0][0]))
    free = [c for c in range(nc) if c not in pivots]
    basis = []
    for f in free:
        x = [0] * nc
        x[f] = 1
        for i, pc in enumerate(pivots):
            x[pc] = int(-R[i, f]) % p
        basis.append(x)
    return basis


ATOMS9 = [canon_chain(x, w, y) for (x, w, y) in
          [('u', '', 'u'), ('u', '', 'v'), ('v', '', 'v'), ('u', 'A', 'u'), ('u', 'A', 'v'), ('v', 'A', 'v'),
           ('u', 'B', 'u'), ('u', 'B', 'v'), ('v', 'B', 'v')]]


def export_m2m2(path):
    """Write the 51 structures as exponent vectors over ATOMS9 with their counts (n1, n2) (input of integrate.jl)."""
    lines = ['# index n1 n2 exponents of uu uv vv uAu uAv vAv uBu uBv vBv ; name  (structures.m2m2_structures)']
    for k, m in enumerate(m2m2_structures()):
        e = [sum(1 for a in m if a == at) for at in ATOMS9]
        assert sum(e) == len(m)
        n1, n2 = counts(m, 2)
        lines.append(' '.join(map(str, [k + 1, n1, n2] + e)) + ' ' + name(m))
    Path(path).write_text('\n'.join(lines) + '\n')
