"""Exact arithmetic modulo a prime p < 2^21 for tensors in eleven dimensions.

Contractions are done pairwise with reduction after each step, so int64 never overflows:
values < p, a product < 2^42; each pairwise contraction asserts (terms)(p-1)^2 < 2^63.
Rank-four tensors are unpacked to dense 11^4 arrays (14641 entries, 117 kB) only as
temporaries inside an evaluation.
"""
import numpy as np, itertools
from fractions import Fraction

D = 11
P = I = None  # set by setprime


def setprime(p):
    global P, I
    P = p
    assert p % 4 == 1 and p < 2**21
    for x in range(2, p):
        if pow(x, (p - 1)//2, p) == p - 1:
            I = pow(x, (p - 1)//4, p)
            break
    assert I*I % p == p - 1


def fr(q):
    q = Fraction(q)
    return q.numerator % P*pow(q.denominator % P, P - 2, P) % P


def lift(x):
    """Smallest rational with numerator, denominator < sqrt(p/2) congruent to x, by lattice reduction."""
    x = int(x) % P
    a0, a1, b0, b1 = P, x, 0, 1
    while a1*a1*2 > P:
        q = a0//a1
        a0, a1, b0, b1 = a1, a0 - q*a1, b1, b0 - q*b1
    return Fraction(a1, b1) if b1 else None


def perm_sign(t):
    return (-1)**sum(1 for x, y in itertools.combinations(t, 2) if x > y)


def dense_form(comp, k):
    """comp: dict sorted k-tuple -> value; returns dense antisymmetric array (temporary)."""
    a = np.zeros((D,)*k, dtype=np.int64)
    for c, v in comp.items():
        for pm in itertools.permutations(range(k)):
            a[tuple(c[i] for i in pm)] = (perm_sign(pm)*v) % P
    return a


def contract(spec, tensors):
    """spec: list of index strings, one per tensor; all indices repeated twice, scalar result."""
    ops = []
    for s, t in zip(spec, tensors):  # take traces inside one tensor first
        keep = ''.join(c for c in dict.fromkeys(s) if s.count(c) == 1)
        if len(keep) < len(s):
            t = np.einsum(f'{s}->{keep}', t) % P
        ops.append((keep, t))
    while len(ops) > 1:
        best = None
        for i, j in itertools.combinations(range(len(ops)), 2):
            si, sj = ops[i][0], ops[j][0]
            if not set(si) & set(sj):
                continue
            rest = ''.join(c for k, (s, _) in enumerate(ops) if k not in (i, j) for c in s)
            out = ''.join(dict.fromkeys(c for c in si + sj if c in rest))
            summed = len(set(si) | set(sj)) - len(out)
            cost = (len(out), -summed)
            if best is None or cost < best[0]:
                best = (cost, i, j, out)
        if best is None:  # disconnected: multiply scalars of components
            i, j = 0, 1
            si, sj = ops[0][0], ops[1][0]
            out = si + sj
        else:
            _, i, j, out = best
        si, ti = ops[i]; sj, tj = ops[j]
        assert len(set(si) & set(sj)) <= 4
        dims = dict(zip(si, ti.shape)); dims.update(zip(sj, tj.shape))
        terms = 1
        for c in set(si + sj) - set(out): terms *= dims[c]
        assert terms*(P - 1)**2 < 2**63, 'overflow risk'
        r = np.einsum(f'{si},{sj}->{out}', ti, tj) % P
        ops = [o for k, o in enumerate(ops) if k not in (i, j)] + [(out, r)]
    s, t = ops[0]
    if s:
        t = np.einsum(f'{s}->', t) % P
    return int(t) % P


def parse(line):
    c, *f = line.split()
    return Fraction(c.replace('//', '/')), tuple(f)


def read(path):
    for line in open(path).read().splitlines():
        if line.strip() and not line.startswith('#'):
            yield parse(line)


def monomial(fields, table):
    """fields like 'R:abcd'; table maps letter -> dense tensor."""
    spec, ts = [], []
    for f in fields:
        t, s = f.split(':')
        spec.append(s); ts.append(table[t])
    return contract(spec, ts)


# ---------- linear algebra mod p ----------
def rref(M):
    M = np.array(M, dtype=np.int64) % P
    m, n = M.shape
    piv = []; r = 0
    for c in range(n):
        if r == m: break
        nz = np.nonzero(M[r:, c])[0]
        if not len(nz): continue
        k = r + nz[0]
        M[[r, k]] = M[[k, r]]
        M[r] = M[r]*pow(int(M[r, c]), P - 2, P) % P
        f = M[:, c].copy(); f[r] = 0
        M = (M - np.outer(f, M[r]) % P) % P
        piv.append(c); r += 1
    return M[:r], piv


def rank(M):
    return len(rref(M)[1])


def nullspace(M):
    M = np.array(M, dtype=np.int64)
    n = M.shape[1]
    R, piv = rref(M) if M.shape[0] else (np.zeros((0, n), np.int64), [])
    free = [c for c in range(n) if c not in piv]
    out = []
    for f in free:
        v = np.zeros(n, np.int64); v[f] = 1
        for i, c in enumerate(piv):
            v[c] = (-R[i, f]) % P
        out.append(v)
    return np.array(out, dtype=np.int64).reshape(len(out), n)


def solve(A, b):
    """Solve A x = b (unique); returns x or None if inconsistent."""
    A = np.array(A, np.int64) % P; b = np.array(b, np.int64).reshape(-1, 1) % P
    R, piv = rref(np.hstack([A, b]))
    if A.shape[1] in piv: return None
    assert len(piv) == A.shape[1], 'not unique'
    return [int(R[i, -1]) for i in range(len(piv))]
setprime(2097133)
