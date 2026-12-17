"""fourfield.py -- the four-photon sector (W = 0) on AdS4 (L = 1), modulo total derivatives, exact mod p.

Jets of a linear Maxwell field on AdS4 at a point (Riemann normal coordinates, R0_abcd = -(g_ac g_bd - g_ad g_bc)):
    J0 = F_ab, J1 = T_xab, J2 = U_xyab, J3, J4  (J_k = nabla_x1 .. nabla_xk F_ab),
each the particular solution of the commutator conditions (linear in J_{k-2}) plus a free part (Bianchi and
Maxwell in the last derivative, symmetric under commutation). The free parts have dimension 2(k+3)(k+1).
The Weyl tensor and the Ricci part F.F of the curvature are dropped: they add fields, beyond four.

Four-field currents (one free index, contractions with the metric only: parity even), of degree 5 and 7
under F -> l F, J_k -> l^(k+1) J_k:   F F F T,  F T T T,  F F T U,  F F F J3.
Combinations whose divergence does not depend on the free parts of U, J3, J4 give the total derivatives among
the densities of (F, T): F^4, F^2 T^2, T^4 (all metric contractions).

Usage: python3 fourfield.py [--points N] [--prime p]
"""
import argparse
import itertools
import random
import numpy as np

ETAI = [-1, 1, 1, 1]
RANK = {'F': 2, 'T': 3, 'U': 4, 'J3': 5, 'J4': 6, 'W': 4, 'V': 5, 'Z': 6}
DERIV = {'F': 'T', 'T': 'U', 'U': 'J3', 'J3': 'J4', 'W': 'V', 'V': 'Z'}
SYMGEN = {'F': [(1, 0)], 'T': [(0, 2, 1)], 'U': [(0, 1, 3, 2)], 'J3': [(0, 1, 2, 4, 3)], 'J4': [(0, 1, 2, 3, 5, 4)]}
PAIRS = list(itertools.combinations(range(4), 2))


# ---------------------------------------------------------------- linear algebra mod p (numpy int64)
def rref(A, p):
    """Reduced row echelon form of A mod p (int64, entries < 2^20); returns (R, pivots)."""
    A = A.copy() % p
    m, n = A.shape
    piv = []
    r = 0
    for c in range(n):
        if r == m:
            break
        nz = np.nonzero(A[r:, c])[0]
        if len(nz) == 0:
            continue
        k = r + nz[0]
        if k != r:
            A[[r, k]] = A[[k, r]]
        A[r] = A[r] * pow(int(A[r, c]), p - 2, p) % p
        col = A[:, c].copy()
        col[r] = 0
        rows = np.nonzero(col)[0]
        if len(rows):
            A[rows] = (A[rows] - np.outer(col[rows], A[r]) % p) % p
        piv.append(c)
        r += 1
    return A[:r], piv


def nullspace_p(A, p):
    """Basis (rows) of {x : A x = 0} mod p."""
    m, n = A.shape
    R, piv = rref(A, p)
    free = [c for c in range(n) if c not in piv]
    N = np.zeros((len(free), n), dtype=np.int64)
    for i, f in enumerate(free):
        N[i, f] = 1
        for j, c in enumerate(piv):
            N[i, c] = (-R[j, f]) % p
    return N


def solve_p(A, B, p):
    """Particular solutions X of A X = B (columns of B) mod p; asserts consistency."""
    m, n = A.shape
    R, piv = rref(np.hstack([A, B]), p)
    assert all(c < n for c in piv), 'inconsistent system'
    X = np.zeros((n, B.shape[1]), dtype=np.int64)
    for j, c in enumerate(piv):
        X[c] = R[j, n:]
    return X


def rank_p(A, p):
    return len(rref(A, p)[1])


# ---------------------------------------------------------------- jets
def comm_R0(X, nlead, p):
    """[nabla_a, nabla_b] on the trailing axes of X (leading nlead axes are spectators):
    -sum_slots R0^e_{c a b} X_{..e..}; output axes lead + (a, b) + trailing."""
    g = np.diag(ETAI)
    # R0^e_{cab} = -(delta^e_a g_cb - delta^e_b g_ca)
    Ru = np.zeros((4, 4, 4, 4), dtype=np.int64)
    for e, c, a, b in itertools.product(range(4), repeat=4):
        Ru[e, c, a, b] = -((e == a) * g[c, b] - (e == b) * g[c, a])
    nt = X.ndim - nlead
    L = 'ijklmnopqrstuvw'
    lead = L[:nlead]
    tr = 'CDEFGHIJ'[:nt]
    out = np.zeros(X.shape[:nlead] + (4, 4) + X.shape[nlead:], dtype=np.int64)
    for s in range(nt):
        src = tr[:s] + 'z' + tr[s + 1:]
        out = out - np.einsum('z%sAB,%s%s->%sAB%s' % (tr[s], lead, src, lead, tr), Ru, X)
    return out % p


class Jets:
    """On-shell jets as linear functions of theta = (F, free_1, ..., free_kmax): J_k = G[k] theta."""

    def __init__(self, p, kmax=4, seed=1):
        self.p = p
        self.kmax = kmax
        self.rng = random.Random(seed)
        self.N = {}
        dims = [6] + [2 * (k + 3) * (k + 1) for k in range(1, kmax + 1)]
        self.off = [sum(dims[:k]) for k in range(kmax + 1)]
        self.dim = sum(dims)
        self.G = {0: np.zeros((6, self.dim), dtype=np.int64)}
        self.G[0][:, :6] = np.eye(6, dtype=np.int64)
        for k in range(1, kmax + 1):
            self._order(k)

    def nvar(self, k):
        return 4 ** k * 6

    def var(self, k, xs, a, b):
        """Column of the component (xs, a, b) and its sign; None if a == b."""
        if a == b:
            return None
        xi = 0
        for x in xs:
            xi = xi * 4 + x
        if a < b:
            return xi * 6 + PAIRS.index((a, b)), 1
        return xi * 6 + PAIRS.index((b, a)), -1

    def to_tensor(self, k, vec):
        J = np.zeros((4,) * k + (4, 4), dtype=np.int64)
        for xs in itertools.product(range(4), repeat=k):
            for (a, b) in PAIRS:
                c, s = self.var(k, xs, a, b)
                J[xs + (a, b)] = vec[c]
                J[xs + (b, a)] = -vec[c]
        return J % self.p

    def to_vec(self, k, J):
        v = np.zeros(self.nvar(k), dtype=np.int64)
        for xs in itertools.product(range(4), repeat=k):
            for (a, b) in PAIRS:
                v[self.var(k, xs, a, b)[0]] = J[xs + (a, b)]
        return v % self.p

    def _order(self, k):
        p = self.p
        n = self.nvar(k)
        rows, rhs_spec = [], []

        def add(row, terms):
            for (xs, a, b), cf in terms:
                v = self.var(k, xs, a, b)
                if v is not None:
                    row[v[0]] += cf * v[1]
        for pre in itertools.product(range(4), repeat=k - 1):
            for (x, a, b) in itertools.combinations(range(4), 3):          # Bianchi in the last derivative
                row = np.zeros(n, dtype=np.int64)
                add(row, [((pre + (x,), a, b), 1), ((pre + (a,), b, x), 1), ((pre + (b,), x, a), 1)])
                rows.append(row)
                rhs_spec.append(None)
            for b in range(4):                                             # Maxwell in the last derivative
                row = np.zeros(n, dtype=np.int64)
                add(row, [((pre + (r,), r, b), ETAI[r]) for r in range(4)])
                rows.append(row)
                rhs_spec.append(None)
        for i in range(k - 1):                                             # commutator of positions i, i+1
            for pre in itertools.product(range(4), repeat=i):
                for post in itertools.product(range(4), repeat=k - 2 - i):
                    for (x, y) in PAIRS:
                        for (a, b) in PAIRS:
                            row = np.zeros(n, dtype=np.int64)
                            add(row, [((pre + (x, y) + post, a, b), 1), ((pre + (y, x) + post, a, b), -1)])
                            rows.append(row)
                            rhs_spec.append((i, pre, x, y, post, a, b))
        A = np.array(rows, dtype=np.int64) % p
        self.N[k] = nullspace_p(A, p)
        assert len(self.N[k]) == 2 * (k + 3) * (k + 1), ('free jets', k, len(self.N[k]))
        Gk = np.zeros((n, self.dim), dtype=np.int64)
        Gk[:, self.off[k]:self.off[k] + len(self.N[k])] = self.N[k].T
        if k >= 2:
            # particular part: for each column of G[k-2] (an on-shell (k-2)-jet), the commutator right-hand side
            Gl = self.G[k - 2]
            cols = [c for c in range(self.dim) if Gl[:, c].any()]
            B = np.zeros((len(rows), len(cols)), dtype=np.int64)
            for jc, c in enumerate(cols):
                Jl = self.to_tensor(k - 2, Gl[:, c])
                C = {i: comm_R0(Jl, i, p) for i in range(k - 1)}
                for r, spec in enumerate(rhs_spec):
                    if spec is None:
                        continue
                    i, pre, x, y, post, a, b = spec
                    B[r, jc] = C[i][pre + (x, y) + post + (a, b)]
            X = solve_p(A, B % p, p)
            for jc, c in enumerate(cols):
                Gk[:, c] = (Gk[:, c] + X[:, jc]) % p
        self.G[k] = Gk % p

    def sample(self, F=None, T=None):
        """Dictionary of jets (full) and of jets without the free parts of U, J3, J4 ('zero')."""
        p = self.p
        th = np.array([self.rng.randint(-3, 3) for _ in range(self.dim)], dtype=np.int64) % p
        if F is not None:
            th[:6] = [F[a, b] % p for a, b in PAIRS]
        if T is not None:
            # coordinates of T on the free first jets
            tv = self.to_vec(1, T % p)
            x = solve_p(self.N[1].T.copy(), tv.reshape(-1, 1), p)[:, 0]
            th[self.off[1]:self.off[2]] = x
        names = ['F', 'T', 'U', 'J3', 'J4']
        th0 = th.copy()
        th0[self.off[2]:] = 0
        full = {names[k]: self.to_tensor(k, self.G[k] @ th % p) for k in range(self.kmax + 1)}
        zero = {names[k]: self.to_tensor(k, self.G[k] @ th0 % p) for k in range(self.kmax + 1)}
        return full, zero


# ---------------------------------------------------------------- contractions
def matchings(slots, owner):
    if not slots:
        yield []
        return
    a = slots[0]
    for i in range(1, len(slots)):
        b = slots[i]
        if owner[a] == owner[b]:
            continue
        for m in matchings(slots[1:i] + slots[i + 1:], owner):
            yield [(a, b)] + m


def slot_group(names):
    offs = [sum(RANK[m] for m in names[:i]) for i in range(len(names))]
    N = sum(RANK[m] for m in names)
    gens = []
    for i, n in enumerate(names):
        for g in SYMGEN[n]:
            q = list(range(N))
            for k, gk in enumerate(g):
                q[offs[i] + k] = offs[i] + gk
            gens.append(tuple(q))
    for i, j in itertools.combinations(range(len(names)), 2):
        if names[i] == names[j]:
            q = list(range(N))
            for k in range(RANK[names[i]]):
                q[offs[i] + k], q[offs[j] + k] = offs[j] + k, offs[i] + k
            gens.append(tuple(q))
    grp = {tuple(range(N))}
    todo = list(grp)
    while todo:
        h = todo.pop()
        for g in gens:
            c = tuple(g[h[k]] for k in range(N))
            if c not in grp:
                grp.add(c)
                todo.append(c)
    return grp


def contraction_list(names, free):
    owner = []
    for t, n in enumerate(names):
        owner += [t] * RANK[n]
    N = len(owner)
    grp = slot_group(names)
    seen, out = set(), []
    for fs in itertools.combinations(range(N), free):
        rest = [s for s in range(N) if s not in fs]
        for m in matchings(rest, owner):
            key = min((tuple(sorted(tuple(sorted((g[a], g[b]))) for a, b in m)), tuple(g[f] for f in fs))
                      for g in grp)
            if key in seen:
                continue
            seen.add(key)
            out.append((m, fs))
    return out


def contract(tensors, pairs, p):
    """Full contraction (metric eta on each pair) of int64 tensors mod p, pairwise with reduction."""
    letters = {}
    L = iter('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ')
    for a, b in pairs:
        l = next(L)
        letters[a] = letters[b] = l
    subs = []
    k = 0
    ops = []
    for t in tensors:
        subs.append(''.join(letters[k + i] for i in range(t.ndim)))
        ops.append(t)
        k += t.ndim
    # raise the second slot of every pair: multiply the owning operand by eta on that axis
    raised = set(b for a, b in pairs)
    k = 0
    for i, t in enumerate(tensors):
        for ax in range(t.ndim):
            if k + ax in raised:
                sh = [1] * t.ndim
                sh[ax] = 4
                ops[i] = ops[i] * np.array(ETAI, dtype=np.int64).reshape(sh)
        k += t.ndim
    # pairwise contraction in the given order
    cur, cs = ops[0] % p, subs[0]
    for i in range(1, len(ops)):
        later = set(''.join(subs[i + 1:]))
        both = cs + subs[i]
        out = ''.join(sorted(set(l for l in both if l in later), key=both.index))
        cur = np.einsum('%s,%s->%s' % (cs, subs[i], out), cur, ops[i] % p) % p
        cs = out
    return int(cur) % p


def divergence(j, names, pairs, free_slot, p):
    tot = 0
    for i, n in enumerate(names):
        tens = [j[DERIV[m]] if k == i else j[m] for k, m in enumerate(names)]
        off = sum(RANK[m] for m in names[:i])
        sh = lambda s: s + 1 if s >= off else s
        prs = [(sh(a), sh(b)) for a, b in pairs] + [(off, sh(free_slot))]
        tot += contract(tens, prs, p)
    return tot % p


def density(j, names, pairs, p):
    return contract([j[n] for n in names], pairs, p)


CURRENTS = [['F', 'F', 'F', 'T'], ['F', 'T', 'T', 'T'], ['F', 'F', 'T', 'U'], ['F', 'F', 'F', 'J3']]
INVARIANTS = [['F', 'F', 'F', 'F'], ['F', 'F', 'T', 'T'], ['T', 'T', 'T', 'T']]


# ---------------------------------------------------------------- named densities
def eps4():
    e = np.zeros((4, 4, 4, 4), dtype=np.int64)
    for q in itertools.permutations(range(4)):
        inv = sum(1 for i in range(4) for k in range(i + 1, 4) if q[i] > q[k])
        e[q] = (-1) ** inv
    return e


def dual(X, p):
    """(1/2) eps_{ab}^{cd} X_{..cd} on the last pair, mod p (eps_{0123} = +1)."""
    e = eps4()
    Xu = X * np.array(ETAI, dtype=np.int64).reshape((1,) * (X.ndim - 2) + (4, 1)) \
        * np.array(ETAI, dtype=np.int64).reshape((1,) * (X.ndim - 2) + (1, 4))
    out = np.einsum('abcd,...cd->...ab', e, Xu)
    return out * pow(2, p - 2, p) % p


def named(j, p):
    """(F^2)^2, (F Fd)^2 and the D-term structures, from F, T and the particular U (on 'zero' jets)."""
    F, T, U = j['F'], j['T'], j['U']
    Fd, Td, Ud = dual(F, p), dual(T, p), dual(U, p)
    eta = np.array(ETAI, dtype=np.int64)
    Fu = F * eta[:, None] * eta[None, :]
    F2 = int(np.sum(F * Fu)) % p
    FFd = int(np.sum(Fd * Fu)) % p
    # gradients: d_x (F.F) = 2 F^{ab} T_xab ; d_x (F.Fd) = 2 F^{ab} Td_xab (Fd.Fd = -F.F)
    dF2 = 2 * np.einsum('ab,xab->x', Fu, T) % p
    dFFd = 2 * np.einsum('ab,xab->x', Fu, Td) % p
    Tu = T * eta[None, :, None] * eta[None, None, :]
    # box (F.F) = 2 T^x.T_x + 2 F.(box F); box F_ab = g^{xy} U_xyab
    boxF = np.einsum('x,xxab->ab', eta, U) % p
    boxFd = np.einsum('x,xxab->ab', eta, Ud) % p
    TT = int(np.einsum('x,xab,xab->', eta, T, Tu)) % p
    TTd = int(np.einsum('x,xab,xab->', eta, Td, Tu)) % p
    bF2 = (2 * TT + 2 * int(np.sum(Fu * boxF))) % p
    bFFd = (2 * TTd + 2 * int(np.sum(Fu * boxFd))) % p
    i4 = pow(4, p - 2, p)
    dd = lambda u, v: int(np.sum(eta * u * v)) % p
    # A = F+.F+ = (F2 - i FFd)/2 :  |A|^2 = (F2^2 + FFd^2)/4, etc.
    # Maxwell stress tensor T_ab = F_ac F_b^c - g_ab F^2/4 and T^ab nabla_a F_cd nabla_b F^cd
    Fm = F * eta[None, :] % p
    St = (np.einsum('ac,bc->ab', Fm, F) - i4 * F2 * np.diag(eta)) % p
    Stu = St * eta[:, None] * eta[None, :] % p
    TaTb = np.einsum('acd,bcd->ab', T, Tu) % p
    return {'ReDADA': (dd(dF2, dF2) - dd(dFFd, dFFd)) * i4 % p,
            'TdFdF': int(np.sum(Stu * TaTb)) % p,
            'F2sq': F2 * F2 % p, 'FFd2': FFd * FFd % p,
            'AAb': (F2 * F2 + FFd * FFd) * i4 % p,
            'dAdAb': (dd(dF2, dF2) + dd(dFFd, dFFd)) * i4 % p,
            'bAbAb': (bF2 * bF2 + bFFd * bFFd) * i4 % p,
            'boxF_is': boxF}


def trF4(F, p):
    eta = np.array(ETAI, dtype=np.int64)
    Fm = F * eta[None, :] % p                     # F_a^b
    M2 = Fm @ Fm % p
    return int(np.trace(M2 @ M2)) % p


def reduction(p, npts, seed=7, verbose=True, currents=None, invariants=None, named_too=True):
    """Total derivatives among the four-field densities of (F, T), in the coordinates of a basis of the
    invariants. Returns a dict with the basis, the total-derivative rows, and the named structures."""
    jets = Jets(p, seed=seed)
    cur = [(n, m, fs[0]) for n in (currents or CURRENTS) for m, fs in contraction_list(n, 1)]
    inv = [(n, m) for n in (invariants or INVARIANTS) for m, _ in contraction_list(n, 0)]
    S = [jets.sample() for _ in range(npts)]
    P = np.array([[(divergence(f, n, m, s, p) - divergence(z, n, m, s, p)) % p for (n, m, s) in cur]
                  for f, z in S], dtype=np.int64)
    D = np.array([[divergence(z, n, m, s, p) for (n, m, s) in cur] for f, z in S], dtype=np.int64)
    I = np.array([[density(z, n, m, p) for (n, m) in inv] for f, z in S], dtype=np.int64)
    C = nullspace_p(P, p)
    C0 = nullspace_p(P[:3 * npts // 4], p)
    assert len(C0) == len(C), 'too few points for the free-jet conditions'
    _, bas = rref(I, p)                   # independent invariants: pivot columns
    Ib = I[:, bas]
    rI = len(bas)
    assert rank_p(I[: 3 * npts // 4], p) == rI
    Rel = D @ C.T % p if len(C) else np.zeros((npts, 0), dtype=np.int64)
    TD = solve_p(Ib, Rel, p).T % p        # rows: total derivatives in invariant coordinates
    assert np.all((Ib @ TD.T - Rel) % p == 0)
    rTD = rank_p(TD, p) if len(TD) else 0
    if not named_too:
        return {'jets': jets, 'inv': inv, 'bas': bas, 'TD': TD, 'rI': rI, 'rTD': rTD}
    # named structures in invariant coordinates
    nm = [named(z, p) for f, z in S]
    names = ['F2sq', 'FFd2', 'AAb', 'dAdAb', 'bAbAb', 'ReDADA', 'TdFdF']
    vec = {k: np.array([x[k] for x in nm], dtype=np.int64) for k in names}
    vec['trF4'] = np.array([trF4(z['F'], p) for f, z in S], dtype=np.int64)
    coords = {k: solve_p(Ib, v.reshape(-1, 1), p)[:, 0] for k, v in vec.items()}
    if verbose:
        print('p %d: free jets %s; currents %d (free-jet rank %d, combinations %d); invariants %d contractions, '
              'rank %d; total derivatives rank %d; quotient dimension %d'
              % (p, {k: len(v) for k, v in jets.N.items()}, len(cur), len(cur) - len(C), len(C), len(inv), rI,
                 rTD, rI - rTD))
    return {'jets': jets, 'inv': inv, 'bas': bas, 'TD': TD, 'coords': coords, 'rI': rI, 'rTD': rTD}


def quotient(red, p, vecs):
    """Rank of span(TD + vecs) - rank(TD): number of the vectors independent modulo total derivatives."""
    M = np.vstack([red['TD']] + [v.reshape(1, -1) for v in vecs]) % p
    return rank_p(M, p) - red['rTD']


def flat_ranks(p, npts=40, seed=5):
    """Ranks of the flat-space four-photon contact amplitudes of F^4, F^2 T^2, T^4 (all metric contractions),
    at complex null momenta built from spinors (p = 1 mod 4, so that i exists mod p)."""
    I = next(x for x in range(2, p) if pow(x, 2, p) == p - 1)
    rng = random.Random(seed)
    r = lambda: rng.randint(-50, 50) % p
    eta = np.array(ETAI, dtype=np.int64)
    i2 = pow(2, p - 2, p)

    def mom(l, lt):
        K = np.outer(l, lt) % p
        return np.array([(K[0, 0] + K[1, 1]) * i2, (K[0, 1] + K[1, 0]) * i2, (K[0, 1] - K[1, 0]) * i2 * I,
                         (K[0, 0] - K[1, 1]) * i2]) % p

    def point():
        lam = [np.array([r(), r()]) for _ in range(4)]
        lt = [np.array([r(), r()]) for _ in range(2)]
        S = -(np.outer(lam[0], lt[0]) + np.outer(lam[1], lt[1])) % p
        M = np.array([[lam[2][0], lam[3][0]], [lam[2][1], lam[3][1]]]) % p
        di = pow(int(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]) % p, p - 2, p)
        X = np.array([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]]) * di % p @ S % p
        lt += [X[0], X[1]]
        ks = [mom(lam[i], lt[i]) for i in range(4)]
        assert all(int(np.sum(eta * k * k)) % p == 0 for k in ks) and not (sum(ks) % p).any()
        out = []
        for k in ks:
            e = np.array([r() for _ in range(4)])
            ku = eta * k % p
            e[3] = (-(int(np.dot(ku[:3], e[:3])) % p) * pow(int(ku[3]), p - 2, p)) % p
            Fl = (eta[:, None] * (np.outer(k, e) - np.outer(e, k)) * eta[None, :]) % p
            out.append({'F': Fl, 'T': np.einsum('x,ab->xab', ku, Fl) % p})
        return out
    P = [point() for _ in range(npts)]
    ranks = []
    for fam in INVARIANTS:
        rows = [[sum(contract([legs[s[i]][fam[i]] for i in range(4)], m, p)
                     for s in itertools.permutations(range(4))) % p for legs in P]
                for m, _ in contraction_list(fam, 0)]
        ranks.append(rank_p(np.array(rows, dtype=np.int64), p))
    return ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', type=int, default=320)
    ap.add_argument('--prime', type=int, default=699961)
    a = ap.parse_args()
    p = a.prime
    two = reduction(p, 40, currents=[['F', 'T']], invariants=[['F', 'F'], ['T', 'T']], named_too=False)
    print('control, two fields on AdS4 (W = 0): invariants', [n for n, m in two['inv']], 'basis', two['bas'],
          'total derivatives', two['TD'].tolist(), '(expect T.T - 4 F.F, i.e. [1, -4] up to order)')
    red = reduction(p, a.points)
    c = red['coords']
    print('independent modulo total derivatives: (F2)^2, (FFd)^2:', quotient(red, p, [c['F2sq'], c['FFd2']]),
          '; + dA.dAb:', quotient(red, p, [c['F2sq'], c['FFd2'], c['dAdAb']]),
          '; + boxA.boxAb:', quotient(red, p, [c['F2sq'], c['FFd2'], c['dAdAb'], c['bAbAb']]),
          'of', red['rI'] - red['rTD'])
    print('flat-space amplitude ranks of F^4, F^2T^2, T^4:', flat_ranks(p))


if __name__ == '__main__':
    main()
