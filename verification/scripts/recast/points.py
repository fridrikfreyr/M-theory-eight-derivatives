"""Points with parallel-flux algebra: R Ricci-flat curvature tensor with R.G = 0, G^G = 0 (Euclidean, exact mod p).

At such points every relation of the recast quotient at R-degree three holds (cyclic identity,
Ricci -> lower degree, commutator U = R.G, eight-form W = G^G/2, Schouten identities), so
evaluation there factors through its seven cubic coordinates.
"""
import numpy as np, itertools, random
import modp
from modp import D, dense_form, contract, nullspace, rank

from pathlib import Path
VERIFICATION = Path(__file__).resolve().parents[2]       # the verification directory


def _action_input():
    """scripts/action_input.py, loaded by path (checks input/action/ before it is read)."""
    import importlib.util
    import sys as _sys
    name = 'verification_action_input'
    if name not in _sys.modules:
        spec = importlib.util.spec_from_file_location(name, VERIFICATION / 'scripts' / 'action_input.py')
        mod = importlib.util.module_from_spec(spec)
        _sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return _sys.modules[name]


ROOT = str(_action_input().require_action()) + '/'      # input/action/, derivation conventions, checked


def P():
    return modp.P


PAIRS = list(itertools.combinations(range(D), 2))
QUADS = list(itertools.combinations(range(D), 4))


def act(A, G):
    """Derivation action of the so(11) element A on the dense four-form G."""
    return (np.einsum('ae,ebcd->abcd', A, G) + np.einsum('be,aecd->abcd', A, G)
            + np.einsum('ce,abed->abcd', A, G) + np.einsum('de,abce->abcd', A, G)) % P()


def gen(i, j):
    A = np.zeros((D, D), np.int64); A[i, j] = 1; A[j, i] = P() - 1
    return A


def stabilizer(G):
    cols = []
    for i, j in PAIRS:
        X = act(gen(i, j), G)
        cols.append([X[q] for q in QUADS])
    ker = nullspace(np.array(cols, np.int64).T)
    return [sum(int(v[k])*gen(*PAIRS[k]) for k in range(len(PAIRS)) if v[k]) % P() for v in ker]


def curvatures(h):
    """Basis of algebraic curvature tensors in Sym^2(h) with zero Ricci tensor; returned as generator data."""
    n = len(h)
    cols, terms = [], []
    for k in range(n):
        for l in range(k, n):
            T = (np.einsum('ab,cd->abcd', h[k], h[l]) + np.einsum('ab,cd->abcd', h[l], h[k])) % P()
            bian = [(T[a, b, c, d] + T[a, c, d, b] + T[a, d, b, c]) % P() for a, b, c, d in QUADS]
            ric = np.einsum('eaeb->ab', T) % P()
            cols.append(bian + [ric[a, b] for a in range(D) for b in range(a, D)])
            terms.append((k, l))
    ker = nullspace(np.array(cols, np.int64).T)
    return ker, terms


def random_R(h, ker, terms, rng):
    v = sum(rng.randrange(P())*row for row in ker) % P()
    R = np.zeros((D,)*4, np.int64)
    for c, (k, l) in zip(v, terms):
        if c:
            R = (R + int(c)*((np.einsum('ab,cd->abcd', h[k], h[l]) + np.einsum('ab,cd->abcd', h[l], h[k])) % P())) % P()
    return R


def wedge_zero(Gc):
    out = {}
    for (a, x), (b, y) in itertools.product(Gc.items(), repeat=2):
        if set(a) & set(b): continue
        s = tuple(sorted(a + b))
        out[s] = out.get(s, 0) + modp.perm_sign(a + b)*x*y
    return all(v % P() == 0 for v in out.values())


def form(*terms):
    Gc = {}
    for coeff, idx in terms:
        s = tuple(sorted(idx))
        Gc[s] = Gc.get(s, 0) + coeff*modp.perm_sign(idx)
    return {k: v for k, v in Gc.items() if v}


def null_families():
    """Flux along a complex null direction e^0 + i e^1 (complexified points; the identities are polynomial)."""
    i = modp.I
    plus = lambda *t: [(1, (0,) + t), (i, (1,) + t)]
    phi = [(1, t) for t in [(2, 3, 4), (2, 5, 6), (2, 7, 8), (3, 5, 7)]] + [(-1, t) for t in [(3, 6, 8), (4, 5, 8), (4, 6, 7)]]
    return {'null3': form(*plus(2, 3, 4)),
            'nullG2': form(*[(s, (0,) + t) for s, t in phi], *[(i*s, (1,) + t) for s, t in phi]),
            'null_two': form(*plus(2, 3, 4), *plus(5, 6, 7))}


FAMILIES = {
    'vol4': form((1, (0, 1, 2, 3))),
    'G2': form(*[(1, (0,) + t) for t in [(1, 2, 3), (1, 4, 5), (1, 6, 7), (2, 4, 6)]],
               *[(-1, (0,) + t) for t in [(2, 5, 7), (3, 4, 7), (3, 5, 6)]]),
    'CY3': form((1, (0, 1, 3, 5)), (-1, (0, 1, 4, 6)), (-1, (0, 2, 3, 6)), (-1, (0, 2, 4, 5))),
    'Kahler4': form((1, (0, 1, 2, 3)), (1, (0, 1, 4, 5)), (1, (0, 1, 6, 7)), (1, (0, 1, 8, 9))),
    'Kahler3': form((1, (0, 1, 2, 3)), (1, (0, 1, 4, 5)), (1, (0, 1, 6, 7))),
}


def bilinears(G):
    H = np.einsum('abij,cdij->abcd', G, G) % P()
    M = np.einsum('aijk,bijk->ab', G, G) % P()
    S = int(np.trace(M)) % P()
    g = np.eye(D, dtype=np.int64)
    I4 = (np.einsum('ac,bd->abcd', g, g) - np.einsum('ad,bc->abcd', g, g)) % P()
    gM = (np.einsum('ac,bd->abcd', g, M) - np.einsum('ad,bc->abcd', g, M)
          - np.einsum('bc,ad->abcd', g, M) + np.einsum('bd,ac->abcd', g, M)) % P()
    X = (np.einsum('acbd->abcd', H) - np.einsum('adbc->abcd', H)) % P()
    return dict(H=H, M=M, S=S, I4=I4, gM=gM, X=X)  # all reduced mod p


def directions(B):
    """The four directions of the shift, in the order of shift.py: H_ab,cd; H_ac,bd-H_ad,bc; g^M; S I."""
    return [B['H'], B['X'], B['gM'], B['S']*B['I4'] % P()]  # S < p, I4 entries < p


def shift_tensor(B, coeffs):
    return sum(modp.fr(c)*t % P() for c, t in zip(coeffs, directions(B))) % P()


GRAV = [(c, f, 1) for c, f in modp.read(ROOT + 't8t8R4.txt')] + [(c/4, f, 1) for c, f in modp.read(ROOT + 'E.txt')]


def J_first(R, X):
    """First variation of J = t8t8 + E/4 along X, inserted into the literal monomials."""
    tot = 0
    for c, f, _ in GRAV:
        for j in range(len(f)):
            ff = list(f); ff[j] = 'X' + ff[j][1:]
            tot += modp.fr(c)*modp.monomial(ff, {'R': R, 'X': X})
    return tot % P()


def J_full(R):
    return sum(modp.fr(c)*modp.monomial(f, {'R': R}) for c, f, _ in GRAV) % P()


def poly_value(path, R, G):
    return sum(modp.fr(c)*modp.monomial(f, {'R': R, 'G': G}) for c, f in modp.read(path)) % P()


REPS = [('G:abcd', 'R:efgh', 'R:efij', 'R:ghij', 'G:abcd'),
        ('G:abcd', 'R:efgh', 'R:eihj', 'R:fjgi', 'G:abcd'),
        ('G:abcd', 'G:abce', 'R:dfgh', 'R:egij', 'R:fhij'),
        ('G:abcd', 'R:aehi', 'R:fghj', 'R:efij', 'G:bcdg'),
        ('G:abcd', 'G:abef', 'R:cdgh', 'R:egij', 'R:ijfh'),
        ('G:abcd', 'G:abef', 'R:cdhi', 'R:eghj', 'R:gifj'),
        ('G:abcd', 'R:aefg', 'R:bhei', 'R:ijfh', 'G:cdgj')]
M_BUILD = [[32, 32, 256, 832], [128, 128, 1024, 3328], [-768, -1280, -4608, 0], [512, 1024, 4608, 0],
           [384, 768, 0, 0], [1536, 2304, 0, 0], [1536, 1536, 0, 0]]
TARGET_BUILD = ['10/9', '40/9', '-32/3', '64', '-96', '-352', '-320']


def points(n_per_family, seed, families=FAMILIES):
    rng = random.Random(seed)
    for name, Gc in families.items():
        assert wedge_zero(Gc), name
        G = dense_form({k: v % P() for k, v in Gc.items()}, 4)
        h = stabilizer(G)
        ker, terms = curvatures(h)
        for _ in range(n_per_family):
            R = random_R(h, ker, terms, rng)
            yield name, len(h), len(ker), R, G
