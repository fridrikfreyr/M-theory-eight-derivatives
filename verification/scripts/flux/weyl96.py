"""t8t8 W^4 = 96 W_+^2 W_-^2 for four-dimensional Weyl tensors, exactly.

Run from the verification directory with python3 (NumPy, object arrays of
Fractions; no floating point). Euclidean signature, so W_+ and W_- are real.

t8 is the multilinear form with t8 M^4 = 24 tr M^4 - 6 (tr M^2)^2 for an
antisymmetric M, and t8t8R^4 = t8^{a1..a8} t8^{b1..b8} R_{a1a2b1b2} ... R_{a7a8b7b8}.
W_pm = (W pm *W)/2 with *W_{abcd} = (1/2) eps_{abef} W_{efcd}, eps_{1234} = 1, and
W_pm^2 = W_pm_{abcd} W_pm^{abcd}. Two evaluations of t8t8W^4: (i) the monomials of
the action file t8t8R4.txt, (ii) the trace formula for t8 on the six bivectors.
A four-dimensional tensor embedded in eleven dimensions (zero elsewhere) gives the
same full contractions, so (i) is the value of our operator on the embedding.
Budget: six 4^4 object arrays and one 6^4 array; under 10 s and 60 MB.
Measured 2026-12-14: 12 checks, 3.7 s, 27 MB peak RSS (one core, nice 19).
"""
import sys
import time
from fractions import Fraction as Q
from itertools import combinations, permutations
from pathlib import Path
from random import Random

import numpy as np

ROOT = Path(__file__).resolve().parents[2]                # the verification directory
ACTION = ROOT / 'input/action'    # derivation conventions, written by setup_action.py; checked before the first read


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


results = []


def ein(spec, *ops):
    # NumPy's default path keeps intermediates no larger than the inputs, which for
    # these networks means the naive sum over all indices; allow 2^22 elements.
    return np.einsum(spec, *ops, optimize=('greedy', 2 ** 22))[()]


def check(name, residual, control):
    assert isinstance(residual, (int, Q)) and isinstance(control, (int, Q)), (type(residual), type(control))
    ok = residual == 0 and control != 0
    results.append(ok)
    print('PASS' if ok else 'FAIL', name, 'residual', residual, 'control', control, flush=True)


def perm_sign(p):
    return (-1) ** sum(p[i] > p[j] for i, j in combinations(range(len(p)), 2))


def levi(n):
    e = np.zeros((n,) * n, dtype=object)
    e[...] = 0
    for p in permutations(range(n)):
        e[p] = perm_sign(p)
    return e


def delta(n):
    d = np.zeros((n, n), dtype=object)
    d[...] = 0
    for i in range(n):
        d[i, i] = 1
    return d


def identity_curvature(n):
    """I_abcd = g_ac g_bd - g_ad g_bc."""
    d = delta(n)
    return np.einsum('ac,bd->abcd', d, d) - np.einsum('ad,bc->abcd', d, d)


def random_weyl(n, seed):
    """Generic Weyl tensor with exact rational components."""
    rng = Random(seed)
    pairs = list(combinations(range(n), 2))
    E = np.zeros((len(pairs), n, n), dtype=object)
    E[...] = 0
    for k, (a, b) in enumerate(pairs):
        E[k, a, b], E[k, b, a] = 1, -1
    S = np.zeros((len(pairs), len(pairs)), dtype=object)
    for i in range(len(pairs)):
        for j in range(i + 1):
            S[i, j] = S[j, i] = Q(rng.randint(-9, 9), rng.randint(1, 4))
    R = np.einsum('PQ,Pab,Qcd->abcd', S, E, E)
    # Remove the totally antisymmetric part (algebraic Bianchi identity).
    R = R - (R + R.transpose(0, 2, 3, 1) + R.transpose(0, 3, 1, 2)) / 3
    g = delta(n)
    ric = np.einsum('abad->bd', R)
    sc = np.einsum('aa->', ric)
    W = (R - (np.einsum('ac,bd->abcd', g, ric) - np.einsum('ad,bc->abcd', g, ric)
              - np.einsum('bc,ad->abcd', g, ric) + np.einsum('bd,ac->abcd', g, ric)) / (n - 2)
         + sc * identity_curvature(n) / ((n - 1) * (n - 2)))
    assert not np.any(np.einsum('abad->bd', W) != 0)
    assert not np.any(W + W.transpose(0, 2, 3, 1) + W.transpose(0, 3, 1, 2) != 0)
    assert not np.any(W + W.transpose(1, 0, 2, 3) != 0) and not np.any(W - W.transpose(2, 3, 0, 1) != 0)
    return W


def read(name):
    _action_input().require_action()
    for line in (ACTION / (name + '.txt')).read_text().splitlines():
        if line and not line.startswith('#'):
            c, *fields = line.split()
            yield Q(c.replace('//', '/')), fields


def from_file(W):
    """t8t8R^4 of the action file, all four R replaced by W."""
    total = 0
    for c, fields in read('t8t8R4'):
        assert all(f[0] == 'R' for f in fields)
        total += c * ein(','.join(f[2:] for f in fields) + '->', *[W] * len(fields))
    return total


def from_traces(W):
    """t8 from its trace formula on the bivectors of four dimensions."""
    n = W.shape[0]
    pairs = list(combinations(range(n), 2))
    E = np.zeros((len(pairs), n, n), dtype=object)
    E[...] = 0
    for k, (a, b) in enumerate(pairs):
        E[k, a, b], E[k, b, a] = 1, -1
    tr4 = ein('pab,qbc,rcd,sda->pqrs', E, E, E, E)
    # The three cyclic orders up to reversal: PQRS, PRQS, PRSQ.
    orders = [tr4, tr4.transpose(0, 2, 1, 3), ein('pab,rbc,scd,qda->pqrs', E, E, E, E)]
    tr2 = np.einsum('pab,qba->pq', E, E)
    T = (8 * sum(orders)
         - 2 * (np.einsum('pq,rs->pqrs', tr2, tr2) + np.einsum('pr,qs->pqrs', tr2, tr2)
                + np.einsum('ps,qr->pqrs', tr2, tr2)))
    assert all(not np.any(T != T.transpose(p)) for p in permutations(range(4)))
    M = np.random.default_rng(0).integers(-5, 6, (n, n))
    M = (M - M.T).astype(object)
    # Normalization: t8 M^4 = 24 tr M^4 - 6 (tr M^2)^2.
    coord = np.array([M[a, b] for a, b in pairs], dtype=object)
    t8M = np.einsum('pqrs,p,q,r,s->', T, coord, coord, coord, coord)
    trM2, trM4 = np.trace(M @ M), np.trace(M @ M @ M @ M)
    assert t8M == 24 * trM4 - 6 * trM2 ** 2
    Rm = np.array([[W[a, b, c, d] for (c, d) in pairs] for (a, b) in pairs], dtype=object)
    return ein('pqrs,PQRS,pP,qQ,rR,sS->', T, T, Rm, Rm, Rm, Rm)


def chiral(W):
    eps = levi(4)
    dual = np.einsum('abef,efcd->abcd', eps, W) / 2
    return (W + dual) / 2, (W - dual) / 2


if __name__ == '__main__':
    start = time.monotonic()
    for seed in range(3):
        W = random_weyl(4, seed)
        Wp, Wm = chiral(W)
        p2, m2 = np.einsum('abcd,abcd->', Wp, Wp), np.einsum('abcd,abcd->', Wm, Wm)
        assert np.einsum('abcd,abcd->', W, W) == p2 + m2 and p2 * m2 != 0
        a, b = from_file(W), from_traces(W)
        check(f'seed {seed}: action file = trace formula', a - b, a)
        check(f'seed {seed}: t8t8W^4 = 96 W+^2 W-^2', a - 96 * p2 * m2, a - 95 * p2 * m2)
        wd = ein('abcd,abcd->', W, chiral(W)[0] - chiral(W)[1])
        check(f'seed {seed}: = 24[(W^2)^2 - (W.*W)^2]', a - 24 * ((p2 + m2) ** 2 - wd ** 2),
              a - 24 * (p2 + m2) ** 2)
        check(f'seed {seed}: self-dual part alone gives zero', from_file(Wp), from_file(W))
        print(f'   seed {seed}: W+^2 = {p2}, W-^2 = {m2}, t8t8W^4/(W+^2 W-^2) = {a / (p2 * m2)}')
    print(f'{sum(results)}/{len(results)} checks passed in {time.monotonic() - start:.2f} s')
    sys.exit(not all(results))
