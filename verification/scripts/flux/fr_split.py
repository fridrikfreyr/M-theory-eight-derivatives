"""Freund-Rubin constant and Weyl-squared coefficients of our action, class by class.

Run from the verification directory with python3 (NumPy object arrays, exact).
Background AdS4 x S7 (or S4 x H7 in Euclidean signature), curvatures 4s I + W4 and
-s I + W7, flux with q = G^2/24 = 36 s; s is the varrho = G^2/864 of the paper (eq:W2-FRdensity),
and the vacua have |s| = 1/4 (unit radius L of the four-dimensional factor).
Every class is homogeneous of degree four in (R, G^2), so the constant goes as s^4
and the Weyl-squared coefficients as s^2; neither depends on the sign of s.

Method A reuses product_curvature.diagonal (as in check_flux.products) class by class.
Method B is independent: each monomial of the action files is contracted directly by
einsum, with R block diagonal (dense 4^4 and 7^4 blocks), G = 6 eps_4 (s = 1), and the
blocks of each index component enumerated; the Weyl-squared coefficients come from the
terms with exactly two Weyl pieces, normalized by W.W of generic exact Weyl tensors.
Budget: arrays of at most 4^8 objects; about 30 s and 100 MB on one core.
Measured 2026-12-14: 18 checks, 16.5 s, 28 MB peak RSS (one core, nice 19).
"""
import sys
import time
from fractions import Fraction as Q
from itertools import combinations, product
from math import lcm, prod

import numpy as np

from reduce_flux import raw
from product_curvature import sample, diagonal
from check_flux import weyl
from weyl96 import ACTION, ein, read, levi, identity_curvature, random_weyl

CLASSES = [('t8t8R4', 1, 0), ('E', Q(1, 4), 0), ('G2R3', 1, 1), ('g240', 1, 2),
           ('g160', 1, 3), ('g080', 1, 4)]
ZERO = ['B32', 'B33', 'Lodd', 'g231', 'g142', 'g053', 'g151', 'g062', 'g071']
results = []


def check(name, residual, control):
    assert isinstance(residual, (int, Q)) and isinstance(control, (int, Q)), (type(residual), type(control))
    ok = residual == 0 and control != 0
    results.append(ok)
    print('PASS' if ok else 'FAIL', name, 'residual', residual, 'control', control, flush=True)


def method_a(s):
    """Constant, W4^2, W7^2 coefficients and the cubic Weyl terms per class."""
    A = sample(4, 4)
    a, ia, ja, _ = weyl(A)
    Bs = [sample(7, seed) for seed in (0, 1)]
    out = {}
    for name, w, n in CLASSES:
        terms = raw(name)
        rows = []
        for B in Bs:
            b, i, j, _ = weyl(B)
            ev = diagonal(A, B, 4 * s, -s)(terms)
            v = {k: w * (36 * s) ** n * x for k, x in ev.items()}
            rows.append((v, b, i, j))
        (v0, b0, i0, j0), (v1, b1, i1, j1) = rows
        assert v0.get((0, 0), 0) == v1.get((0, 0), 0) and v0.get((2, 0), 0) == v1.get((2, 0), 0)
        assert v0.get((0, 2), 0) * b1 == v1.get((0, 2), 0) * b0
        # Seven-dimensional cubic: x I + y J, with I = W_abcd W_abef W_cdef, J = W_abcd W_aecf W_bedf.
        det = i0 * j1 - i1 * j0
        x = (v0.get((0, 3), 0) * j1 - v1.get((0, 3), 0) * j0) / Q(det)
        y = (i0 * v1.get((0, 3), 0) - i1 * v0.get((0, 3), 0)) / Q(det)
        out[name] = dict(const=v0.get((0, 0), 0), W4=v0.get((2, 0), 0) / Q(a),
                         W7=v0.get((0, 2), 0) / Q(b0), cubic4=v0.get((3, 0), 0) / Q(ia),
                         cubic7=(x, y))
    return out


def method_b(drop=False):
    """Independent contraction at s = 1 (q = 36): constant, W4^2 and W7^2 coefficients."""
    G = 6 * levi(4)
    I4, I7 = 4 * identity_curvature(4), -identity_curvature(7)
    eps, J4, J7 = [x.astype(np.int64) for x in (levi(4), I4, I7)]
    # Integer Weyl tensors (clear denominators) so that object arithmetic stays in ints.
    W4, W7 = [W * lcm(*(x.denominator for x in W.flat)) for W in (random_weyl(4, 10), random_weyl(7, 11))]
    W4, W7 = [np.vectorize(int, otypes=[object])(W) for W in (W4, W7)]
    w4, w7 = np.einsum('abcd,abcd->', W4, W4), np.einsum('abcd,abcd->', W7, W7)
    out = {}
    for name, w, _ in CLASSES:
        tot = {'const': 0, 'W4': 0, 'W7': 0}
        for line, (c, fields) in enumerate(read(name)):
            if drop and line == 0:
                continue  # control: omit the first monomial of every class
            kinds = [f[0] for f in fields]
            words = [f[2:] for f in fields]
            assert set(kinds) <= {'R', 'G'}
            # Union of letters through each R (block diagonal); G forces block 4.
            parent = {x: x for x in ''.join(words)}

            def find(x):
                while parent[x] != x:
                    x = parent[x]
                return x
            for k, word in zip(kinds, words):
                if k == 'R':
                    for x in word[1:]:
                        parent[find(x)] = find(word[0])
            forced = {find(x) for k, word in zip(kinds, words) if k == 'G' for x in word}
            free = sorted({find(x) for x in parent} - forced)
            rs = [i for i, k in enumerate(kinds) if k == 'R']
            spec = ','.join(words) + '->'
            for blocks in product((4, 7), repeat=len(free)):
                block = dict(zip(free, blocks))
                dim = [4 if k == 'G' else block.get(find(word[0]), 4)
                       for k, word in zip(kinds, words)]
                # Pieces: 0 = identity part, 1 = Weyl part of the block.
                for weylset in [()] + list(combinations(rs, 2)):
                    if len({dim[i] for i in weylset}) > 1:
                        continue
                    if not weylset:
                        # Small integers only: machine int64, with a rigorous bound on every
                        # partial sum (max entries times number of summed terms), G = 6 eps.
                        ops = [eps if k == 'G' else (J4 if dim[i] == 4 else J7)
                               for i, k in enumerate(kinds)]
                        ranges = {x: o.shape[0] for word, o in zip(words, ops) for x in word}
                        bound = prod(int(abs(o).max()) for o in ops) * prod(ranges.values())
                        assert bound < 2 ** 62
                        val = c * 6 ** kinds.count('G') * int(ein(spec, *ops))
                    else:
                        ops = []
                        for i, k in enumerate(kinds):
                            if k == 'G':
                                ops.append(G)
                            elif i in weylset:
                                ops.append(W4 if dim[i] == 4 else W7)
                            else:
                                ops.append(I4 if dim[i] == 4 else I7)
                        val = c * ein(spec, *ops)
                    key = 'const' if not weylset else ('W4' if dim[weylset[0]] == 4 else 'W7')
                    tot[key] += val
        out[name] = {'const': w * Q(tot['const']) / 256, 'W4': w * Q(tot['W4']) / w4 / 16,
                     'W7': w * Q(tot['W7']) / w7 / 16}
    return out


def method_e():
    """E from its definition on a diagonal curvature operator: 2^8 4! sum over 4-matchings."""
    K = {}
    for i, j in combinations(range(11), 2):
        K[i, j] = Q(1) if j < 4 else (Q(-1, 4) if i >= 4 else 0)
    pairs = [p for p in K if K[p]]
    total = 0
    for p1, p2, p3, p4 in combinations(pairs, 4):
        if len(set(p1 + p2 + p3 + p4)) == 8:
            total += K[p1] * K[p2] * K[p3] * K[p4]
    return 2 ** 8 * 24 * total


if __name__ == '__main__':
    start = time.monotonic()
    for name in ZERO:
        lines = list(read(name))
        check(f'{name}: every monomial has a nabla G', sum(not any(f[0] == 'D' for f in fl)
                                                            for _, fl in lines), len(lines))
    A = {s: method_a(s) for s in (Q(1, 4), Q(-1, 4))}
    B, Bdrop = method_b(), method_b(drop=True)
    # Control for the sign test: the seven-dimensional cubic is odd in s.
    odd = sum(abs(A[Q(1, 4)][n]['cubic7'][0] - A[Q(-1, 4)][n]['cubic7'][0]) for n, _, _ in CLASSES)
    for key in ('const', 'W4', 'W7'):
        check(f'{key}: sign of s irrelevant', sum(abs(A[Q(1, 4)][n][key] - A[Q(-1, 4)][n][key])
                                                  for n, _, _ in CLASSES), odd)
        check(f'{key}: method A = method B class by class',
              sum(abs(A[Q(-1, 4)][n][key] - B[n][key]) for n, _, _ in CLASSES),
              sum(abs(A[Q(-1, 4)][n][key] - Bdrop[n][key]) for n, _, _ in CLASSES))
    a = A[Q(-1, 4)]
    total = {k: sum(a[n][k] for n, _, _ in CLASSES) for k in ('const', 'W4', 'W7')}
    check('totals 31104, 3456, -864', abs(total['const'] - 31104) + abs(total['W4'] - 3456)
          + abs(total['W7'] + 864), abs(total['const'] - a['g080']['const'] - 31104))
    check('L4 part from the definition of E', a['E']['const'] - Q(1, 4) * method_e(), a['E']['const'])
    check('G8 = 4721614561/324 q^4 (simple flux), q = -9', a['g080']['const'] - Q(4721614561, 324) * 9 ** 4,
          a['g080']['const'])
    print('\nclass      constant          W4^2              W7^2         cubic4 (s=-1/4)  cubic7 (I,J) (s=-1/4)')
    for n, _, _ in CLASSES:
        r = a[n]
        print(f"{n:7s} {str(r['const']):>16s} {str(r['W4']):>14s} {str(r['W7']):>14s} "
              f"{str(r['cubic4']):>10s}  {r['cubic7'][0]}, {r['cubic7'][1]}")
    print(f"{'total':7s} {str(total['const']):>16s} {str(total['W4']):>14s} {str(total['W7']):>14s}")
    print(f'\n{sum(results)}/{len(results)} checks passed in {time.monotonic() - start:.2f} s')
    sys.exit(not all(results))
