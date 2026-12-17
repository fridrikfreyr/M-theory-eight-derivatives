"""forms.py -- exact response coefficients of the order-mu^2 operators on the D0 background.

The background curvature in the static frame is R0 * r^-9 with the constant sectional table below
(frame 0 = T, 1 = r, 2..9 = S^8, 10 = Y).  At order s^2 the eight-derivative density needs
  * the linear response of t8t8R^4 and E to a curvature perturbation; by the reflection symmetry
    of R0 only the sectional components R_abab enter: J'(R0).dR = sum_{a<b} K_ab dR_abab (r^-27);
  * the G2R3 quadratic form on the four components G_{x A 3 4} (x = 1, 2; A = 0, 10), r^-27;
  * the B32 quadratic form on the 24 components of nabla G that occur on the ansatz, r^-18.
All numbers are exact rationals from the action (input/action/) via evaluator.py.
"""
from fractions import Fraction as Fr
import evaluator as ev

S8 = list(range(2, 10))
GKEYS = [(0, 1, 3, 4), (0, 2, 3, 4), (1, 3, 4, 10), (2, 3, 4, 10)]
DKEYS = [(0, 0, 3, 4, 10), (0, 1, 2, 3, 4), (1, 0, 1, 3, 4), (1, 0, 2, 3, 4), (1, 1, 3, 4, 10), (1, 2, 3, 4, 10),
         (2, 0, 1, 3, 4), (2, 0, 2, 3, 4), (2, 1, 3, 4, 10), (2, 2, 3, 4, 10), (3, 0, 1, 2, 4), (3, 1, 2, 4, 10),
         (4, 0, 1, 2, 3), (4, 1, 2, 3, 10)] + [k for m in range(5, 10) for k in ((m, 0, 3, 4, m), (m, 3, 4, m, 10))]


def sectional0():
    K = {(0, 1): Fr(-28)}
    for i in S8:
        K[(0, i)] = Fr(7, 2)
        K[(1, i)] = Fr(-7, 2)
        for j in S8:
            if i < j:
                K[(i, j)] = Fr(1)
    return K


def R0():
    return ev.riemann_from_sectional(sectional0())


def _unit(key, lead=0):
    """Antisymmetric unit tensor: +1 at key (slots after `lead` antisymmetrised)."""
    from itertools import permutations
    T = {}
    head, tail = key[:lead], key[lead:]
    for p in permutations(range(len(tail))):
        sgn = 1
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                if p[i] > p[j]:
                    sgn = -sgn
        T[head + tuple(tail[k] for k in p)] = Fr(sgn)
    return T


def pair_class(a, b):
    a, b = min(a, b), max(a, b)
    if b == 10:
        return {0: '0Y', 1: '1Y'}.get(a, 'iY')
    if a == 0:
        return '01' if b == 1 else '0i'
    if a == 1:
        return '1i'
    return 'ij'


REPS = {'01': (0, 1), '0i': (0, 2), '1i': (1, 2), 'ij': (2, 3), '0Y': (0, 10), '1Y': (1, 10), 'iY': (2, 10)}


def linear_K(name):
    base = {'R': R0()}
    return {c: ev.operator_linear(name, base, {'R': ev.riemann_from_sectional({p: 1})}, 'R') for c, p in REPS.items()}


def quad_form(name, keys, typ, lead):
    """M with Q(X) = sum_{k,l} X_k X_l M[k][l], X_k the component at keys[k] (sorted antisymmetric slots)."""
    base = {'R': R0()}
    units = [_unit(k, lead) for k in keys]
    n = len(keys)
    M = [[Fr(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            b = ev.operator_bilinear(name, base, units[i], units[j], typ)
            M[i][j] = M[j][i] = b / 2
    return M


def all_forms():
    out = {'J0': {n: ev.operator(n, {'R': R0()}) for n in ('t8t8R4', 'E')},
           'K': {n: linear_K(n) for n in ('t8t8R4', 'E')},
           'G2R3': quad_form('G2R3', GKEYS, 'G', 0),
           'B32': quad_form('B32', DKEYS, 'D', 1),
           'hash': {n: ev.file_hash(n) for n in ('t8t8R4', 'E', 'G2R3', 'B32', 'weights')}}
    return out
