"""Freund-Rubin constant and Weyl-squared coefficients split by the pieces of the shifted form.

Run from the verification directory with python3 (NumPy object arrays of Python integers, exact).
On parallel-flux solutions the algebraic sector is J(Rs) + Q(Rs) + Lt_(0,8,0) (paper, app:shifted,
eq:W5-recast; ../action/shifted_bilinears.txt, read by shifted_table.py, with X = Rs), with
  Rs = R - H_ab,cd/6 - (H_ac,bd - H_ad,bc)/24 + K(M)/24 - S I/288,
  J(X) = t8t8R4.txt + E.txt/4 with every R replaced by X (monomials as written),
  Q(X) = the 14 rows with two X plus -464/45 T(X), Lt = the 59 rows without X.
Background as in fr_split.py: Euclidean, s = 1 (S^4 x H^7): R = 4 I(g4) + t W4 on the first four
directions, -I(g7) + u W7 on the other seven, G = 6 eps_4, so S = 864, M = 216 g4, H = 72 I(g4).
Every piece is homogeneous of degree four in (R, G^2) (Rs has degree one), so its constant goes as
s^4 and its Weyl-squared coefficients as s^2, independent of the sign of s: the numbers at |s| = 1/4
hold on AdS4 x S7 (s = -1/4) and on AdS7 x S4 (s = 1/4). The Weyl-squared coefficient is the t^2
(u^2) coefficient, by the five-point stencil (exact for degree <= 5), divided by W.W.
All tensors are dense 11-dimensional object arrays (11^4; N is 11^6 = 1.8e6 pointers, 14 MB).
Budget: about 1000 einsums of four or five factors at about 0.1 s plus N; 1 to 3 min, under 200 MB.
Measured 2026-12-14: 13 checks, 183 s, 116 MB peak RSS (one core, nice 19).
Option --constant: stop after the background checks and the constant (the first 8 of the 13 checks; the Weyl-squared
columns are skipped). Measured 2026-12-17: 141 s, 122 MB peak RSS (one core, nice 19).
"""
import sys
import time
from collections import Counter
from fractions import Fraction as Q
from math import lcm
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from shifted_table import read_table, SHIFTED_TABLE  # noqa: E402  (the parser of the paper's generator)
from weyl96 import ein, read, levi, delta, identity_curvature, random_weyl  # noqa: E402
from fr_split import CLASSES, method_b  # noqa: E402

results = []


def check(name, residual, control):
    assert isinstance(residual, (int, Q)) and isinstance(control, (int, Q)), (type(residual), type(control))
    ok = residual == 0 and control != 0
    results.append(ok)
    print('PASS' if ok else 'FAIL', name, 'residual', residual, 'control', control, flush=True)


def integral(A):
    """Object array of Fractions/ints -> Python ints (asserting that every entry is integral)."""
    out = np.empty(A.shape, dtype=object)
    flat, dst = A.reshape(-1), out.reshape(-1)
    for k, x in enumerate(flat):
        x = Q(x)
        assert x.denominator == 1
        dst[k] = int(x)
    return out


def embed(B, lo, n=11):
    A = np.zeros((n,) * B.ndim, dtype=object)
    A[...] = 0
    A[(slice(lo, lo + B.shape[0]),) * B.ndim] = B
    return A


def int_weyl(n, seed):
    W = random_weyl(n, seed)
    return integral(W * lcm(*(Q(x).denominator for x in W.flat)))


G4 = embed(6 * levi(4), 0)
g = delta(11)
g4, g7 = embed(delta(4), 0), embed(delta(7), 4)
I11 = identity_curvature(11)


def kn(a, b):
    """Kulkarni-Nomizu product (a o b)_abcd = a_ac b_bd + a_bd b_ac - a_ad b_bc - a_bc b_ad."""
    return (np.einsum('ac,bd->abcd', a, b) + np.einsum('bd,ac->abcd', a, b)
            - np.einsum('ad,bc->abcd', a, b) - np.einsum('bc,ad->abcd', a, b))


H = ein('abij,cdij->abcd', G4, G4)
M = ein('aijk,bijk->ab', G4, G4)
S = ein('abcd,abcd->', G4, G4)
N = ein('abci,defi->abcdef', G4, G4)
SHIFT = (Q(-1, 6), Q(-1, 24), Q(1, 24), Q(-1, 288))


def curvature(t=0, u=0, W4=None, W7=None):
    R = embed(4 * identity_curvature(4), 0) + embed(-identity_curvature(7), 4)
    if t:
        R = R + t * embed(W4, 0)
    if u:
        R = R + u * embed(W7, 4)
    return R


def shifted(R, c=SHIFT):
    Hx = np.einsum('acbd->abcd', H) - np.einsum('adbc->abcd', H)  # H_ac,bd - H_ad,bc
    return integral(R + c[0] * H + c[1] * Hx + c[2] * kn(g, M) + c[3] * S * I11)


def contract(c, fields, ops):
    letters = [f.partition(':') for f in fields]
    scal = sum(1 for k, _, _ in letters if k == 'S')
    tens = [(k, w) for k, _, w in letters if k != 'S']
    v = ein(','.join(w for _, w in tens) + '->', *[ops[k] for k, _ in tens]) if tens else 1
    return c * S ** scal * v


SB, _ = read_table(str(SHIFTED_TABLE), tokens_ok={'X', 'H', 'M', 'N', 'S'})
nX = lambda f: sum(x.startswith('X:') for x in f)  # noqa: E731
Q2 = [(c, f) for c, f, _ in SB if nX(f) == 2]
T1 = [(c, f) for c, f, _ in SB if nX(f) == 1]
L0 = [(c, f) for c, f, _ in SB if nX(f) == 0]
assert (len(Q2), len(T1), len(L0)) == (14, 1, 59) and T1[0][0] == Q(-464, 45)
T8, E8 = list(read('t8t8R4')), list(read('E'))


def pieces(X, which=('t8', 'E', 'Q2', 'T', 'L0'), mod=None):
    """Values of the pieces on (X, H, M, N, S); mod perturbs one coefficient (control)."""
    ops = dict(X=X, R=X, H=H, M=M, N=N)
    sets = dict(t8=(T8, 1), E=(E8, Q(1, 4)), Q2=(Q2, 1), T=(T1, 1), L0=(L0, 1))
    out = {}
    for name in which:
        rows, w = sets[name]
        out[name] = w * sum(contract(c + (Q(1, 45) if (name, k) == mod else 0), f, ops)
                            for k, (c, f) in enumerate(rows))
    return out


def stencil(f):
    """t^2 coefficient of a polynomial of degree <= 5 from f(-2..2)."""
    return (-f[2] + 16 * f[1] - 30 * f[0] + 16 * f[-1] - f[-2]) / Q(24)


if __name__ == '__main__':
    start = time.monotonic()
    R0 = curvature()
    X0 = shifted(R0)

    # --- the background and the shifted curvature --------------------------------------------------
    P = (ein('abad->bd', R0) - M / Q(12) + g * S / Q(144))
    Pc = (ein('abad->bd', R0) - M / Q(13) + g * S / Q(144))
    check('Einstein equation P_ab = 0 at s = 1', sum(abs(Q(x)) for x in P.flat),
          sum(abs(Q(x)) for x in Pc.flat))
    W4, W7 = int_weyl(4, 10), int_weyl(7, 11)
    Rw = curvature(1, 1, W4, W7)
    U = (ein('abcg,gdef->abcdef', Rw, G4) + ein('abdg,cgef->abcdef', Rw, G4)
         + ein('abeg,cdgf->abcdef', Rw, G4) + ein('abfg,cdeg->abcdef', Rw, G4))
    check('curvature acting on G (commutator U) vanishes, with both Weyl tensors',
          sum(abs(x) for x in U.flat), sum(abs(x) for x in (U - ein('abfg,cdeg->abcdef', Rw, G4)).flat))
    print('G^G = 0: G has legs on four directions only (no computation needed)')
    closed = 4 * embed(identity_curvature(4), 0) - 4 * embed(identity_curvature(7), 4) + 6 * kn(g4, g7)
    # kn(g4, g7) has entries delta_ac delta_bd on mixed planes (a, c in one factor, b, d in the other).
    check('Rs = 4 I(g4) - 4 I(g7) + 6 I_mixed at s = 1 (sectional curvatures 4, -4, 6; R: 4, -1, 0)',
          sum(abs(x) for x in (X0 - closed).flat), sum(abs(x) for x in (X0 - R0).flat))
    Xw = shifted(Rw)
    check('the shift is independent of the Weyl tensors: Rs(R + W) - Rs(R) = W',
          sum(abs(x) for x in (Xw - X0 - (Rw - R0)).flat), sum(abs(x) for x in Xw.flat))
    check('Ricci of Rs = M/4 (P = 0)', sum(abs(x) for x in (ein('abad->bd', Xw) - M / Q(4)).flat),
          sum(abs(x) for x in (ein('abad->bd', Xw) - M / Q(3)).flat))

    # --- J(R) reproduces the classes t8t8R4 + E/4 of fr_split ----------------------------------------
    B = method_b()
    jr = pieces(R0, ('t8', 'E'))
    check('J(R) at s = 1 equals t8t8R4 + E/4 of fr_split (const)',
          (jr['t8'] + jr['E']) / Q(256) - B['t8t8R4']['const'] - B['E']['const'], B['t8t8R4']['const'])
    total = {k: sum(B[n][k] for n, _, _ in CLASSES) for k in ('const', 'W4', 'W7')}
    print('algebraic sector of the action (fr_split, method B):', total, flush=True)

    # --- constant ------------------------------------------------------------------------------------
    p0 = {k: v / Q(256) for k, v in pieces(X0).items()}
    s0 = sum(p0.values())
    pc = pieces(X0, ('T',), mod=('T', 0))['T'] / Q(256)
    pq = pieces(X0, ('Q2',), mod=('Q2', 0))['Q2'] / Q(256)
    check('constant: J(Rs) + Q(Rs) + Lt = algebraic sector', s0 - total['const'],
          s0 - p0['T'] + pc - total['const'])
    check('constant = 31104', s0 - 31104, s0 - p0['Q2'] + pq - 31104)
    if '--constant' in sys.argv[1:]:
        for name, ks in [('J(Rs)', ['t8', 'E']), ('Q(Rs)', ['Q2', 'T']), ('Lt_(0,8,0)', ['L0'])]:
            print(f'{name:12s} constant (|s|=1/4) {sum(p0[k] for k in ks)}')
        print(f'\n{sum(results)}/{len(results)} checks passed in {time.monotonic() - start:.2f} s (--constant)')
        sys.exit(not all(results))

    # --- Weyl-squared coefficients -------------------------------------------------------------------
    w4, w7 = ein('abcd,abcd->', W4, W4), ein('abcd,abcd->', W7, W7)
    wsq = {}
    for key, (ww, mk) in {'W4': (w4, lambda t: curvature(t, 0, W4, W7)),
                          'W7': (w7, lambda t: curvature(0, t, W4, W7))}.items():
        f = {t: pieces(shifted(mk(t)), ('t8', 'E', 'Q2', 'T')) for t in (-2, -1, 0, 1, 2)}
        wsq[key] = {n: stencil({t: f[t][n] for t in f}) / ww / 16 for n in ('t8', 'E', 'Q2', 'T')}
        wsq[key]['L0'] = Q(0)
        # Control: perturb the row X_hijk X_hijk H H (both X fully contracted with each other, so
        # it reaches W7 as well as W4; the first row cannot reach W7, its X carry flux indices).
        assert Q2[4][1][:2] == ['X:hijk', 'X:hijk']
        fc = {t: pieces(shifted(mk(t)), ('Q2',), mod=('Q2', 4))['Q2'] for t in f}
        ctrl = stencil(fc) / ww / 16 - wsq[key]['Q2']
        tot = sum(wsq[key].values())
        check(f'{key}^2: J(Rs) + Q(Rs) = algebraic sector', tot - total[key], tot + ctrl - total[key])
        check(f'{key}^2: T(Rs) has no Weyl-squared term', wsq[key]['T'], tot)
    check('W4^2 = 3456 and W7^2 = -864', abs(sum(wsq['W4'].values()) - 3456) + abs(sum(wsq['W7'].values()) + 864),
          abs(sum(wsq['W4'].values()) - 3456) + abs(sum(wsq['W7'].values()) - 864))

    print('\npiece            constant (|s|=1/4)        W4^2        W7^2')
    rows = [('t8t8(Rs)', ['t8']), ('E(Rs)/4', ['E']), ('J(Rs)', ['t8', 'E']), ('Q2(Rs) [14]', ['Q2']),
            ('-464/45 T(Rs)', ['T']), ('Q(Rs)', ['Q2', 'T']), ('Lt_(0,8,0)', ['L0']),
            ('total', ['t8', 'E', 'Q2', 'T', 'L0'])]
    for name, ks in rows:
        print(f"{name:15s} {str(sum(p0[k] for k in ks)):>24s} {str(sum(wsq['W4'][k] for k in ks)):>11s} "
              f"{str(sum(wsq['W7'][k] for k in ks)):>11s}")
    print('largest |piece| / total (constant):',
          float(max(abs(p0[k]) for k in p0) / s0), ' J, Q, Lt:',
          [float(x / s0) for x in (p0['t8'] + p0['E'], p0['Q2'] + p0['T'], p0['L0'])])
    print(f'\n{sum(results)}/{len(results)} checks passed in {time.monotonic() - start:.2f} s')
    sys.exit(not all(results))
