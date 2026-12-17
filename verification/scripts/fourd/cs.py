"""cs.py -- the Chern-Simons term C ^ X8 of the action on the uplift, as a local 4d density.

In our normalization S_CS = b1 T_M2 int d^11x eps^{abc d..k} C_abc Xi_{d..k} with
    Xi = -4 tr(N N N N) + tr(N N) tr(N N),   (N_{de})_l^m = R_{del m'} eta^{m'm},
(the files C_trR4.txt, C_trR2sq.txt with weights -4, 1), i.e. 3!8! int Chat ^ Xihat with
Xihat = sum over sorted 8-sets S of A[Xi]_S e^S (A = antisymmetrized average).

A globally defined potential for G = sG 3 vol4 + sT 2 J^*F (with d eta = 4J + sA F/2) is
    C = omega~ + (sT/2) eta ^ *F,   d omega~ = 3 sG vol4 - (sT sA/4) F ^ *F,
so that, with vol7 = e^4..e^10 and Y1 = sum_mu A[Xi]_{mu 4..10} e^mu, Y2 = sum A[Xi]_{mu nu 4..9} e^mu e^nu,
    Chat ^ Xihat = [omega~ ^ Y1 + (sT/2) *F ^ Y2] ^ vol7 .
Y1 is closed on solutions, Y1 = d phi with phi local up to a constant; then int omega~ ^ d phi =
int phi d omega~ + boundary.  The constant of phi drops out with the boundary term (it is the
topological charge shift, treated separately).  This module returns, at a point, the
pieces Y1 (4 components), (*F ^ Y2)_{0123} and (d omega~)_{0123}, exactly.
"""
import itertools
from fractions import Fraction as Q
from math import lcm
import numpy as np
from geometry import D, ETA, X4, eps4, raise4, hodge4, zeros

ETAv = np.array(ETA, dtype=object)


def pairings(vals):
    """Ordered sequences of 4 sorted pairs partitioning vals (8 values), with the sign of the
    concatenation relative to the order of vals."""
    vals = list(vals)
    pos = {v: i for i, v in enumerate(vals)}
    out = []

    def rec(rest, acc):
        if not rest:
            seq = [pos[v] for pr in acc for v in pr]
            s = 1
            for i in range(8):
                for j in range(i + 1, 8):
                    if seq[i] > seq[j]:
                        s = -s
            out.append((s, list(acc)))
            return
        for a, b in itertools.combinations(rest, 2):
            rec([v for v in rest if v not in (a, b)], acc + [(a, b)])
    rec(vals, [])
    return out


def xi_component(R, vals, weights=(-4, 1)):
    """A[Xi]_{vals} (vals: 8 frame indices in the given order) exactly."""
    den = lcm(*[x.denominator for x in R.flat if x != 0] or [1])
    Ri = np.vectorize(lambda x: int(x * den), otypes=[object])(R)
    need = sorted(set(vals))
    N = {}
    for a, b in itertools.combinations(need, 2):
        N[a, b] = Ri[a, b] * ETAv[np.newaxis, :]          # (N_ab)_{l}^{m}
    P = {}
    for (a, b), (c, d) in itertools.permutations(N.keys(), 2):
        if len({a, b, c, d}) == 4:
            P[a, b, c, d] = N[a, b].dot(N[c, d])
    tr = {k: sum(np.diagonal(v)) for k, v in P.items()}
    tot = 0
    for s, prs in pairings(vals):
        (a, b), (c, d), (e, f), (g, h) = prs
        x1 = sum((P[a, b, c, d] * P[e, f, g, h].T).flat)       # tr(N N N N)
        x2 = tr[a, b, c, d] * tr[e, f, g, h]
        tot += s * (weights[0] * x1 + weights[1] * x2)
    # sum over sigma in S8 of sgn Xi(S_sigma) = 2^4 * tot ;  A = that / 8!
    return Q(16 * tot, 40320 * den ** 4)


def pieces(R, F, sG, sT, sA):
    """Y1_mu, (*F ^ Y2)_{0123}, (d omega~)_{0123} at the point."""
    K = list(range(4, 10))
    Y1 = [xi_component(R, [m] + K + [10]) for m in X4]
    Y2 = zeros(4, 4)
    for m, n in itertools.combinations(X4, 2):
        v = xi_component(R, [m, n] + K)
        Y2[m, n], Y2[n, m] = v, -v
    sF = hodge4(F)
    return Y1, wedge22(sF, Y2), 3 * sG - Q(sT * sA, 4) * wedge22(F, sF)


def wedge22(A, B):
    """(alpha ^ beta)_{0123} for 2-forms alpha = (1/2) A_{mn} e^m e^n, beta likewise."""
    return (A[0, 1] * B[2, 3] - A[0, 2] * B[1, 3] + A[0, 3] * B[1, 2]
            + A[1, 2] * B[0, 3] - A[1, 3] * B[0, 2] + A[2, 3] * B[0, 1])
