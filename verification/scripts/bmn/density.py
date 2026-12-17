"""density.py -- the order-s^2 eight-derivative density of the thermal BMN branch, sector by sector.

At a point (r, zeta) of the g = r_+ = 1 solution, returns the s^2 coefficient of
sqrt(-g) * (weighted operator) per unit dT dY dr dzeta and unit-sphere volumes, split as
    't8_g'  : [sqrt(-g)]_eps * t8t8R^4(R0)          't8_R' : sqrt(-g0) * t8t8R^4'(R0).R_eps
    'E_g'   : 1/4 [sqrt(-g)]_eps * E(R0)              'E_R'  : 1/4 sqrt(-g0) * E'(R0).R_eps
    'G2R3'  : 1 * sqrt(-g0) * G2R3(R0; G_s, G_s)      'B32'  : 16 * sqrt(-g0) * B32(R0; DG_s, DG_s)
(weights from input/action/weights.txt; eps = s^2; G = s G_s + O(s^3)).
"""
import mpmath as mp
from fractions import Fraction as Fr
import evaluator as ev
import forms
import uplift
from dual import Dual

_F = None


def tables():
    global _F
    if _F is None:
        F = forms.all_forms()
        w = ev.weights()
        mpq = lambda q: mp.mpf(q.numerator) / q.denominator
        T = {'J0': {n: mpq(v) for n, v in F['J0'].items()},
             'K': {n: {c: mpq(v) for c, v in d.items()} for n, d in F['K'].items()},
             'G2R3': [[mpq(x) for x in row] for row in F['G2R3']],
             'B32': [[mpq(x) for x in row] for row in F['B32']],
             'w': {n: mpq(w[n]) for n in ('t8t8R^4', 'E', 'G2R3', 'B32')},
             'hash': F['hash'], 'exact': F}
        _F = T
    return _F


def _q(M, x):
    n = len(x)
    return sum(M[i][j] * x[i] * x[j] for i in range(n) for j in range(n) if M[i][j] != 0)


def point(pr, z):
    """Sector contributions at (pr.r, z); pr is an uplift.Profiles."""
    T = tables()
    r = pr.r
    z = mp.mpf(z)
    F = uplift.fields(pr, r, z)
    R = uplift.riemann(F)
    sg = uplift.sqrtg(F)
    out = {}
    for n, key, wt in (('t8t8R4', 't8', T['w']['t8t8R^4']), ('E', 'E', T['w']['E'])):
        lin = mp.mpf(0)
        for a in range(11):
            for b in range(a + 1, 11):
                v = R.get((a, b, a, b))
                if v is None:
                    continue
                v = v.b if isinstance(v, Dual) else 0
                if v != 0:
                    lin += T['K'][n][forms.pair_class(a, b)] * v
        out[key + '_g'] = wt * sg.b * T['J0'][n] * r**-36
        out[key + '_R'] = wt * sg.a * lin * r**-27
    G, DG = uplift.G_and_DG(pr, r, z)
    g = [G.get(k, 0) for k in forms.GKEYS]
    d = [DG.get(k, 0) for k in forms.DKEYS]
    out['G2R3'] = T['w']['G2R3'] * sg.a * _q(T['G2R3'], g) * r**-27
    out['B32'] = T['w']['B32'] * sg.a * _q(T['B32'], d) * r**-18
    return out
