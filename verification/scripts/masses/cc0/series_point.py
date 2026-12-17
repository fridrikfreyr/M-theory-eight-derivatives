"""series_point.py -- Taylor coefficients in c of the frame tensors R, H = -iG, nabla H and of sqrt(g) at (r, theta).

Compact frame expressions (fast.py) are evaluated in mpmath on M points of the circle |c| = rho0; the DFT gives the
coefficients of c^0..c^{K-1}.  Aliasing is a_{n+qM} rho0^{qM}; the singularities nearest to c = 0 are at |c| >= 1/u >= 1
(Y1 = 0 or Y2 = 0), so rho0 = 1/4, M = 48 bounds it by ~4^-48 relative (the dps-digit DFT is exact otherwise).
"""
import numpy as np
import mpmath as mp
import sympy as sp

import fast

_C = {}


def setup(**kw):
    key = tuple(sorted(kw.items()))
    if key not in _C:
        out, args = fast.compiled('mpmath')
        jets, cG, expl = fast.explicit_jets(**kw)
        jf = sp.lambdify((fast.r, fast.th, cG), [jets[str(a)] for a in args], 'mpmath')
        sq = expl['a'] * expl['b'] * expl['f0']**3 * expl['f1']**3 * expl['f2']**3
        sgf = sp.lambdify((fast.r, fast.th, cG), sq, 'mpmath')
        _C[key] = (out, jf, sgf)
    return _C[key]


def tensors_series(rv, thv, K=9, M=48, rho0=mp.mpf(1) / 4, dps=40, **kw):
    out, jf, sgf = setup(**kw)
    with mp.workdps(dps):
        rv, thv = mp.mpf(rv), mp.mpf(thv)
        pts = [rho0 * mp.expjpi(mp.mpf(2) * m / M) for m in range(M)] if M > 1 else [mp.mpf(0)]
        vals = {n: [] for n in out}
        for cpt in pts:
            jv = jf(rv, thv, cpt)
            for n, (keys, f) in out.items():
                vals[n].append(f(*jv))
        inv = [[pts[m]**(-n) if M > 1 else 1 for n in range(K)] for m in range(M)]
        res = {}
        for name, (keys, f) in out.items():
            sign = -1j if name in ('G', 'D') else 1
            arr = np.zeros((K,) + (11,) * len(keys[0]))
            for j, k in enumerate(keys):
                for n in range(K):
                    co = mp.fsum(vals[name][m][j] * inv[m][n] for m in range(M)) / M
                    if name in ('G', 'D'):
                        co = -1j * co
                    assert abs(mp.im(co)) < mp.mpf(10)**(-dps // 2) * (1 + abs(co)), (name, k, n, co)
                    arr[(n,) + k] = float(mp.re(co))
            res[name] = arr
        sv = [sgf(rv, thv, cpt) for cpt in pts]
        sqrtg = [mp.re(mp.fsum(sv[m] * inv[m][n] for m in range(M)) / M) for n in range(K)]
    return res, sqrtg
