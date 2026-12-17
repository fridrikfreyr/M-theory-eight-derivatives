"""integrate.py -- I9 through order s^2 and the coefficients f0, f2, b0, b2.

I9(s) = Vol(S^2) Vol(S^5) int_1^oo dr int_0^1 dzeta  sqrt(-g) L_8  (g = r_+ = 1, per unit T and Y)
      = I0 + s^2 I2 + O(s^4).
f(x) = -(b1/2pi) (4pi/7)^{2/5} (240 pi^5)^{1/5} I9,  s = mubar = 7x/(16 pi),  b1 = 1/((2pi)^4 9 8192),
so f0 and f2 multiply t^{2/5} and t^{2/5} x^2 in Delta F/(N^2 lambda^{1/3}) * N^2; b0 = 3f0/5, b2 = 13f2/5.
"""
import mpmath as mp
import quad
import uplift
import density

KEYS = ['t8_g', 't8_R', 'E_g', 'E_R', 'G2R3', 'B32']


def prefactor():
    b1 = 1 / ((2 * mp.pi)**4 * 9 * 8192)
    return -(b1 / (2 * mp.pi)) * (4 * mp.pi / 7)**(mp.mpf(2) / 5) * (240 * mp.pi**5)**(mp.mpf(1) / 5)


def I0():
    T = density.tables()
    j0 = T['J0']['t8t8R4'] + T['J0']['E'] / 4
    return 32 * mp.pi**4 / 105 * j0 / 27


def radial_slice(B, r, nz=8):
    pr = uplift.Profiles(B, r)
    zs, ws = quad.gauss_legendre(nz)
    tot = {k: mp.mpf(0) for k in KEYS}
    for z, wz in zip(zs, ws):
        o = density.point(pr, z)
        for k in KEYS:
            tot[k] += wz * o[k]
    return tot


def I2(B, nr=30, nz=8, split=None):
    """Gauss-Legendre in w = 1/r on [0, wm] and [wm, 1] (dr = dw/w^2)."""
    split = B.wm if split is None else mp.mpf(split)
    vol = 4 * mp.pi * mp.pi**3
    tot = {k: mp.mpf(0) for k in KEYS}
    for a, b in ((0, split), (split, 1)):
        ws_, ww = quad.gauss_legendre(nr, a, b)
        for w, wt in zip(ws_, ww):
            sl = radial_slice(B, 1 / w, nz)
            for k in KEYS:
                tot[k] += vol * wt / w**2 * sl[k]
    return tot


def coefficients(I2tot):
    C = prefactor()
    f0 = C * I0()
    s2 = (7 / (16 * mp.pi))**2
    f2 = {k: C * v * s2 for k, v in I2tot.items()}
    return f0, f2
