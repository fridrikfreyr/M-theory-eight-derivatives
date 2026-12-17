"""so4.py -- the explicit eleven-dimensional uplift of the Freedman-Pufu saddle (c,0,0).

Source: Gautason, Giangreco M. Puletti, van Muiden, arXiv:2304.12340v4, appendix C (`11DsolsandSU3`,
source file instantonsandholo.tex:1438-1459), in units L = 1 (L^3 = N pi lp^3/sqrt(2 lambda)):
    ds^2 = (Y1 Y2)^{1/3} [ ds^2(EAdS4) + 4 dth^2 + cos^2 th / Y1 ds^2(S3_1) + sin^2 th / Y2 ds^2(S3_2) ],
    A3   = -i [ 3 U vol(S3) -/+ cG/cosh^2(rho/2) ( cos^4 th / Y1 vol(S3_1) + sin^4 th / Y2 vol(S3_2) ) ],
    Y1 = 1 + cG cos^2 th / cosh^2(rho/2),  Y2 = 1 - cG sin^2 th / cosh^2(rho/2),
    U  = (1/12)( -9 cosh rho + cosh 3 rho + 16 cG cos 2th sinh^4(rho/2) ),
with ds^2(EAdS4) = d rho^2 + sinh^2 rho dOmega_3.  cG is the paper's parameter ("c" there); its relation to the FP
constant c1 and to the R-charge shift is derived in so4_dictionary (check_so4.py), not assumed.
Here r = tanh(rho/2), u = 1 - r^2 = 1/cosh^2(rho/2).  ds^2(S3_i) has radius R3 (round limit needs R3 = 2, tested),
vol(S3_i) is kappa times the unit-sphere volume form (kappa fixed by the field equations, tested).

Frame (orthonormal, Euclidean): 0 = rho-hat, 1-3 = AdS S^3, 4 = theta-hat, 5-7 = S3_1, 8-10 = S3_2; each S^3 carries a
left-invariant frame e = sigma/2 of the unit sphere, de^1 = -2 e^2 ^ e^3 (cyclic).
"""
import itertools

import sympy as sp

from frame import Frame, form_components

r, th, cG = sp.symbols('r theta c_G', real=True)
I = sp.I
D = 11
FIB = [(1, 2, 3), (5, 6, 7), (8, 9, 10)]


def background(R3=2, kappa=8, s1=1, s2=1, branch=1):
    """Return dict with metric functions, frame, Riemann, G, nabla G (sympy) for the given conventions.
    branch = +1 is the upper sign of 2304.12340 (-/+ -> -), s1, s2 extra orientation signs of the two internal forms."""
    u = 1 - r**2
    x = sp.cos(th)**2
    Y1 = 1 + cG * u * x
    Y2 = 1 - cG * u * (1 - x)
    W = (Y1 * Y2)**sp.Rational(1, 3)
    sW = sp.sqrt(W)
    a = 2 * sW / u                       # e^0 = a dr   (d rho = 2 dr/(1 - r^2))
    b = 2 * sW                           # e^4 = b dth
    f0 = sW * 2 * r / u                  # sinh rho = 2r/(1-r^2)
    f1 = sW * R3 * sp.cos(th) / sp.sqrt(Y1)
    f2 = sW * R3 * sp.sin(th) / sp.sqrt(Y2)
    fs = [f0, f1, f2]
    coshrho = (1 + r**2) / u
    sinh2half = r**2 / u
    U = (-9 * coshrho + 4 * coshrho**3 - 3 * coshrho + 16 * cG * sp.cos(2 * th) * sinh2half**2) / 12  # cosh3x = 4c^3-3c

    def E0(f):
        return sp.diff(f, r) / a

    def E4(f):
        return sp.diff(f, th) / b

    zero = lambda f: 0
    deriv = [E0] + [zero] * 3 + [E4] + [zero] * 6
    C = {0: {(0, 4): -sp.diff(a, th) / (a * b)}, 4: {(0, 4): sp.diff(b, r) / (a * b)}}
    for (p, q, s), f in zip(FIB, fs):
        for (i, j, k) in ((p, q, s), (q, s, p), (s, p, q)):
            dd = C.setdefault(i, {})
            dd[(0, i)] = E0(f) / f
            dd[(4, i)] = E4(f) / f
            # de^i = -(2/f) e^j ^ e^k  (cyclic)
            if j < k:
                dd[(j, k)] = -2 / f
            else:
                dd[(k, j)] = 2 / f
    fr = Frame(D, deriv, C)
    P0 = -3 * I * U
    P1 = branch * s1 * I * kappa * cG * u * sp.cos(th)**4 / Y1
    P2 = branch * s2 * I * kappa * cG * u * sp.sin(th)**4 / Y2
    Gc = {}
    for (p, q, s), f, P in zip(FIB, fs, (P0, P1, P2)):
        Gc[(0, p, q, s)] = E0(P) / f**3
        Gc[(4, p, q, s)] = E4(P) / f**3
    Gc = {k: v for k, v in Gc.items() if v != 0}
    G = form_components(Gc, 4)
    from frame import perm_sign
    Gc = {tuple(sorted(k)): perm_sign(k) * v for k, v in Gc.items()}      # sorted keys for G ^ G
    return dict(frame=fr, G=G, Gsorted=Gc, W=W, Y1=Y1, Y2=Y2, U=U, fs=fs, a=a, b=b,
                A3=(P0, P1, P2), sqrtg=a * b * f0**3 * f1**3 * f2**3)


def eom(bg, R, DG, sigma=1):
    """Euclidean field equations (continued from the Lorentzian ones of app:conventions):
       Einstein  R_ab - (1/12) G_acde G_bcde + (1/144) delta_ab G^2 = 0
       Maxwell   nabla_a G_abcd - (i sigma/1152) eps_{bcd a1..a8} G_{a1..a4} G_{a5..a8} = 0,
    eps_{0 1 .. 10} = +1 for the frame order, sigma = +-1 the orientation choice.  Returns dicts of residuals."""
    G = bg['G']
    Ric = {}
    for a, b in itertools.product(range(D), repeat=2):
        v = sum(R.get((c, a, c, b), 0) for c in range(D))
        if v != 0:
            Ric[(a, b)] = v
    G2 = sum(v * v for v in G.values())
    ein = {}
    for a, b in itertools.product(range(D), repeat=2):
        GG = 0
        for idx, v in G.items():
            if idx[0] == a:
                w = G.get((b,) + idx[1:], 0)
                if w != 0:
                    GG += v * w
        val = Ric.get((a, b), 0) - GG / 12 + (G2 / 144 if a == b else 0)
        if val != 0:
            ein[(a, b)] = val
    # G ^ G on sorted 8-sets
    Gs = bg['Gsorted']
    GG8 = {}
    from frame import perm_sign
    for s1_, v1 in Gs.items():
        for s2_, v2 in Gs.items():
            if set(s1_) & set(s2_):
                continue
            s = tuple(sorted(s1_ + s2_))
            GG8[s] = GG8.get(s, 0) + perm_sign(s1_ + s2_) * v1 * v2
    mx = {}
    for b, c, d in itertools.combinations(range(D), 3):
        div = sum(DG.get((a, a, b, c, d), 0) for a in range(D))
        rest = tuple(sorted(set(range(D)) - {b, c, d}))
        # eps_{bcd a1..a8} G_{a1..a4} G_{a5..a8} = sum over orderings = 4!4! * (G^G)_{rest}/(4!4!) * 8!/(...):
        # with G = (1/4!) G_{..} e^...,  (G^G)_{rest} as computed = sum over splits of sorted parts with signs,
        # and eps contraction over all orderings of the 8-set gives 4! 4! (G^G)_rest
        rhs = I * sigma * perm_sign((b, c, d) + rest) * 576 * GG8.get(rest, 0) / 1152
        val = div - rhs
        if val != 0:
            mx[(b, c, d)] = val
    return ein, mx
