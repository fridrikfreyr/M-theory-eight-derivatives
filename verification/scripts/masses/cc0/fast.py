"""fast.py -- compact frame expressions for the cohomogeneity-two ansatz of so4.py with abstract functions.

The Cartan computation of frame.py is run once with abstract functions a, b, f0, f1, f2 (metric) and P0, P1, P2
(potential coefficients of the unit-sphere volume forms) of (r, theta).  The resulting R, G, nabla G are lambdified
in the jets of these eight functions (values and derivatives up to second order), which are evaluated from the explicit
solution separately.  Same conventions as so4.py (the explicit expressions are substituted in check_so4.py and compared
with so4.background() exactly).
"""
import itertools

import sympy as sp

from frame import Frame, form_components, perm_sign

r, th = sp.symbols('r theta', real=True)
D = 11
FIB = [(1, 2, 3), (5, 6, 7), (8, 9, 10)]
NAMES = ['a', 'b', 'f0', 'f1', 'f2', 'P0', 'P1', 'P2']
FUN = {n: sp.Function(n)(r, th) for n in NAMES}


def abstract():
    a, b = FUN['a'], FUN['b']
    fs = [FUN['f0'], FUN['f1'], FUN['f2']]
    Ps = [FUN['P0'], FUN['P1'], FUN['P2']]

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
            if j < k:
                dd[(j, k)] = -2 / f
            else:
                dd[(k, j)] = 2 / f
    fr = Frame(D, deriv, C)
    Gc = {}
    for (p, q, s), f, P in zip(FIB, fs, Ps):
        Gc[(0, p, q, s)] = E0(P) / f**3
        Gc[(4, p, q, s)] = E4(P) / f**3
    G = form_components(Gc, 4)
    R = fr.riemann()
    DG = fr.nabla(G, 4)
    return R, G, DG, fr


def jet_symbols():
    """symbols for the jets: name, name_r, name_t, name_rr, name_rt, name_tt"""
    out = {}
    for n in NAMES:
        f = FUN[n]
        out[f] = sp.Symbol(n)
        out[sp.diff(f, r)] = sp.Symbol(n + '_r')
        out[sp.diff(f, th)] = sp.Symbol(n + '_t')
        out[sp.diff(f, r, 2)] = sp.Symbol(n + '_rr')
        out[sp.diff(f, r, th)] = sp.Symbol(n + '_rt')
        out[sp.diff(f, th, 2)] = sp.Symbol(n + '_tt')
    return out


def compiled(module='numpy'):
    R, G, DG, fr = abstract()
    js = jet_symbols()
    order = sorted(js.items(), key=lambda kv: -len(str(kv[0])))      # derivatives before functions
    def sub(e):
        for k, v in order:
            e = e.subs(k, v)
        return e
    args = [js[k] for k in js]
    out = {}
    for name, T in (('R', R), ('G', G), ('D', DG)):
        keys = list(T)
        exprs = [sub(T[k]) for k in keys]
        out[name] = (keys, sp.lambdify(args, exprs, module, cse=True))
    return out, args


def explicit_jets(R3=2, kappa=8, branch=1, s1=1, s2=1):
    """sympy expressions (of r, theta, cG) for the 48 jet symbols of the (c,0,0) solution (so4.py conventions)."""
    cG = sp.Symbol('c_G', real=True)
    u = 1 - r**2
    x = sp.cos(th)**2
    Y1 = 1 + cG * u * x
    Y2 = 1 - cG * u * (1 - x)
    W = (Y1 * Y2)**sp.Rational(1, 3)
    sW = sp.sqrt(W)
    coshrho = (1 + r**2) / u
    sinh2half = r**2 / u
    U = (-9 * coshrho + 4 * coshrho**3 - 3 * coshrho + 16 * cG * sp.cos(2 * th) * sinh2half**2) / 12
    expl = {'a': 2 * sW / u, 'b': 2 * sW, 'f0': sW * 2 * r / u, 'f1': sW * R3 * sp.cos(th) / sp.sqrt(Y1),
            'f2': sW * R3 * sp.sin(th) / sp.sqrt(Y2), 'P0': -3 * sp.I * U,
            'P1': branch * s1 * sp.I * kappa * cG * u * sp.cos(th)**4 / Y1,
            'P2': branch * s2 * sp.I * kappa * cG * u * sp.sin(th)**4 / Y2}
    jets = {}
    for n, e in expl.items():
        jets[n] = e
        jets[n + '_r'] = sp.diff(e, r)
        jets[n + '_t'] = sp.diff(e, th)
        jets[n + '_rr'] = sp.diff(e, r, 2)
        jets[n + '_rt'] = sp.diff(e, r, th)
        jets[n + '_tt'] = sp.diff(e, th, 2)
    return jets, cG, expl
