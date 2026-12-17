"""geom.py -- frame curvature and connection of a doubly warped product (symbolic part, generic).

Base (4d) metric in coordinates x = (T, Y, r, z):
    ds_4^2 = -e^{2 al} dT^2 + e^{2 be} (dY + nu dT)^2 + e^{2 m1} dr^2 + e^{2 m2} dz^2,
al, be, nu, m1, m2 functions of (r, z).  Base frame E^0 = e^al dT, E^Y = e^be (dY + nu dT),
E^1 = e^m1 dr, E^2 = e^m2 dz; base frame indices ordered (0, 1, 2, Y) -> 11d indices (0, 1, 2, 10).
The 11d metric is ds_4^2 + e^{2 sg} dOmega_2^2 + e^{2 ta} dOmega_5^2 with sg, ta functions of (r, z);
11d frame indices: 3, 4 on S^2, 5..9 on S^5.

Exports, as lambdified functions of the jet data (value and partials of every function):
    base_riemann(d)   -> dict {(A,B,C,D): value} (base frame, lower indices, all components)
    base_hessian(d, f)-> 4x4 frame Hessian of a scalar f(r,z) and its frame gradient
    base_connection(d)-> omega[A][B][C] = omega^A_B(E_C)   (nabla_{E_C} E_B = omega^A_B(E_C) E_A)
Partials are passed as d['al'] = (v, r, z, rr, rz, zz) etc.
"""
import functools
import sympy as sp

NAMES = ['al', 'be', 'nu', 'm1', 'm2']
BASE_IDX = [0, 1, 2, 10]          # base frame index -> 11d index


@functools.lru_cache(maxsize=None)
def _symbolic():
    T, Y, r, z = sp.symbols('T Y r z')
    X = [T, Y, r, z]
    F = {n: sp.Function(n)(r, z) for n in NAMES}
    al, be, nu, m1, m2 = [F[n] for n in NAMES]
    g = sp.zeros(4, 4)
    g[0, 0] = -sp.exp(2 * al) + sp.exp(2 * be) * nu**2
    g[0, 1] = g[1, 0] = sp.exp(2 * be) * nu
    g[1, 1] = sp.exp(2 * be)
    g[2, 2] = sp.exp(2 * m1)
    g[3, 3] = sp.exp(2 * m2)
    gi = sp.simplify(g.inv())
    Gam = [[[sp.simplify(sum(gi[l, k] * (sp.diff(g[k, i], X[j]) + sp.diff(g[k, j], X[i]) - sp.diff(g[i, j], X[k]))
                             for k in range(4)) / 2) for j in range(4)] for i in range(4)] for l in range(4)]
    # vielbein E^a_mu (rows a in order 0,1,2,Y) and inverse E_a^mu
    E = sp.zeros(4, 4)
    E[0, 0] = sp.exp(al)
    E[1, 2] = sp.exp(m1)
    E[2, 3] = sp.exp(m2)
    E[3, 0] = sp.exp(be) * nu
    E[3, 1] = sp.exp(be)
    Ei = sp.simplify(E.inv())            # Ei[mu, a] = E_a^mu
    # Riemann R^l_{i j k} = d_j Gam^l_{k i} - d_k Gam^l_{j i} + Gam^l_{j m} Gam^m_{k i} - Gam^l_{k m} Gam^m_{j i}
    # (convention R^a_{bcd} = d_c Gam^a_{db} - ..., so that a sphere has positive curvature)
    def Rup(l, i, j, k):
        e = sp.diff(Gam[l][k][i], X[j]) - sp.diff(Gam[l][j][i], X[k])
        e += sum(Gam[l][j][m] * Gam[m][k][i] - Gam[l][k][m] * Gam[m][j][i] for m in range(4))
        return e
    Rlow = {}
    for i in range(4):
        for j in range(4):
            for k in range(4):
                for l in range(4):
                    if i < j or k < l or (i, j) > (k, l):
                        pass
    Rc = [[[[None] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for i in range(4):
        for j in range(4):
            for k in range(4):
                for l in range(4):
                    if i < j and k < l:
                        Rc[i][j][k][l] = sum(g[i, m] * Rup(m, j, k, l) for m in range(4))
    def Rcoord(i, j, k, l):
        s = 1
        if i == j or k == l:
            return 0
        if i > j:
            i, j, s = j, i, -s
        if k > l:
            k, l, s = l, k, -s
        return s * Rc[i][j][k][l]
    Rf = {}
    for a in range(4):
        for b in range(a + 1, 4):
            for c in range(4):
                for d in range(c + 1, 4):
                    if (a, b) > (c, d):
                        continue
                    e = 0
                    for i in range(4):
                        if Ei[i, a] == 0:
                            continue
                        for j in range(4):
                            if Ei[j, b] == 0:
                                continue
                            for k in range(4):
                                if Ei[k, c] == 0:
                                    continue
                                for l in range(4):
                                    if Ei[l, d] == 0:
                                        continue
                                    e += Ei[i, a] * Ei[j, b] * Ei[k, c] * Ei[l, d] * Rcoord(i, j, k, l)
                    Rf[(a, b, c, d)] = e
    # Hessian of a scalar f(r, z) in the frame, and its frame gradient
    fs = sp.Function('f')(r, z)
    H = sp.zeros(4, 4)
    for a in range(4):
        for b in range(4):
            e = 0
            for i in range(4):
                for j in range(4):
                    if Ei[i, a] == 0 or Ei[j, b] == 0:
                        continue
                    e += Ei[i, a] * Ei[j, b] * (sp.diff(fs, X[i], X[j]) - sum(Gam[l][i][j] * sp.diff(fs, X[l]) for l in range(4)))
            H[a, b] = e
    grad = [sum(Ei[i, a] * sp.diff(fs, X[i]) for i in range(4)) for a in range(4)]
    # spin connection omega^A_B(E_C) = E^A_mu E_C^nu (d_nu E_B^mu + Gam^mu_{nu la} E_B^la)
    om = [[[sum(E[A, m] * sum(Ei[n, C] * (sp.diff(Ei[m, B], X[n]) + sum(Gam[m][n][la] * Ei[la, B] for la in range(4)))
                                  for n in range(4)) for m in range(4)) for C in range(4)] for B in range(4)] for A in range(4)]
    # replace derivatives by symbols
    syms = {}
    rep = {}
    for n in NAMES + ['f']:
        fn = fs if n == 'f' else F[n]
        vals = [sp.Symbol(n + '_' + t) for t in ('v', 'r', 'z', 'rr', 'rz', 'zz')]
        syms[n] = vals
        rep[sp.Derivative(fn, r, r)] = vals[3]
        rep[sp.Derivative(fn, r, z)] = vals[4]
        rep[sp.Derivative(fn, z, r)] = vals[4]
        rep[sp.Derivative(fn, z, z)] = vals[5]
        rep[sp.Derivative(fn, r)] = vals[1]
        rep[sp.Derivative(fn, z)] = vals[2]
    rep2 = {(fs if n == 'f' else F[n]): syms[n][0] for n in NAMES + ['f']}
    def clean(e):
        e = sp.sympify(e).subs(rep).subs(rep2)
        return e
    Rf = {k: clean(v) for k, v in Rf.items()}
    H = [[clean(H[a, b]) for b in range(4)] for a in range(4)]
    grad = [clean(x) for x in grad]
    om = [[[clean(om[A][B][C]) for C in range(4)] for B in range(4)] for A in range(4)]
    args = [s for n in NAMES for s in syms[n]]
    fargs = syms['f']
    return Rf, H, grad, om, args, fargs


@functools.lru_cache(maxsize=None)
def _lambdas():
    Rf, H, grad, om, args, fargs = _symbolic()
    keys = sorted(Rf)
    fR = sp.lambdify(args, [Rf[k] for k in keys], modules=[{'exp': _exp}, 'mpmath'], cse=True)
    fH = sp.lambdify(args + fargs, [H[a][b] for a in range(4) for b in range(4)] + grad,
                     modules=[{'exp': _exp}, 'mpmath'], cse=True)
    fo = sp.lambdify(args, [om[A][B][C] for A in range(4) for B in range(4) for C in range(4)],
                     modules=[{'exp': _exp}, 'mpmath'], cse=True)
    return keys, fR, fH, fo


def _exp(x):
    from dual import dexp
    return dexp(x)


def _flat(d):
    return [x for n in NAMES for x in d[n]]


def base_riemann(d):
    """All base frame components R_{ABCD} (A<B, C<D, (A,B)<=(C,D)); values in base indexing 0..3 (3 = Y)."""
    keys, fR, fH, fo = _lambdas()
    vals = fR(*_flat(d))
    out = {}
    for (a, b, c, dd), v in zip(keys, vals):
        for (p, q, s1) in ((a, b, 1), (b, a, -1)):
            for (u, t, s2) in ((c, dd, 1), (dd, c, -1)):
                out[(p, q, u, t)] = s1 * s2 * v
                out[(u, t, p, q)] = s1 * s2 * v
    return out


def base_hessian(d, f):
    keys, fR, fH, fo = _lambdas()
    vals = fH(*(_flat(d) + list(f)))
    H = [[vals[4 * a + b] for b in range(4)] for a in range(4)]
    grad = vals[16:20]
    return H, grad


def base_connection(d):
    keys, fR, fH, fo = _lambdas()
    vals = fo(*_flat(d))
    return [[[vals[16 * A + 4 * B + C] for C in range(4)] for B in range(4)] for A in range(4)]
