"""radial.py -- the two-derivative thermal BMN branch to order s^2, s = bar mu (g = r_+ = 1).

Santos (arXiv:2610.02305) eq:actionbmn in eq:metricAnsatz / eq:staticparametrisation, w = r_+/r:
    q4 = s P(w) + O(s^3),  (q1, q2, q3) = (1, 1, 0) + s^2 (U1, U2, U3) + O(s^4).
The radial equations (derived in derive(), transcribed below and checked against the derivation):
    EP : w(1-w^7)P'' - (1+6w^7)P' - 4w^6 P = 0
    E1 : -6w^2(1-w^7)U2'' + 21w(3-w^7)U2' + 42U1 - 84U2 + 8w^5P^2 = 0          (variation of q1)
    E2 : -6w^2(1-w^7)U1'' + 3w(3+11w^7)U1' + 105U1 - 210U2
         - 4w^7(1-w^7)P'^2 - 8w^6(1-w^7)PP' - 4w^5(2-w^7)P^2 = 0             (variation of q2)
    E3 : 3w(1-w^7)U3'' - 3(2+5w^7)U3' - 12w^6U3 - 4w^4(1-w^7)P'^2 - 8w^3(1-w^7)PP' + 4w^9P^2 = 0
    C  : -9w(1-w^7)U1' - 63wU2' - 63U1 + 126U2
         - 4w^7(1-w^7)P'^2 - 8w^6(1-w^7)PP' + 4w^12P^2 - 16w^5P^2 = 0        (radial constraint; check only)
Boundary w=0: P(0)=1, U1(0)=U2(0)=0, [w^3]U3 = 4/27 (BMN source; eq:susybc at order s^2).
Horizon w=1: regular power series in (1-w).
Solved by power series at both ends (recursion with the indicial matrix) matched at w_m.
"""
import mpmath as mp
import sympy as sp

# ---------------------------------------------------------------- equations as term lists
# a term: (polynomial coefficients in w as sympy expr, function name, derivative order)
W = sp.Symbol('w')


def _terms():
    w = W
    EP = [(w * (1 - w**7), 'P', 2), (-(1 + 6 * w**7), 'P', 1), (-4 * w**6, 'P', 0)]
    E1 = [(-6 * w**2 * (1 - w**7), 'U2', 2), (21 * w * (3 - w**7), 'U2', 1), (42, 'U1', 0), (-84, 'U2', 0)]
    E1s = [(8 * w**5, 'PP')]
    E2 = [(-6 * w**2 * (1 - w**7), 'U1', 2), (3 * w * (3 + 11 * w**7), 'U1', 1), (105, 'U1', 0), (-210, 'U2', 0)]
    E2s = [(-4 * w**7 * (1 - w**7), 'dPdP'), (-8 * w**6 * (1 - w**7), 'PdP'), (-4 * w**5 * (2 - w**7), 'PP')]
    E3 = [(3 * w * (1 - w**7), 'U3', 2), (-3 * (2 + 5 * w**7), 'U3', 1), (-12 * w**6, 'U3', 0)]
    E3s = [(-4 * w**4 * (1 - w**7), 'dPdP'), (-8 * w**3 * (1 - w**7), 'PdP'), (4 * w**9, 'PP')]
    C = [(-9 * w * (1 - w**7), 'U1', 1), (-63 * w, 'U2', 1), (-63, 'U1', 0), (126, 'U2', 0)]
    Cs = [(-4 * w**7 * (1 - w**7), 'dPdP'), (-8 * w**6 * (1 - w**7), 'PdP'), (4 * w**12 - 16 * w**5, 'PP')]
    return dict(EP=(EP, []), E1=(E1, E1s), E2=(E2, E2s), E3=(E3, E3s), C=(C, Cs))


TERMS = _terms()


def derive():
    """Euler-Lagrange equations of the static reduced Lagrangian (eq:reducedaction) at O(s), O(s^2).
    Returns dict name -> sympy expression in P, U1, U2, U3 (functions of w)."""
    w, s = sp.symbols('w s', positive=True)
    Af, Zf, rf, vf, pf = [sp.Function(n)(w) for n in ('A', 'Z', 'R', 'V', 'F')]
    d = lambda f: -w**2 * sp.diff(f, w)
    V = -sp.Rational(3, 8) * sp.exp(-4 * vf) * rf**sp.Rational(-1, 9) * (
        rf**sp.Rational(2, 3) * (1 + 12 * sp.exp(3 * vf) + 8 * sp.exp(6 * vf)) + 4 * sp.exp(6 * vf) * pf**2)
    Lr = sp.exp(Af - Zf) * (sp.Rational(1, 2) * d(Af) * d(rf) - sp.Rational(9, 8) * rf * d(vf)**2
                            - sp.Rational(1, 2) * sp.exp(6 * vf) * rf**sp.Rational(1, 3) * d(pf)**2) - sp.exp(Af + Zf) * V
    Lw = Lr / w**2
    EL = lambda f: sp.diff(Lw, f) - sp.diff(sp.diff(Lw, f.diff(w)), w)
    q = [sp.Function('q%d' % i)(w) for i in (1, 2, 3, 4)]
    r = 1 / w
    sub = {Af: sp.log(r**7 * (1 - w**7) * q[0]) / 2, Zf: sp.log(q[0] / (1 - w**7)) / 2,
           rf: (r * q[1])**sp.Rational(9, 2), vf: sp.log(1 + w**2 * q[2]), pf: w * q[3]}
    P, U1, U2, U3 = [sp.Function(n)(w) for n in ('P', 'U1', 'U2', 'U3')]
    sub2 = {q[0]: 1 + s**2 * U1, q[1]: 1 + s**2 * U2, q[2]: s**2 * U3, q[3]: s * P}
    out = {}
    Lq = Lw.subs(sub).doit()
    for k, name in enumerate(['E1', 'E2', 'E3', 'EP']):
        e = (sp.diff(Lq, q[k]) - sp.diff(sp.diff(Lq, q[k].diff(w)), w)).subs(sub2).doit()
        order = 1 if name == 'EP' else 2
        out[name] = sp.diff(e, s, order).subs(s, 0) / sp.factorial(order)
    for name, f in (('C', Zf), ('EA', Af)):
        e = EL(f).subs(sub).doit().subs(sub2).doit()
        out[name] = sp.diff(e, s, 2).subs(s, 0) / 2
    return out, (w, P, U1, U2, U3)


# ---------------------------------------------------------------- series machinery
def poly_coeffs(expr, var, shift_to_one=False):
    """Coefficients (list of mpf) of a polynomial in w, in powers of w or of z = 1 - w."""
    e = sp.expand(sp.sympify(expr))
    if shift_to_one:
        z = sp.Symbol('z')
        e = sp.expand(e.subs(var, 1 - z))
        var = z
    p = sp.Poly(e, var)
    deg = p.degree()
    out = [mp.mpf(0)] * (deg + 1)
    for (k,), c in p.terms():
        out[k] = mp.mpf(sp.Rational(c).p) / sp.Rational(c).q
    return out


def series_mul(a, b, N):
    out = [mp.mpf(0)] * N
    for i in range(min(N, len(a))):
        ai = a[i]
        if ai == 0:
            continue
        for j in range(min(N - i, len(b))):
            out[i + j] += ai * b[j]
    return out


def series_der(a):
    return [k * a[k] for k in range(1, len(a))] + [mp.mpf(0)]


class System:
    """Linear ODE system sum_{terms} a(x) y_f^{(j)} = -source, in a local variable x (w or z=1-w)."""

    def __init__(self, eqnames, funcs, at_one):
        self.funcs = funcs
        self.at_one = at_one
        self.eqs = []
        for name in eqnames:
            hom, src = TERMS[name]
            terms = []
            for expr, f, j in hom:
                c = poly_coeffs(expr, W, at_one)
                if at_one and j % 2 == 1:
                    c = [-x for x in c]          # d/dw = -d/dz
                terms.append((c, funcs.index(f), j))
            srcs = [(poly_coeffs(expr, W, at_one), kind) for expr, kind in src]
            dmin = min(k - j for c, f, j in terms for k in range(len(c)) if c[k] != 0)
            self.eqs.append((terms, srcs, dmin))

    @staticmethod
    def ff(n, j):
        out = mp.mpf(1)
        for i in range(j):
            out *= (n - i)
        return out

    def solve(self, N, free, Pser=None):
        """Series coefficients c[f][n], n < N.  free: dict {(f, n): value} for resonant coefficients.
        Pser: series of P in the same variable (for the sources)."""
        m = len(self.funcs)
        c = [[mp.mpf(0)] * N for _ in range(m)]
        src = []
        for terms, srcs, dmin in self.eqs:
            S = [mp.mpf(0)] * (N + 20)
            if srcs:
                P = Pser + [mp.mpf(0)] * (N + 20 - len(Pser))
                dP = series_der(P)
                if self.at_one:
                    dP = [-x for x in dP]
                prods = {'PP': series_mul(P, P, N + 20), 'PdP': series_mul(P, dP, N + 20),
                         'dPdP': series_mul(dP, dP, N + 20)}
                for coef, kind in srcs:
                    S = [a + b for a, b in zip(S, series_mul(coef, prods[kind], N + 20))]
            src.append(S)
        for n in range(N):
            M = mp.matrix(m, m)
            rhs = mp.matrix(m, 1)
            for i, (terms, srcs, dmin) in enumerate(self.eqs):
                order = n + dmin
                val = -src[i][order] if order >= 0 else mp.mpf(0)
                for coef, f, j in terms:
                    for k, a in enumerate(coef):
                        if a == 0:
                            continue
                        nn = order - k + j          # coefficient index contributing at this order
                        if nn < 0 or nn > n:
                            continue
                        fac = a * self.ff(nn, j)
                        if nn == n:
                            M[i, f] += fac
                        else:
                            val -= fac * c[f][nn]
                rhs[i] = val
            fixed = [f for f in range(m) if (self.funcs[f], n) in free]
            for f in fixed:
                c[f][n] = mp.mpf(free[(self.funcs[f], n)])
                for i in range(m):
                    rhs[i] -= M[i, f] * c[f][n]
                    M[i, f] = 0
            rest = [f for f in range(m) if f not in fixed]
            if not rest:
                res = max(abs(rhs[i]) for i in range(m))
                if res > mp.mpf(10)**(-mp.mp.dps // 2):
                    raise ValueError('inconsistent at n=%d (log term needed?) res=%s' % (n, mp.nstr(res, 5)))
                continue
            Ms = mp.matrix([[M[i, f] for f in rest] for i in range(m)])
            if m == len(rest):
                if abs(mp.det(Ms)) < mp.mpf(10)**(-mp.mp.dps // 2):
                    raise ValueError('resonance at n=%d without free data' % n)
                x = mp.lu_solve(Ms, rhs)
            else:
                x = mp.qr_solve(Ms, rhs)[0]
                resid = Ms * x - rhs
                if mp.norm(resid) > mp.mpf(10)**(-mp.mp.dps // 2):
                    raise ValueError('inconsistent at n=%d' % n)
            for k, f in enumerate(rest):
                c[f][n] = x[k]
        return c


def evalser(c, x, d=0):
    """Value of the d-th derivative of sum c_n x^n."""
    tot = mp.mpf(0)
    for n in range(len(c) - 1, d - 1, -1):
        tot = tot * x + c[n] * System.ff(n, d)
    return tot


# ---------------------------------------------------------------- the branch to order s^2
def a2_exact():
    G = mp.gamma
    t = lambda k: mp.mpf(k) / 7
    return -G(t(5)) * G(t(3)) * G(t(6)) / (G(t(1)) * G(t(4)) * G(t(9)))


def P_exact(w):
    t = lambda k: mp.mpf(k) / 7
    return mp.hyp2f1(t(1), t(4), t(5), w**7) + a2_exact() * w**2 * mp.hyp2f1(t(3), t(6), t(9), w**7)


class Branch:
    """Series solutions at w=0 (boundary) and z=1-w=0 (horizon), matched at wm."""

    def __init__(self, N=260, wm=mp.mpf('0.535'), a3=mp.mpf(4) / 27):
        self.N, self.wm = N, mp.mpf(wm)
        zm = 1 - self.wm
        # P: boundary c0=1, c2 free; horizon c0 free
        SP0 = System(['EP'], ['P'], False)
        SP1 = System(['EP'], ['P'], True)
        b0 = [SP0.solve(N, {('P', 0): 1, ('P', 2): 0})[0], SP0.solve(N, {('P', 0): 0, ('P', 2): 1})[0]]
        h0 = SP1.solve(N, {('P', 0): 1})[0]
        # match value and derivative: b0[0] + a2 b0[1] = B h0  (derivative sign handled by dz = -dw)
        Mx = mp.matrix([[evalser(b0[1], self.wm), -evalser(h0, zm)],
                        [evalser(b0[1], self.wm, 1), evalser(h0, zm, 1)]])
        rhs = mp.matrix([-evalser(b0[0], self.wm), -evalser(b0[0], self.wm, 1)])
        a2, B = mp.lu_solve(Mx, rhs)
        self.a2, self.Bh = a2, B
        self.P0 = [x + a2 * y for x, y in zip(b0[0], b0[1])]
        self.P1 = [B * x for x in h0]
        # U3: boundary c0 free (a30), c3 = a3; horizon c0 free
        S30 = System(['E3'], ['U3'], False)
        S31 = System(['E3'], ['U3'], True)
        part0 = S30.solve(N, {('U3', 0): 0, ('U3', 3): a3}, self.P0)[0]
        hom0 = System(['E3'], ['U3'], False)
        hom0.eqs = [(t, [], d) for t, s_, d in hom0.eqs]
        homA = hom0.solve(N, {('U3', 0): 1, ('U3', 3): 0})[0]
        part1 = S31.solve(N, {('U3', 0): 0}, self.P1)[0]
        hom1 = System(['E3'], ['U3'], True)
        hom1.eqs = [(t, [], d) for t, s_, d in hom1.eqs]
        homB = hom1.solve(N, {('U3', 0): 1})[0]
        Mx = mp.matrix([[evalser(homA, self.wm), -evalser(homB, zm)],
                        [evalser(homA, self.wm, 1), evalser(homB, zm, 1)]])
        rhs = mp.matrix([evalser(part1, zm) - evalser(part0, self.wm),
                         -evalser(part1, zm, 1) - evalser(part0, self.wm, 1)])
        a30, b30 = mp.lu_solve(Mx, rhs)
        self.a30, self.b30 = a30, b30
        self.U3_0 = [x + a30 * y for x, y in zip(part0, homA)]
        self.U3_1 = [x + b30 * y for x, y in zip(part1, homB)]
        # U1, U2 from E1, E2: boundary U1(0)=U2(0)=0, free c7 of U2 (resonance at n=7); horizon c0, c0 free
        F = ['U1', 'U2']
        S0 = System(['E1', 'E2'], F, False)
        S1 = System(['E1', 'E2'], F, True)
        Sh0 = System(['E1', 'E2'], F, False)
        Sh0.eqs = [(t, [], d) for t, s_, d in Sh0.eqs]
        Sh1 = System(['E1', 'E2'], F, True)
        Sh1.eqs = [(t, [], d) for t, s_, d in Sh1.eqs]
        fz0 = {('U1', 0): 0, ('U2', 0): 0}
        p0 = S0.solve(N, {**fz0, ('U2', 7): 0}, self.P0)
        k7 = Sh0.solve(N, {**fz0, ('U2', 7): 1})
        p1 = S1.solve(N, {('U1', 0): 0, ('U2', 0): 0}, self.P1)
        hA = Sh1.solve(N, {('U1', 0): 1, ('U2', 0): 0})
        hB = Sh1.solve(N, {('U1', 0): 0, ('U2', 0): 1})
        rows, rhs = [], []
        for f in range(2):
            for dd in range(2):
                sg = (-1)**dd
                rows.append([evalser(k7[f], self.wm, dd), -sg * evalser(hA[f], zm, dd), -sg * evalser(hB[f], zm, dd)])
                rhs.append(sg * evalser(p1[f], zm, dd) - evalser(p0[f], self.wm, dd))
        Mx = mp.matrix(rows)
        x, res = mp.qr_solve(Mx, mp.matrix(rhs))
        self.match_residual_U12 = res
        c7, bA, bB = x
        self.c7, self.b1, self.b2 = c7, bA, bB
        self.U_0 = [[p + c7 * k for p, k in zip(p0[f], k7[f])] for f in range(2)]
        self.U_1 = [[p + bA * a + bB * b for p, a, b in zip(p1[f], hA[f], hB[f])] for f in range(2)]

    # ------------------------------------------------------------ evaluation anywhere on [0,1]
    def _pick(self, w):
        return w <= self.wm

    def P(self, w, d=0):
        if self._pick(w):
            return evalser(self.P0, w, d)
        return (-1)**d * evalser(self.P1, 1 - w, d)

    def U(self, k, w, d=0):
        """k = 1, 2, 3."""
        if k == 3:
            return evalser(self.U3_0, w, d) if self._pick(w) else (-1)**d * evalser(self.U3_1, 1 - w, d)
        f = k - 1
        return evalser(self.U_0[f], w, d) if self._pick(w) else (-1)**d * evalser(self.U_1[f], 1 - w, d)

    def residual(self, name, w):
        """Residual of a radial equation at w (using whichever series)."""
        hom, src = TERMS[name]
        val = mp.mpf(0)
        get = {'P': lambda d: self.P(w, d), 'U1': lambda d: self.U(1, w, d), 'U2': lambda d: self.U(2, w, d),
               'U3': lambda d: self.U(3, w, d)}
        for expr, f, j in hom:
            val += _peval(expr, w) * get[f](j)
        P, dP = self.P(w), self.P(w, 1)
        prods = {'PP': P * P, 'PdP': P * dP, 'dPdP': dP * dP}
        for expr, kind in src:
            val += _peval(expr, w) * prods[kind]
        return val


def _peval(expr, w):
    c = poly_coeffs(expr, W)
    tot = mp.mpf(0)
    for a in reversed(c):
        tot = tot * w + a
    return tot
