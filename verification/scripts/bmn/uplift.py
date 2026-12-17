"""uplift.py -- the eleven-dimensional fields of the thermal branch at a point, to order s^2 (g = r_+ = 1).

Uplift of Santos arXiv:2610.02305, eq:S8coordinates, eq:DeltaF, eq:11dmetric, eq:Dpsi, eq:omegauplift,
eq:11dthreeform, eq:A1uplift, written in T = t - psi, Y = psi (so that at s = 0 the metric is
Schwarzschild_10 x R with static frame).  The metric is even in s and needs only eps = s^2 (Dual numbers);
C is odd and is needed at order s on the background.

Frame indices (11d): 0 = T, 1 = r, 2 = zeta, 3,4 = S^2, 5..9 = S^5, 10 = Y.  eta = diag(-1, +1, ...).
"""
import mpmath as mp
from dual import Dual
from jets import Jet, jlog
import geom

ETA = [-1] + [1] * 10
S2 = [3, 4]
S5 = [5, 6, 7, 8, 9]
BASE = [0, 1, 2, 10]


def eta(i):
    return -1 if i == 0 else 1


class Profiles:
    """Values and w-derivatives (orders 0..3) of P, U1, U2, U3 at w = 1/r, and the three integrals that carry
    the integration constants of the uplift, all fixed by regularity at the horizon r = 1:
        K3 = [omega_3]_eps(r) = int_1^r 7 r'^6 [5/2 U2 + U1 - 10/7 w^2 U3 + 4/7 w^5 P^2] dr'
        K6 = [omega_6]_eps(r) = int_1^r 7 r'^6 [5/2 U2 + U1 + 5/7 w^2 U3] dr'
        a1 = [A_1]_s(r)       = int_1^r 2 r'^2 P dr'
    (omega_3(1) = omega_6(1): a Killing horizon; A_1(1) = 0: C_T vanishes on the horizon; a common shift of
    omega is the coordinate change psi -> psi + c t and does not change any scalar).
    shift = (dK, da) adds constants to K3 - K6 and to a1, for the controls."""

    def __init__(self, branch, r, shift=(0, 0)):
        r = mp.mpf(r)
        self.r = r
        self.w = 1 / r
        self.P = [branch.P(self.w, d) for d in range(4)]
        self.U = {k: [branch.U(k, self.w, d) for d in range(4)] for k in (1, 2, 3)}
        b3 = lambda x: 7 * x**6 * (mp.mpf(5) / 2 * branch.U(2, 1 / x) + branch.U(1, 1 / x)
                                   - mp.mpf(10) / 7 * x**-2 * branch.U(3, 1 / x) + mp.mpf(4) / 7 * x**-5 * branch.P(1 / x)**2)
        b6 = lambda x: 7 * x**6 * (mp.mpf(5) / 2 * branch.U(2, 1 / x) + branch.U(1, 1 / x)
                                   + mp.mpf(5) / 7 * x**-2 * branch.U(3, 1 / x))
        ba = lambda x: 2 * x**2 * branch.P(1 / x)
        self.K3 = mp.quad(b3, [1, r]) + shift[0]
        self.K6 = mp.quad(b6, [1, r])
        self.a1 = mp.quad(ba, [1, r]) + shift[1]
        self.dK3, self.dK6 = b3(r), b6(r)


def _compose_w(F, dw):
    """Jet of F(w(r)) from the w-derivatives F[0..2] and dw = w(r0+dr) - w0 (a pure dr jet)."""
    return Jet.const(F[0]) + dw * F[1] + dw * dw * (F[2] / 2)


def fields(pr, r0, z0, sval=None):
    """Return a dict of jets: base functions al, be, nu, m1, m2, fiber sg, ta, and sqrt(-g) (value)."""
    r0 = mp.mpf(r0)
    w0 = 1 / r0
    rJ = Jet([r0, 1])
    wJ = Jet([w0, -w0**2, 0, w0**3])
    zJ = Jet([mp.mpf(z0), 0, 1])
    dw = wJ - w0
    # eps = s^2 as a Dual infinitesimal, or (sval given) the truncated metric at a finite s, for the
    # finite-difference control of the linearisation
    if sval is None:
        eps = lambda F: [Dual(0, x) for x in F]
        e1 = lambda a, b: Dual(a, b)
    else:
        s2 = mp.mpf(sval)**2
        eps = lambda F: [s2 * x for x in F]
        e1 = lambda a, b: a + s2 * b
    q1 = 1 + _compose_w(eps(pr.U[1]), dw)
    q2 = 1 + _compose_w(eps(pr.U[2]), dw)
    q3 = _compose_w(eps(pr.U[3]), dw)
    P2 = [pr.P[0]**2, 2 * pr.P[0] * pr.P[1], 2 * (pr.P[1]**2 + pr.P[0] * pr.P[2])]
    q4sq = _compose_w(eps(P2), dw)                      # q4^2 = s^2 P^2
    one = Dual(1)
    e2A = rJ**7 * (1 - wJ**7) * q1
    e2Z = q1 / (1 - wJ**7)
    rho = (rJ * q2)**mp.mpf(4.5)
    ev = 1 + wJ * wJ * q3
    v = jlog(ev)
    phi2 = wJ * wJ * q4sq
    z2 = zJ * zJ
    Delta = z2 * ev**(-2) + (1 - z2) * ev
    H = 1 + 4 * z2 * ev**4 * phi2 / (rho**(mp.mpf(2) / 3) * Delta)
    e2g = rho**(-mp.mpf(14) / 9) / (Delta * H**(mp.mpf(2) / 3))
    eAZ = (e2A * e2Z)**mp.mpf(0.5)
    W3r = rho**(mp.mpf(5) / 9) * (ev**(-4) + 6 * ev**(-1) + 4 * ev**2 * rho**(-mp.mpf(2) / 3) * phi2) * eAZ
    W6r = rho**(mp.mpf(5) / 9) * (4 * ev**2 + 3 * ev**(-1)) * eAZ
    W3 = Jet.const(e1(r0**7 - 1, pr.K3)) + W3r.shift_dr()
    W6 = Jet.const(e1(r0**7 - 1, pr.K6)) + W6r.shift_dr()
    Om = z2 * W3 + (1 - z2) * W6
    gtt = -Delta * H**(mp.mpf(1) / 3) * e2A + e2g * Om * Om
    gtp = e2g * Om
    gpp = e2g
    gYY = gtt + 2 * gtp + gpp
    gTY = gtt + gtp
    gTT = gtt
    N2 = -(gTT * gYY - gTY * gTY) / gYY
    out = {}
    out['al'] = jlog(N2) * mp.mpf(0.5)
    out['be'] = jlog(gYY) * mp.mpf(0.5)
    out['nu'] = gTY / gYY
    out['m1'] = jlog(Delta * H**(mp.mpf(1) / 3) * e2Z) * mp.mpf(0.5)
    out['m2'] = jlog(rho**(mp.mpf(4) / 9) * H**(mp.mpf(1) / 3) * ev * Delta / (1 - z2)) * mp.mpf(0.5)
    out['sg'] = jlog(rho**(mp.mpf(4) / 9) * H**(-mp.mpf(2) / 3) * ev**2 * z2) * mp.mpf(0.5)
    out['ta'] = jlog(rho**(mp.mpf(4) / 9) * H**(mp.mpf(1) / 3) * ev**(-1) * (1 - z2)) * mp.mpf(0.5)
    out['_W3r'], out['_W6r'] = W3r, W6r
    return out


def _dual(x):
    return x if isinstance(x, Dual) else Dual(x)


def riemann(F):
    """11d frame Riemann (dict, all nonzero components) from the jets F; values Dual."""
    d = {n: [_dual(x) for x in F[n].partials()] for n in geom.NAMES}
    Rb = geom.base_riemann(d)
    R = {}
    for (a, b, c, e), v in Rb.items():
        R[(BASE[a], BASE[b], BASE[c], BASE[e])] = v
    Hs, gs = geom.base_hessian(d, [_dual(x) for x in F['sg'].partials()])
    Ht, gt = geom.base_hessian(d, [_dual(x) for x in F['ta'].partials()])
    sgv = _dual(F['sg'].c[0])
    tav = _dual(F['ta'].c[0])
    norm = lambda g1, g2: sum(eta(BASE[A]) * g1[A] * g2[A] for A in range(4))

    def put(a, b, c, e, v):
        for (p, q, s1) in ((a, b, 1), (b, a, -1)):
            for (u, t, s2) in ((c, e, 1), (e, c, -1)):
                R[(p, q, u, t)] = s1 * s2 * v
                R[(u, t, p, q)] = s1 * s2 * v

    for fib, Hf, gf in ((S2, Hs, gs), (S5, Ht, gt)):
        for A in range(4):
            for B in range(4):
                val = -(Hf[A][B] + gf[A] * gf[B])
                for a in fib:
                    put(BASE[A], a, BASE[B], a, val)
    for fib, fv, gf in ((S2, sgv, gs), (S5, tav, gt)):
        val = (-2 * fv).exp() - norm(gf, gf)
        for i, a in enumerate(fib):
            for b in fib[i + 1:]:
                put(a, b, a, b, val)
    cross = -norm(gs, gt)
    for a in S2:
        for m in S5:
            put(a, m, a, m, cross)
    return R


def sqrtg(F):
    """sqrt(-g) per unit dT dY dr dz and unit-sphere volume elements (Dual value)."""
    e = F['al'] + F['be'] + F['m1'] + F['m2'] + 2 * F['sg'] + 5 * F['ta']
    return _dual(e.c[0]).exp()


def ricci(R):
    Ric = {}
    for (c, a, c2, b), v in R.items():
        if c == c2:
            Ric[(a, b)] = Ric.get((a, b), 0) + eta(c) * v
    return Ric


# ---------------------------------------------------------------- the four-form at order s (background frame)
from itertools import permutations


def _perm_sign(p):
    p = list(p)
    s = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]:
                s = -s
    return s


def antisym_put(T, idx, val, lead=()):
    """T[lead + perm(idx)] = sign * val for all permutations of the antisymmetric slots idx."""
    for p in permutations(range(len(idx))):
        key = tuple(lead) + tuple(idx[k] for k in p)
        T[key] = _perm_sign(p) * val


def flux(pr, r0, z0):
    """G (order-s coefficient) as jets in the static background frame: dict {(x, A): jet} for G_{x A 3 4},
    x in (1, 2), A in (0, 10).  Uses c_T = [2 w^4 P (w^-7 - 1) - a1] z^3, c_Y = [2 w^-3 P - a1] z^3."""
    from jets import jdr, jdz
    r0 = mp.mpf(r0)
    w0 = 1 / r0
    rJ = Jet([r0, 1])
    wJ = Jet([w0, -w0**2, 0, w0**3])
    zJ = Jet([mp.mpf(z0), 0, 1])
    dw = wJ - w0
    P = _compose_w(pr.P, dw)
    a1r = 2 * wJ**(-2) * P
    a1 = Jet.const(pr.a1) + a1r.shift_dr()
    z3 = zJ**3
    cT = (2 * wJ**4 * P * (wJ**(-7) - 1) - a1) * z3
    cY = (2 * wJ**(-3) * P - a1) * z3
    f = 1 - wJ**7
    sf = f**mp.mpf(0.5)
    cz = (1 - zJ * zJ)**mp.mpf(0.5)
    vol = 1 / (rJ * rJ * zJ * zJ)
    G = {(1, 0): jdr(cT) * vol, (2, 0): jdz(cT) * cz / (rJ * sf) * vol,
         (1, 10): jdr(cY) * sf * vol, (2, 10): jdz(cY) * cz / rJ * vol}
    return G, {'cT': cT, 'cY': cY}


def background_d(r0, z0):
    """Partials of the background base functions (Schwarzschild static frame) at (r0, z0)."""
    r0 = mp.mpf(r0)
    rJ = Jet([r0, 1])
    zJ = Jet([mp.mpf(z0), 0, 1])
    f = 1 - rJ**(-7)
    F = {'al': jlog(f) * mp.mpf(0.5), 'be': Jet.const(mp.mpf(0)), 'nu': Jet.const(mp.mpf(0)),
         'm1': jlog(f) * (-mp.mpf(0.5)), 'm2': jlog(rJ / (1 - zJ * zJ)**mp.mpf(0.5)),
         'sg': jlog(rJ * zJ), 'ta': jlog(rJ * (1 - zJ * zJ)**mp.mpf(0.5))}
    return F


def connection(F):
    """omega[h][d][c] = omega^h_d(e_c) of the 11d warped product (fiber-intrinsic parts omitted: they do
    not act on G, which is proportional to the S^2 volume form and has no S^5 index).  Plain mpf values."""
    val = lambda x: x.a if isinstance(x, Dual) else x
    d = {n: [val(x) for x in F[n].partials()] for n in geom.NAMES}
    ob = geom.base_connection(d)
    _, gs = geom.base_hessian(d, [val(x) for x in F['sg'].partials()])
    _, gt = geom.base_hessian(d, [val(x) for x in F['ta'].partials()])
    om = {}
    for A in range(4):
        for B in range(4):
            for C in range(4):
                v = ob[A][B][C]
                if v != 0:
                    om[(BASE[A], BASE[B], BASE[C])] = v
    for fib, gf in ((S2, gs), (S5, gt)):
        for a in fib:
            for A in range(4):
                if gf[A] != 0:
                    om[(a, BASE[A], a)] = gf[A]                       # nabla_{e_a} e_A = (e_A sigma) e_a
                    om[(BASE[A], a, a)] = -eta(BASE[A]) * gf[A]       # nabla_{e_a} e_a = -grad sigma
    return om


def frame_vectors_background(r0, z0):
    """e_1 = sqrt(f) d_r, e_2 = sqrt(1-z^2)/r d_z on the background (the only non-Killing directions)."""
    r0 = mp.mpf(r0)
    return mp.sqrt(1 - r0**-7), mp.sqrt(1 - mp.mpf(z0)**2) / r0


def G_and_DG(pr, r0, z0):
    """Full sparse G_{abcd} and nabla_a G_{bcde} (order-s coefficients, background frame)."""
    Gj, _ = flux(pr, r0, z0)
    G = {}
    dG = {}
    e1, e2 = frame_vectors_background(r0, z0)
    for (x, A), jet in Gj.items():
        antisym_put(G, (x, A, 3, 4), jet.c[0])
        antisym_put(dG, (x, A, 3, 4), e1 * jet.c[1], lead=(1,))
        antisym_put(dG, (x, A, 3, 4), e2 * jet.c[2], lead=(2,))
    om = connection(background_d(r0, z0))
    DG = dict(dG)
    # - sum_slots omega^h_slot(e_c) G_{..h..}
    byd = {}
    for (h, dd, c), v in om.items():
        byd.setdefault((dd, c), []).append((h, v))
    for c in range(11):
        for key, gv in G.items():
            pass
    # iterate over target components: nabla_c G_{k0 k1 k2 k3} = ... - omega^h_{k_i}(e_c) G_{..h..}
    # equivalently: for every G entry (h at slot i) and every omega^h_d(e_c), contribute to slot value d
    for key, gv in G.items():
        for i in range(4):
            h = key[i]
            for (hh, dd, c), v in om.items():
                if hh != h:
                    continue
                tgt = (c,) + key[:i] + (dd,) + key[i + 1:]
                DG[tgt] = DG.get(tgt, 0) - v * gv
    DG = {k: v for k, v in DG.items() if v != 0}
    return G, DG
