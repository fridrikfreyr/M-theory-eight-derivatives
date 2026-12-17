"""stu_cs.py -- the two pieces of A3 ^ X8 on the uplifted STU near horizons.  Module; claims in stu_unequal.py.

Conventions of fixed_charge_entropy.py and scripts/fourd/cs.py (the argument: eq:W2-Ndisp, eq:W2-Phi, app:W2-tests): the Chern-Simons density in the units of the
local action is 3!8! (C ^ Xihat)_{0..10} in the oriented frame, Xihat = sum over sorted 8-sets S of A[Xi]_S e^S,
Xi = -4 tr N^4 + (tr N^2)^2; X8 = (2 pi)^-4 [tr R^4/192 - (tr R^2)^2/768]; vol11 = vol4 ^ vol7 with G_FR = +3 vol4.

Exact part.  On the near horizon (X_i constant, *F^i = Q_i (v1/v2) dt ^ drho, Dphi_i = dphi_i + A^i/2) the fibre part
of G is sum_i c_i d(mu_i^2) ^ Dphi_i ^ dt ^ drho, c_i = 2 sT Q_i v1 / (v2 X_i^2), and
    A_ex = sum_i c_i mu_i^2 Dphi_i ^ dt ^ drho
is global and gauge invariant; G - d A_ex = G_coh is a top form on M4, which must be mu-independent (checked).
The density of the exact part is L_ex = 3!8! (A_ex ^ Xihat)_{0..10}.

Term beyond the Page charge.  Phi = int_{X7} T7 with d T7 = X8(omega) - X8(omega_0), omega_0 the Levi-Civita connection
of the product of the (unwarped) 4d metric with the round S^7 of radius 2 (the vacuum fibre), whose X8 has no component
with one leg on M4; T7 = 4 int_0^1 dt [c1 tr(A R_t^3) + c2 tr(A R_t) tr R_t^2], A = omega - omega_0,
R_t = R(omega_0 + t A), (c1, c2) = (1/192, -1/768) (2 pi)^-4.  The phases integrate to (2 pi)^4.  In the coordinates
(u1, u2, u3, phi1..phi4) the component T7/(mu1 mu2 mu3) is smooth, so int_{X7} T7 = sigma7 (1/8) int_simplex dx
T7/(mu1 mu2 mu3) with sigma7 the orientation of vol7 relative to du1 du2 du3 dphi1..dphi4.
"""
import itertools, sys
from pathlib import Path
import numpy as np
import mpmath as mp
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stu_eval as se      # noqa: E402

D = 11
CO = se.CO
FIB = list(range(4, 11))           # u1 u2 u3 phi1..phi4


# ------------------------------------------------------------------ Xi components (numeric version of cs.xi_component)
def _pairings(vals):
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
    """A[Xi]_{vals} for the frame Riemann tensor R (lower indices, Lorentzian, mp or float entries)."""
    eta = np.array([-1] + [1] * (D - 1), dtype=object)
    need = sorted(set(vals))
    N = {(a, b): R[a, b] * eta[np.newaxis, :] for a, b in itertools.combinations(need, 2)}
    P = {}
    for (a, b), (c, d) in itertools.permutations(N.keys(), 2):
        if len({a, b, c, d}) == 4:
            P[a, b, c, d] = N[a, b].dot(N[c, d])
    tr = {k: sum(np.diagonal(v)) for k, v in P.items()}
    tot = 0
    for s, prs in _pairings(vals):
        (a, b), (c, d), (e, f), (g, h) = prs
        x1 = sum((P[a, b, c, d] * P[e, f, g, h].T).flat)
        tot += s * (weights[0] * x1 + weights[1] * tr[a, b, c, d] * tr[e, f, g, h])
    return 16 * tot / mp.mpf(40320)


def wedge3_xi(Af, R):
    """(A ^ Xihat)_{0..10} for a frame 3-form Af (antisymmetric array): sum over 3-sets T with A_T != 0."""
    tot = 0
    for T in itertools.combinations(range(D), 3):
        a = Af[T]
        if a == 0:
            continue
        rest = [k for k in range(D) if k not in T]
        sg = se.ev.perm_sign(list(T) + rest)
        tot += sg * a * xi_component(R, rest)
    return tot


def exact_part(h, fr, mu3, sT=-1):
    """L_ex at the node, and the checks: G - dA_ex has only the (t, rho, x, yy) component, its value kappa."""
    X, Q, v1, v2 = h['X'], h['Q'], h['v1'], h['v2']
    mu = [mp.mpf(m) for m in mu3] + [mp.sqrt(1 - sum(mp.mpf(m) ** 2 for m in mu3))]
    c = [2 * sT * Q[i] * v1 / (v2 * X[i] ** 2) for i in range(4)]
    # coordinate A_ex: indices (phi_i, t, rho) -> phi_i = 7 + i
    Ac = np.full((D, D, D), mp.mpf(0), dtype=object)
    for i in range(4):
        v = c[i] * mu[i] ** 2
        for p in itertools.permutations(range(3)):
            idx = [(7 + i, 0, 1)[k] for k in p]
            Ac[tuple(idx)] = se.geo.perm_sign(p) * v
    Af = se.to_frame(Ac, fr['E'])
    L_ex = 6 * 40320 * wedge3_xi(Af, fr['R'])
    # G - dA_ex: fibre part of dA_ex is sum c_i d(mu_i^2) ^ dphi_i ^ dt ^ drho, its M4 part sum c_i mu_i^2 (Q_i/2) vol
    Gc = fr['Gcoord']
    dmu2 = [[mp.mpf(0)] * D for _ in range(4)]
    for i in range(3):
        dmu2[i][4 + i] = 2 * mu[i]
    for j in range(3):
        dmu2[3][4 + j] = -2 * mu[j]                       # d(mu4^2) = -sum d(mu_j^2)
    res = 0
    for i in range(4):
        for a in FIB[:3]:
            want = c[i] * dmu2[i][a]                       # coefficient of du_a ^ dphi_i ^ dt ^ drho
            got = Gc[a, 7 + i, 0, 1]
            res = max(res, abs(got - want))
    kappa = Gc[0, 1, 2, 3] - sum(c[i] * mu[i] ** 2 * Q[i] / 2 for i in range(4))
    return L_ex, res, kappa


# ------------------------------------------------------------------ transgression of X8 over the fibre
_REF = {}


def _ref_lambdas():
    if _REF:
        return _REF
    t, rho, x, yy, u1, u2, u3 = CO[:7]
    v1, v2 = sp.symbols('v1 v2', positive=True)
    mu = [u1, u2, u3, sp.sqrt(1 - u1 ** 2 - u2 ** 2 - u3 ** 2)]
    g = sp.zeros(D, D)
    g[0, 0] = -v1 * rho ** 2
    g[1, 1] = v1 / rho ** 2
    g[2, 2] = v2 / yy ** 2
    g[3, 3] = v2 / yy ** 2
    for i in range(4):
        dm = [sp.diff(mu[i], cc) for cc in CO]
        for a in range(D):
            for b in range(D):
                g[a, b] += 4 * dm[a] * dm[b]
        g[7 + i, 7 + i] += 4 * mu[i] ** 2
    fix = {CO[0]: 0, CO[1]: 1, CO[2]: 0, CO[3]: 1}
    args = [u1, u2, u3, v1, v2]
    mk = lambda e: sp.lambdify(args, e.subs(fix), modules='mpmath')
    _REF['g'] = {(a, b): mk(g[a, b]) for a in range(D) for b in range(a, D) if g[a, b] != 0}
    dg = {}
    for a in range(D):
        for b in range(a, D):
            if g[a, b] == 0:
                continue
            for c in range(D):
                e1 = sp.diff(g[a, b], CO[c])
                if e1 == 0:
                    continue
                dg[a, b, c] = mk(e1)
                for e in range(c, D):
                    e2 = sp.diff(e1, CO[e])
                    if e2 != 0:
                        dg[a, b, c, e] = mk(e2)
    _REF['dg'] = dg
    return _REF


def ref_coord(h, mu3):
    Lm = _ref_lambdas()
    args = [mp.mpf(m) for m in mu3] + [mp.mpf(h['v1']), mp.mpf(h['v2'])]
    z = lambda *s: np.full(s, mp.mpf(0), dtype=object)
    g0 = z(D, D)
    for (a, b), fn in Lm['g'].items():
        g0[a, b] = g0[b, a] = mp.mpf(fn(*args))
    dg, ddg = z(D, D, D), z(D, D, D, D)
    for k, fn in Lm['dg'].items():
        v = mp.mpf(fn(*args))
        if len(k) == 3:
            a, b, c = k
            dg[a, b, c] = dg[b, a, c] = v
        else:
            a, b, c, e2 = k
            ddg[a, b, c, e2] = ddg[b, a, c, e2] = ddg[a, b, e2, c] = ddg[b, a, e2, c] = v
    return g0, dg, ddg


def christoffel(g0, dg, ddg):
    """Gamma^l_{mn} and its derivative dGam[l, m, n, s] = d_s Gamma^l_{mn}."""
    gi = np.array(mp.inverse(mp.matrix(g0.tolist())).tolist(), dtype=object)
    low = np.einsum('knm->kmn', dg) + np.einsum('kmn->kmn', dg) - np.einsum('mnk->kmn', dg)
    Gam = np.einsum('lk,kmn->lmn', gi, low) / 2
    dlow = np.einsum('knms->kmns', ddg) + ddg - np.einsum('mnks->kmns', ddg)
    dgi = -np.einsum('la,abs,bk->lks', gi, dg, gi)
    dGam = (np.einsum('lks,kmn->lmns', dgi, low) + np.einsum('lk,kmns->lmns', gi, dlow)) / 2
    return Gam, dGam


def _curv_fibre(Gam, dGam):
    """R^l_{m s t} for s < t fibre coordinates, as 11x11 matrices (row l, column m): d_s Gam^l_{t m} - ... ."""
    out = {}
    for s, t in itertools.combinations(FIB, 2):
        M = (dGam[:, t, :, s] - dGam[:, s, :, t] + Gam[:, s, :].dot(Gam[:, t, :]) - Gam[:, t, :].dot(Gam[:, s, :]))
        out[s, t] = M
    return out


GL4 = None                          # Gauss-Legendre in t, built at the first call's precision


def transgression(h, fr, mu3, c1=None, c2=None):
    """T7_{u1 u2 u3 phi1..phi4} (2 pi)^4 at the node: the fibre component of the transgression, phases integrated.
    (c1, c2) default to (1/192, -1/768), formed at call time at the working precision."""
    global GL4
    c1 = mp.mpf(1) / 192 if c1 is None else c1
    c2 = -mp.mpf(1) / 768 if c2 is None else c2
    if GL4 is None:
        import stu_quad as sq
        GL4 = sq.gl(4)                                     # exact for the degree-6 polynomial in t
    Gam1, dGam1 = christoffel(fr['g0'], fr['dg'], fr['ddg'])
    g0r, dgr, ddgr = ref_coord(h, mu3)
    Gam0, dGam0 = christoffel(g0r, dgr, ddgr)
    Amat = {s: (Gam1 - Gam0)[:, s, :] for s in FIB}
    sets = list(itertools.combinations(FIB, 2))
    tot = 0
    for tt, wt in zip(*GL4):
        Gt, dGt = Gam0 + tt * (Gam1 - Gam0), dGam0 + tt * (dGam1 - dGam0)
        Rt = _curv_fibre(Gt, dGt)
        # tr(A ^ R ^ R ^ R) and tr(A ^ R) tr(R ^ R) on the 7-set FIB (sorted), sum over set partitions with signs
        MM = {(p, q): Rt[p].dot(Rt[q]) for p in sets for q in sets if not set(p) & set(q)}
        val1 = val2 = 0
        for a in FIB:
            rest = [k for k in FIB if k != a]
            for p in itertools.combinations(rest, 2):
                r2 = [k for k in rest if k not in p]
                for q in itertools.combinations(r2, 2):
                    r3 = tuple(k for k in r2 if k not in q)
                    sg = se.ev.perm_sign([a] + list(p) + list(q) + list(r3))
                    val1 += sg * sum((Amat[a].dot(MM[p, q]) * Rt[r3].T).flat)
                    trAR = sum((Amat[a] * Rt[p].T).flat)
                    trRR = sum((Rt[q] * Rt[r3].T).flat)
                    val2 += sg * trAR * trRR
        tot += wt * 4 * (c1 * val1 + c2 * val2)
    return tot
