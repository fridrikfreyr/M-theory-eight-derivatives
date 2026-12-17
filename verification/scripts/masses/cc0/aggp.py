"""aggp.py -- the U(1)^4-invariant uplift of gauged STU supergravity with vanishing gauge fields (Azizi, Godazgar,
Godazgar, Pope, arXiv:1606.06954v1, eqs. d11metricans, F, Udef, A, Widef, Xidef, Gdef; texkey Azizi:2016noi), Euclidean.

Coordinates x = (r, chi, vth, vph, a, b, d, phi1, phi2, phi3, phi4):
  ds_4^2 = 4/u^2 (dr^2 + r^2 (dchi^2 + sin^2 chi (dvth^2 + sin^2 vth dvph^2))),  u = 1 - r^2   (EAdS_4, L = 1)
  mu1 = cos a, mu2 = sin a cos b, mu3 = sin a sin b cos d, mu4 = sin a sin b sin d.
g = 1/2 (so that the S^7 has radius 2 and the AdS_4 radius 1).

The scalars are given through the disk coordinates of each SL(2)/U(1) factor, complexified in Euclidean signature:
  Y^2 = (1+z)(1+zt)/(1-z zt),  Yt^2 = (1-z)(1-zt)/(1-z zt),  b = chi e^phi = -i (z - zt)/(1 - z zt),
which is z = tanh(lambda/2) e^{i sigma}, zt = z-bar in Lorentzian signature (CLP conventions).  In the Euclidean
continuation every Lorentzian epsilon_4 (in the Freund-Rubin term and in the 4d Hodge duals of Gdef) becomes
iE * epsilon_4 with iE = +-i, fixed by the field equations.

The metric and the four-form are built numerically at a point: jets of g_MN to second order and of G_MNPQ to first
order by central differences at high precision; Riemann and nabla G in the coordinate basis; then an orthonormal frame
from g = E^T E (E upper triangular, no conjugation, so analytic in a complex parameter).
"""
import itertools

import mpmath as mp
import numpy as np
import sympy as sp

r, chi, vth, vph, a, b, d = sp.symbols('r chi vth vph a b d', real=True)
X = [r, chi, vth, vph, a, b, d] + list(sp.symbols('phi1:5', real=True))
DEP = [0, 1, 2, 4, 5, 6]          # coordinates the components depend on
N = 11
cs = sp.Symbol('c')
gg = sp.Rational(1, 2)


def scalars(zz):
    """zz: list of three (z, zt) sympy expressions -> Y^2, Yt^2, b lists"""
    Y2, Yt2, bb = [], [], []
    for z, zt in zz:
        den = 1 - z * zt
        Y2.append((1 + z) * (1 + zt) / den)
        Yt2.append((1 - z) * (1 - zt) / den)
        bb.append(-sp.I * (z - zt) / den)
    return Y2, Yt2, bb


def build(zz, A67_printed=False, iE=sp.I, star_sign=-1, A_sign=1):
    """sympy expressions for the 66 metric components and the nonzero G components (coordinate basis)."""
    u = 1 - r**2
    mu = [sp.cos(a), sp.sin(a) * sp.cos(b), sp.sin(a) * sp.sin(b) * sp.cos(d), sp.sin(a) * sp.sin(b) * sp.sin(d)]
    m2 = [m**2 for m in mu]
    Y2, Yt2, bb = scalars(zz)
    Y12, Y22, Y32 = Y2
    T12, T22, T32 = Yt2
    b1, b2, b3 = bb
    W = [T22 * T32 * m2[1] + T12 * T32 * m2[2] + T12 * T22 * m2[3],
         Y22 * Y32 * m2[0] + T12 * Y22 * m2[2] + T12 * Y32 * m2[3],
         Y12 * Y32 * m2[0] + Y12 * T22 * m2[1] + T22 * Y32 * m2[3],
         Y12 * Y22 * m2[0] + Y12 * T32 * m2[1] + Y22 * T32 * m2[2]]
    Z = [W[i] + m2[i] for i in range(4)]
    Xi = (Y12 * Y22 * Y32 * m2[0]**2 + Y12 * T22 * T32 * m2[1]**2 + T12 * Y22 * T32 * m2[2]**2
          + T12 * T22 * Y32 * m2[3]**2
          + (Y22 * T22 + Y32 * T32) * (Y12 * m2[0] * m2[1] + T12 * m2[2] * m2[3])
          + (Y12 * T12 + Y32 * T32) * (Y22 * m2[0] * m2[2] + T22 * m2[1] * m2[3])
          + (Y12 * T12 + Y22 * T22) * (Y32 * m2[0] * m2[3] + T32 * m2[1] * m2[2]))
    ang = [a, b, d]
    dmu = [[sp.diff(m, q) for q in ang] for m in mu]           # dmu_alpha = sum_k dmu[alpha][k] d(ang_k)
    g = sp.zeros(N, N)
    w4 = Xi**sp.Rational(1, 3) * 4 / u**2
    g[0, 0] = w4
    g[1, 1] = w4 * r**2
    g[2, 2] = w4 * r**2 * sp.sin(chi)**2
    g[3, 3] = w4 * r**2 * sp.sin(chi)**2 * sp.sin(vth)**2
    pre = Xi**sp.Rational(-2, 3) / gg**2
    # internal metric: quadratic form in (da, db, dd, dphi1..4)
    Q = sp.zeros(7, 7)

    def add_sym(i, j, v):          # adds v * dx_i dx_j (symmetrized)
        if i == j:
            Q[i, i] += v
        else:
            Q[i, j] += v / 2
            Q[j, i] += v / 2

    for al in range(4):
        for k in range(3):
            for l in range(3):
                Q[k, l] += Z[al] * dmu[al][k] * dmu[al][l]
        Q[3 + al, 3 + al] += Z[al] * m2[al]
    cross = [(b2 * b3, (0, 1), (2, 3)), (b1 * b3, (0, 2), (1, 3)), (b1 * b2, (0, 3), (1, 2))]
    for coef, (p, q), (s, t) in cross:
        add_sym(3 + p, 3 + q, 2 * coef * m2[p] * m2[q])
        add_sym(3 + s, 3 + t, -2 * coef * m2[s] * m2[t])
    pairs = [(b1**2, (0, 1), (2, 3)), (b2**2, (0, 2), (1, 3)), (b3**2, (0, 3), (1, 2))]
    for coef, P1, P2 in pairs:
        for (p, q) in (P1, P2):
            v = [mu[p] * dmu[p][k] + mu[q] * dmu[q][k] for k in range(3)]
            for k in range(3):
                for l in range(3):
                    if k == l:
                        Q[k, k] += coef / 2 * v[k]**2
                    else:
                        Q[k, l] += coef / 2 * v[k] * v[l]
    idx = [4, 5, 6, 7, 8, 9, 10]
    for i in range(7):
        for j in range(7):
            g[idx[i], idx[j]] = pre * Q[i, j]
    # four-form
    sqg4 = (4 / u**2)**2 * r**3 * sp.sin(chi)**2 * sp.sin(vth)
    U = (Y12 * (m2[0] + m2[1]) + T12 * (m2[2] + m2[3]) + Y22 * (m2[0] + m2[2]) + T22 * (m2[1] + m2[3])
         + Y32 * (m2[0] + m2[3]) + T32 * (m2[1] + m2[2]))
    G = {}

    def addG(key, v):
        s = perm_sign(key)
        k = tuple(sorted(key))
        G[k] = G.get(k, 0) + s * v

    addG((0, 1, 2, 3), -2 * gg * U * sqg4 * iE)
    grr = u**2 / 4                                                 # inverse 4d metric g^rr of ds_4^2
    M = [m2[0] + m2[1], m2[0] + m2[2], m2[0] + m2[3]]
    for i in range(3):
        f = sp.diff(sp.log(Y2[i]), r) - bb[i] * Y2[i] * sp.diff(bb[i] / Y2[i], r)     # (2 dY/Y - chi Y^4 dchi)_r
        for k in range(3):
            addG((1, 2, 3, 4 + k), star_sign * iE / (2 * gg) * f * sqg4 * grr * sp.diff(M[i], ang[k]))
    # internal potential A' = sum_{beta<gamma} (A_{alpha beta gamma} dmu_alpha) ^ dphi_beta ^ dphi_gamma
    dm2 = lambda al: [sp.diff(m2[al], q) for q in ang]
    al = [[sp.diff(m2[0] + m2[1], q) for q in ang], [sp.diff(m2[0] + m2[2], q) for q in ang],
          [sp.diff(m2[0] + m2[3], q) for q in ang]]
    YT = [Y12 * T12, Y22 * T22, Y32 * T32]
    pref = A_sign / (2 * Xi * gg**3)
    A = {}
    A[(0, 1)] = [pref * b1 * (m2[0] * W[1] * dm2(1)[k] - m2[1] * W[0] * dm2(0)[k]
                              - m2[0] * m2[1] * (YT[1] * al[1][k] + YT[2] * al[2][k])) for k in range(3)]
    A[(2, 3)] = [pref * b1 * (m2[3] * W[2] * dm2(2)[k] - m2[2] * W[3] * dm2(3)[k]
                              + m2[2] * m2[3] * (YT[1] * al[1][k] - YT[2] * al[2][k])) for k in range(3)]
    A[(0, 2)] = [pref * b2 * (m2[0] * W[2] * dm2(2)[k] - m2[2] * W[0] * dm2(0)[k]
                              - m2[0] * m2[2] * (YT[0] * al[0][k] + YT[2] * al[2][k])) for k in range(3)]
    A[(1, 3)] = [pref * b2 * (m2[3] * W[1] * dm2(1)[k] - m2[1] * W[3] * dm2(3)[k]
                              + m2[1] * m2[3] * (YT[0] * al[0][k] - YT[2] * al[2][k])) for k in range(3)]
    A[(0, 3)] = [pref * b3 * (m2[0] * W[3] * dm2(3)[k] - m2[3] * W[0] * dm2(0)[k]
                              - m2[0] * m2[3] * (YT[0] * al[0][k] + YT[1] * al[1][k])) for k in range(3)]
    last = al[2] if A67_printed else al[1]          # printed: Y2^2 Yt2^2 d alpha_3; corrected: d alpha_2
    A[(1, 2)] = [pref * b3 * (m2[2] * W[1] * dm2(1)[k] - m2[1] * W[2] * dm2(2)[k]
                              + m2[1] * m2[2] * (YT[0] * al[0][k] - YT[1] * last[k])) for k in range(3)]
    # F' = dA': components (q, k, phi_beta, phi_gamma) with q in {r, a, b, d}, k in {a, b, d}
    dvars = [(0, r), (4, a), (5, b), (6, d)]
    for (be, ga), comp in A.items():
        pb, pg = 7 + be, 7 + ga
        for (iq, q) in dvars:
            for k in range(3):
                ik = 4 + k
                if iq == ik:
                    continue
                v = sp.diff(comp[k], q)
                if v != 0:
                    addG((iq, ik, pb, pg), v)
    return g, G, dict(Xi=Xi, U=U, Y2=Y2, Yt2=Yt2, b=bb, W=W, Z=Z, sqg4=sqg4, mu=mu)


def perm_sign(seq):
    seq = list(seq)
    if len(set(seq)) < len(seq):
        return 0
    s = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


def compile_(g, G):
    gk = [(i, j) for i in range(N) for j in range(i, N) if g[i, j] != 0]
    Gk = sorted(k for k, v in G.items() if v != 0)
    fg = sp.lambdify(X[:7] + [cs], [g[i, j] for (i, j) in gk], 'mpmath')
    fG = sp.lambdify(X[:7] + [cs], [G[k] for k in Gk], 'mpmath')
    return gk, fg, Gk, fG


def jets(f, x0, c, order, h, dps):
    """central differences of a vector function f(x[:7], c) in the DEP coordinates. Returns val, d1 {i: vec}, d2 {(i,j)}"""
    with mp.workdps(dps):
        x0 = [mp.mpf(v) for v in x0]
        F = lambda x: np.array(f(*x, c), dtype=object)
        v0 = F(x0)
        d1, d2 = {}, {}
        sh = {}
        for i in DEP:
            for s in (1, -1):
                x = list(x0)
                x[i] += s * h
                sh[(i, s)] = F(x)
            d1[i] = (sh[(i, 1)] - sh[(i, -1)]) / (2 * h)
            if order > 1:
                d2[(i, i)] = (sh[(i, 1)] - 2 * v0 + sh[(i, -1)]) / h**2
        if order > 1:
            for i, j in itertools.combinations(DEP, 2):
                vals = {}
                for si in (1, -1):
                    for sj in (1, -1):
                        x = list(x0)
                        x[i] += si * h
                        x[j] += sj * h
                        vals[(si, sj)] = F(x)
                d2[(i, j)] = d2[(j, i)] = (vals[(1, 1)] - vals[(1, -1)] - vals[(-1, 1)] + vals[(-1, -1)]) / (4 * h * h)
    return v0, d1, d2


def geometry(comp, x0, c, wdps=50):
    """frame components R_abcd, G_abcd, nabla_e G_abcd (complex128) at x0 for parameter value c.
    Jets by central differences at wdps digits with step 10^-(wdps-20)/2 (error ~ 1e-20 relative); the tensor
    algebra after the jets is in complex128."""
    gk, fg, Gk, fG = comp
    h = mp.mpf(10)**(-(wdps - 20) // 2)
    gv, gd1, gd2 = jets(fg, x0, c, 2, h, wdps)
    Gv, Gd1, _ = jets(fG, x0, c, 1, h, wdps)
    cx = lambda arr: np.array([complex(v) for v in arr])

    def mat(vec):
        m = np.zeros((N, N), complex)
        for (i, j), v in zip(gk, cx(vec)):
            m[i, j] = m[j, i] = v
        return m
    gm = mat(gv)
    dg = np.zeros((N, N, N), complex)                  # dg[p] = d_p g
    for i in DEP:
        dg[i] = mat(gd1[i])
    ddg = np.zeros((N, N, N, N), complex)
    for (i, j), v in gd2.items():
        ddg[i, j] = mat(v)
    gi = np.linalg.inv(gm)
    # Gamma_{s m n} = (d_m g_{sn} + d_n g_{sm} - d_s g_{mn}) / 2
    low = (np.einsum('msn->smn', dg) + np.einsum('nsm->smn', dg) - dg) / 2
    Gam = np.einsum('ls,smn->lmn', gi, low)
    dlow = (np.einsum('pmsn->psmn', ddg) + np.einsum('pnsm->psmn', ddg) - ddg) / 2
    dgi = -np.einsum('ab,pbc,cd->pad', gi, dg, gi)
    dGam = np.einsum('pls,smn->plmn', dgi, low) + np.einsum('ls,psmn->plmn', gi, dlow)   # d_p Gamma^l_{mn}
    # R^l_{m s n} = d_s Gam^l_{mn} - d_n Gam^l_{ms} + Gam^l_{sk} Gam^k_{mn} - Gam^l_{nk} Gam^k_{ms}
    Rup = np.einsum('slmn->lmsn', dGam) - np.einsum('nlms->lmsn', dGam)
    GG = np.einsum('lsk,kmn->lmsn', Gam, Gam)
    Rup = Rup + GG - GG.transpose(0, 1, 3, 2)
    Rlow = np.einsum('kl,lmsn->kmsn', gm, Rup)
    E = np.zeros((N, N), complex)
    for i in range(N):
        E[i, i] = np.sqrt(gm[i, i] - np.sum(E[:i, i]**2))
        for j in range(i + 1, N):
            E[i, j] = (gm[i, j] - np.sum(E[:i, i] * E[:i, j])) / E[i, i]
    e = np.linalg.inv(E)                               # e[M, a] = e_a^M
    Rf = np.einsum('kmsn,ka,mb,sc,nd->abcd', Rlow, e, e, e, e, optimize=True)
    Gfull = np.zeros((N,) * 4, complex)
    dGfull = np.zeros((N,) * 5, complex)
    Gvc = cx(Gv)
    Gdc = {p: cx(Gd1[p]) for p in DEP}
    for kk, key in enumerate(Gk):
        for perm in itertools.permutations(range(4)):
            kp = tuple(key[q] for q in perm)
            sgn = perm_sign(perm)
            Gfull[kp] = sgn * Gvc[kk]
            for p in DEP:
                dGfull[(p,) + kp] = sgn * Gdc[p][kk]
    nab = dGfull.copy()
    for slot in range(4):
        moved = np.moveaxis(Gfull, slot, 0)
        contr = np.einsum('lpm,l...->pm...', Gam, moved)            # sum_l Gam^l_{p m} G_{..l..}
        nab = nab - np.moveaxis(contr, 1, slot + 1)
    Gf = np.einsum('ijkl,ia,jb,kc,ld->abcd', Gfull, e, e, e, e, optimize=True)
    nabf = np.einsum('pijkl,pe,ia,jb,kc,ld->eabcd', nab, e, e, e, e, e, optimize=True)
    return Rf, Gf, nabf, gm


def eom_frame(Rf, Gf, nabf, sigma=1):
    """max |residual| of the Euclidean Einstein and Maxwell equations (conventions of so4.eom) in the frame."""
    Ric = np.einsum('cacb->ab', Rf)
    ein = Ric - np.einsum('acde,bcde->ab', Gf, Gf) / 12 + np.eye(N) * np.einsum('abcd,abcd', Gf, Gf) / 144
    div = np.einsum('aabcd->bcd', nabf)
    worst = 0.0
    for bcd in itertools.combinations(range(N), 3):
        rest = [i for i in range(N) if i not in bcd]
        gg8 = 0
        for s1 in itertools.combinations(rest, 4):
            s2 = tuple(i for i in rest if i not in s1)
            gg8 += perm_sign(s1 + s2) * Gf[s1] * Gf[s2]
        rhs = 1j * sigma * perm_sign(bcd + tuple(rest)) * 576 * gg8 / 1152
        worst = max(worst, abs(div[bcd] - rhs))
    return float(np.max(np.abs(ein))), worst


def tensors_series(comp, x0, K=9, M=16, rho0=0.25, wdps=50):
    """Taylor coefficients in c (c^0..c^{K-1}) of the frame tensors R, H = -iG, nabla H and of sqrt(det g) at x0, by a
    DFT over M points of |c| = rho0 (aliasing ~ rho0^M relative: 2e-10 at the defaults)."""
    vals = {'R': [], 'G': [], 'D': [], 's': []}
    for m in range(M):
        cpt = mp.mpc(rho0) * mp.expjpi(mp.mpf(2) * m / M)
        Rf, Gf, nabf, gm = geometry(comp, x0, cpt, wdps)
        vals['R'].append(Rf)
        vals['G'].append(-1j * Gf)
        vals['D'].append(-1j * nabf)
        vals['s'].append(np.sqrt(np.linalg.det(gm)))
    out = {}
    ph = np.exp(-2j * np.pi * np.outer(np.arange(K), np.arange(M)) / M) / M
    scale = rho0 ** -np.arange(K)
    for k, v in vals.items():
        arr = np.array(v)
        co = np.tensordot(ph, arr, axes=(1, 0)) * scale.reshape((K,) + (1,) * (arr.ndim - 1))
        assert np.max(np.abs(co.imag)) < 1e-8 * (1 + np.max(np.abs(co.real))), (k, np.max(np.abs(co.imag)))
        out[k] = co.real
    return out
