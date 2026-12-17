"""stu_eval.py -- node data and the local action on the uplifted STU near horizons, for algebraic horizon data.

Module (no claims of its own; the regression script is stu_unequal.py).

  branch(nflux)        exact BPS branch from the fluxes: Delta_a = (1 + s_a sqrt(1 - t p_a))/2, p_a = -n_a/2,
                       sum Delta = 2, every critical point of sqrt(prod Delta) sum p/Delta; returns all real branches
  horizon(Delta)       X_a = Delta_a (prod Delta)^(-1/4), Q_a = -2 p_a, v1, v2 at mp precision (no rationalization)
  node_frame(h, mu)    orthonormal-frame R, G, nabla G of the 11d uplift at the internal point mu (mp, 90+ digits),
                       with the orientation of stu_bh.density_mod_p (frame vector 1 reversed)
  fevaluate(...)       every class of the action in float64, with the contraction plans of scripts/fourd/evaluate.py
  crt_evaluate(...)    the same polynomial evaluated exactly at the frame data rounded to 2^-K (integers mod primes,
                       Chinese remainders): a value with controlled error, independent of float64 rounding

Wick rotation.  On these static configurations every nonzero frame component of G and nabla G has an odd number of
time indices and every component of R an even number (checked by `parity_ok`).  The evaluator of scripts/fourd
multiplies a component with z time indices by i^z, which makes metric contractions plain sums; here G and nabla G
are stored as i^(z-1) G (real) and R as i^z R (real), and a monomial with n_G + n_D such factors and e epsilons
is multiplied by the real number i^(n_G + n_D - e).
"""
import itertools, math, sys
from fractions import Fraction as Fr
from pathlib import Path
import numpy as np
import mpmath as mp
import sympy as sp

FOURD = Path(__file__).resolve().parents[1] / 'fourd'
sys.path.insert(0, str(FOURD))
import evaluate as ev           # noqa: E402
import geometry as geo          # noqa: E402

D = 11
CO = sp.symbols('t rho x yy u1 u2 u3 f1 f2 f3 f4', real=True)


# ------------------------------------------------------------------ branch and horizon data
def branch(nflux, dps=100):
    """All real critical points (Delta, t, signs) of the twisted-index functional for rational fluxes nflux."""
    with mp.workdps(dps + 20):
        p = [-mp.mpf(sp.Rational(a).p) / sp.Rational(a).q / 2 for a in nflux]
        tmax = min(1 / x for x in p)
        out = []
        for s in itertools.product((1, -1), repeat=4):
            f = lambda t: sum(si * mp.sqrt(1 - t * pa) for si, pa in zip(s, p))
            grid = [tmax * k / 2000 for k in range(1, 2001)]
            for a, b in zip(grid, grid[1:]):
                if f(a) * f(b) < 0:
                    t = mp.findroot(f, (a, b), solver='anderson')
                    assert abs(f(t)) < mp.mpf(10) ** (-dps)
                    out.append(([(1 + si * mp.sqrt(1 - t * pa)) / 2 for si, pa in zip(s, p)], t, s))
        return out


def horizon(Delta, nflux):
    """Near-horizon data of the 4d STU solution at the critical point Delta (mp numbers)."""
    Dm = [mp.mpf(d) for d in Delta]
    w = [d * (1 - d) for d in Dm]
    p = [x / sum(w) for x in w]
    pn = [-mp.mpf(sp.Rational(a).p) / sp.Rational(a).q / 2 for a in nflux]
    assert max(abs(a - b) for a, b in zip(p, pn)) < mp.mpf(10) ** (-mp.mp.dps + 10), 'fluxes do not match the branch'
    X = [d * mp.fprod(Dm) ** (-mp.mpf(1) / 4) for d in Dm]
    Q = [-2 * x for x in p]
    V = -sum(X[i] * X[j] for i in range(4) for j in range(i + 1, 4))
    K = sum(Q[i] ** 2 / X[i] ** 2 for i in range(4))
    wv = (-1 + mp.sqrt(1 - K * V / 2)) / (K / 2)          # -w = V/2 + K w^2/4, the positive root
    v2 = 1 / wv
    v1 = 1 / (-(V / 2 - K * wv ** 2 / 4))
    return dict(Delta=Dm, p=p, X=X, Q=Q, v1=v1, v2=v2, w=wv)


# ------------------------------------------------------------------ uplift with symbolic parameters
_SYM = {}


def symbolic_uplift(sG=1, sT=-1):
    """stu_bh.build with symbolic X_i, Q_i, v1, v2 (never rationalized); cached."""
    key = (sG, sT)
    if key in _SYM:
        return _SYM[key]
    t, rho, x, yy, u1, u2, u3 = CO[:7]
    Xs = sp.symbols('X1:5', positive=True)
    Qs = sp.symbols('Q1:5', real=True)
    v1, v2 = sp.symbols('v1 v2', positive=True)
    mu = [u1, u2, u3, sp.sqrt(1 - u1 ** 2 - u2 ** 2 - u3 ** 2)]
    Dt = sum(Xs[i] * mu[i] ** 2 for i in range(4))
    A = [Qs[i] * (1 / yy - 1) for i in range(4)]
    d = lambda fn: [sp.diff(fn, cc) for cc in CO]
    Dphi = [[int(j == 7 + i) + (A[i] / 2 if j == 2 else 0) for j in range(D)] for i in range(4)]
    dmu = [d(m) for m in mu]
    g = sp.zeros(D, D)
    w4 = Dt ** sp.Rational(2, 3)
    g[0, 0] = -w4 * v1 * rho ** 2
    g[1, 1] = w4 * v1 / rho ** 2
    g[2, 2] += w4 * v2 / yy ** 2
    g[3, 3] += w4 * v2 / yy ** 2
    wi = 4 * Dt ** sp.Rational(-1, 3)
    for i in range(4):
        for a in range(D):
            for b in range(D):
                g[a, b] += wi / Xs[i] * (dmu[i][a] * dmu[i][b] + mu[i] ** 2 * Dphi[i][a] * Dphi[i][b])
    U = sum(Xs[i] ** 2 * mu[i] ** 2 - Dt * Xs[i] for i in range(4))
    Gc = {}

    def add(idx, val):
        s, idx = 1, list(idx)
        for i in range(4):
            for j in range(3 - i):
                if idx[j] > idx[j + 1]:
                    idx[j], idx[j + 1] = idx[j + 1], idx[j]
                    s = -s
        if len(set(idx)) == 4:
            Gc[tuple(idx)] = Gc.get(tuple(idx), 0) + s * val
    add((0, 1, 2, 3), -sG * U * v1 * v2 / yy ** 2)
    for i in range(4):
        sF = Qs[i] * v1 / v2
        dm2 = d(mu[i] ** 2)
        for a in range(D):
            for b in range(D):
                cc = dm2[a] * Dphi[i][b]
                if cc != 0:
                    add((a, b, 0, 1), sT * 2 / Xs[i] ** 2 * cc * sF)
    # first and second coordinate derivatives, symbolic once
    dg = {}
    for a in range(D):
        for b in range(a, D):
            if g[a, b] == 0:
                continue
            for c in range(D):
                e1 = sp.diff(g[a, b], CO[c])
                if e1 == 0:
                    continue
                dg[a, b, c] = e1
                for e in range(c, D):
                    e2 = sp.diff(e1, CO[e])
                    if e2 != 0:
                        dg[a, b, c, e] = e2
    dG = {(idx, c): sp.diff(val, CO[c]) for idx, val in Gc.items() for c in range(D)}
    dG = {k: v for k, v in dG.items() if v != 0}
    out = dict(g=g, dg=dg, Gc=Gc, dG=dG, Dt=Dt, params=(Xs, Qs, v1, v2))
    _SYM[key] = out
    return out


_LAM = {}


def _lambdas(sG, sT):
    """mpmath functions of (u1, u2, u3, X1..X4, Q1..Q4, v1, v2) for every nonzero entry, at t=0, rho=1, x=0, yy=1."""
    key = (sG, sT)
    if key in _LAM:
        return _LAM[key]
    S = symbolic_uplift(sG, sT)
    Xs, Qs, v1, v2 = S['params']
    fix = {CO[0]: 0, CO[1]: 1, CO[2]: 0, CO[3]: 1}
    for c in CO[7:]:
        fix[c] = 0
    args = list(CO[4:7]) + list(Xs) + list(Qs) + [v1, v2]
    mk = lambda e: sp.lambdify(args, e.subs(fix), modules='mpmath')
    out = dict(g={(a, b): mk(S['g'][a, b]) for a in range(D) for b in range(a, D) if S['g'][a, b] != 0},
               dg={k: mk(e) for k, e in S['dg'].items()},
               Gc={k: mk(e) for k, e in S['Gc'].items()},
               dG={k: mk(e) for k, e in S['dG'].items()},
               Dt=mk(S['Dt']))
    _LAM[key] = out
    return out


def node_coord(h, mu3, sG=1, sT=-1):
    """Coordinate g, dg, ddg, G, dG at (t, rho, x, yy) = (0, 1, 0, 1), (u1, u2, u3) = mu3, phases 0 (mp)."""
    Lm = _lambdas(sG, sT)
    cv = lambda v: mp.mpf(v.numerator) / v.denominator if isinstance(v, Fr) else mp.mpf(v)
    args = [cv(m) for m in mu3] + [mp.mpf(x) for x in h['X']] + [mp.mpf(q) for q in h['Q']] + [mp.mpf(h['v1']), mp.mpf(h['v2'])]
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
    G, dG = z(D, D, D, D), z(D, D, D, D, D)
    for idx, fn in Lm['Gc'].items():
        v0 = mp.mpf(fn(*args))
        for p in itertools.permutations(range(4)):
            G[tuple(idx[k] for k in p)] = geo.perm_sign(p) * v0
    for (idx, c), fn in Lm['dG'].items():
        v = mp.mpf(fn(*args))
        for p in itertools.permutations(range(4)):
            dG[(c,) + tuple(idx[k] for k in p)] = geo.perm_sign(p) * v
    return g0, dg, ddg, G, dG, mp.mpf(Lm['Dt'](*args))


def curvature(g0, dg, ddg):
    gi = np.array(mp.inverse(mp.matrix(g0.tolist())).tolist(), dtype=object)
    low = np.einsum('knm->kmn', dg) + np.einsum('kmn->kmn', dg) - np.einsum('mnk->kmn', dg)
    Gam = np.einsum('lk,kmn->lmn', gi, low) / 2
    dlow = np.einsum('knms->kmns', ddg) + ddg - np.einsum('mnks->kmns', ddg)
    dgi = -np.einsum('la,abs,bk->lks', gi, dg, gi)
    dGam = (np.einsum('lks,kmn->lmns', dgi, low) + np.einsum('lk,kmns->lmns', gi, dlow)) / 2
    Rup = (np.einsum('lmns->lmsn', dGam) - dGam + np.einsum('lsk,kmn->lmsn', Gam, Gam)
           - np.einsum('lnk,kms->lmsn', Gam, Gam))
    return Gam, np.einsum('ak,kmsn->amsn', g0, Rup)


def cov_dG(Gam, G, dG):
    corr = np.einsum('kpm,kabc->pmabc', Gam, G)
    return dG - (corr - np.einsum('pnmrs->pmnrs', corr) + np.einsum('prmns->pmnrs', corr)
                 - np.einsum('psmnr->pmnrs', corr))


def frame(g0, orient=-1):
    """Orthonormal frame E[coord, frame]: e^0 along t, spatial frame L^-T from the Cholesky factor of the spatial block
    (positive diagonal, the orientation of the LDL frame of stu_bh with positive roots); orient = -1 reverses e_1."""
    M = mp.matrix(g0.tolist())
    S = mp.matrix(D - 1, D - 1)
    for a in range(1, D):
        for b in range(1, D):
            S[a - 1, b - 1] = M[a, b]
    Li = mp.inverse(mp.cholesky(S))
    E = np.full((D, D), mp.mpf(0), dtype=object)
    E[0, 0] = 1 / mp.sqrt(-M[0, 0])
    for a in range(1, D):
        for b in range(1, D):
            E[a, b] = Li.T[a - 1, b - 1]
    if orient < 0:
        E[:, 1] = -E[:, 1]
    return E


def to_frame(T, E):
    for _ in range(T.ndim):
        T = np.tensordot(T, E, axes=([0], [0]))
    return T


def node_frame(h, mu3, orient=-1, sG=1, sT=-1):
    """Frame R, G, nabla G (mp object arrays) and Dt at the node; also the coordinate data for further use."""
    g0, dg, ddg, G, dG, Dt = node_coord(h, mu3, sG, sT)
    Gam, R = curvature(g0, dg, ddg)
    DG = cov_dG(Gam, G, dG)
    E = frame(g0, orient)
    return dict(R=to_frame(R, E), G=to_frame(G, E), DG=to_frame(DG, E), Dt=Dt, E=E, g0=g0, dg=dg, ddg=ddg,
                Gam=Gam, Gcoord=G)


def eom(fr):
    """Maximal 11d Einstein and Maxwell residuals at the node (geometry.eom_residuals; orientation-independent)."""
    ein, mx = geo.eom_residuals(fr['R'], fr['G'], fr['DG'])
    return max(abs(x) for x in ein.flat), max(abs(x) for x in mx.flat)


# ------------------------------------------------------------------ Wick parity and real tensors
def nt(idx):
    return sum(1 for k in idx if k == 0)


def parity_ok(fr, tol):
    """Every component of R has an even number of time indices, of G and nabla G an odd number (up to tol)."""
    bad = 0
    for name, want in (('R', 0), ('G', 1), ('DG', 1)):
        for idx, v in np.ndenumerate(fr[name]):
            if nt(idx) % 2 != want and abs(v) > tol:
                bad = max(bad, abs(v))
    return bad


def real_tensors(fr, conv=float):
    """R~ = i^z R, G~ = i^(z-1) G, D~ = i^(z-1) nabla G, all real; conv maps an mp number to the output type."""
    out = {}
    for name, key, off in (('R', 'R', 0), ('G', 'G', 1), ('D', 'DG', 1)):
        T = fr[key]
        A = np.zeros(T.shape, dtype=object if conv is not float else np.float64)
        for idx, v in np.ndenumerate(T):
            z = nt(idx)
            if (z - off) % 2:
                continue
            A[idx] = conv(v) * (-1) ** ((z - off) // 2)
        out[name] = A
    return out


def monomial_sign(fs):
    nGD = sum(1 for f in fs if f[0] in 'GD')
    e = sum(1 for f in fs if f[0] == 'E')
    assert (nGD - e) % 2 == 0
    return (-1) ** ((nGD - e) // 2)


# ------------------------------------------------------------------ float64 contraction (plans of evaluate.py)
def _pack(B, lb, K):
    k = len(K)
    rest = [c for c in lb if c not in K]
    Bp = np.transpose(B, [lb.index(c) for c in K] + [lb.index(c) for c in rest])
    sh = Bp.shape[k:]
    Bf = Bp.reshape((D ** k,) + sh)
    out = np.zeros((len(ev.SUBSETS[k]),) + sh)
    for sg, flat in ev.pack_index(k):
        out = out + sg * Bf[flat]
    return out, rest


def _contract2(A, la, B, lb):
    shared = [c for c in la if c in lb]
    ra = [c for c in la if c not in shared]
    rb = [c for c in lb if c not in shared]
    Ap = np.transpose(A, [la.index(c) for c in ra] + [la.index(c) for c in shared])
    Bp = np.transpose(B, [lb.index(c) for c in shared] + [lb.index(c) for c in rb])
    m = int(np.prod([Ap.shape[i] for i in range(len(ra))]))
    k = int(np.prod([Ap.shape[len(ra) + i] for i in range(len(shared))]))
    n = int(np.prod([Bp.shape[len(shared) + i] for i in range(len(rb))]))
    out = np.ascontiguousarray(Ap).reshape(m, k) @ np.ascontiguousarray(Bp).reshape(k, n)
    return out.reshape([Ap.shape[i] for i in range(len(ra))] + [Bp.shape[len(shared) + i] for i in range(len(rb))]), ra + rb


def frun(ops, tensors):
    """Real value of one monomial on the real tensors (before the Wick sign)."""
    key = tuple(ops)
    if key not in ev.PLANS:
        ev.PLANS[key] = ev.make_plan(ops)
    sliced, (best, letters, e) = ev.PLANS[key]
    n = len(ops)

    def leaf(i, fix):
        t, s = ops[i]
        if t == 'E':
            return ('E', list(letters[i]), np.ones(1))
        A = tensors[t]
        if fix:
            idx = tuple(fix[c] if c in fix else slice(None) for c in s)
            A = A[idx]
            s = ''.join(c for c in s if c not in fix)
        if len(letters[i]) < len(s):
            A = np.einsum(s + '->' + ''.join(letters[i]), A)
        return ('T', list(letters[i]), A)

    def evl(mask, fix):
        if mask & (mask - 1) == 0:
            return leaf(mask.bit_length() - 1, fix)
        a, b = best[mask][2]
        A, B = evl(a, fix), evl(b, fix)
        if A[0] == 'T' and B[0] == 'E':
            A, B = B, A
        if A[0] == 'E':
            pk, arr = A[1], A[2]
            rg = A[3] if len(A) > 3 else []
            lb = B[1]
            pos = tuple(j for j, c in enumerate(pk) if c in lb)
            K = [pk[j] for j in pos]
            pk2 = [c for c in pk if c not in K]
            src, sgn = ev.split_map(len(pk), pos)
            U = arr[src] * sgn.reshape(sgn.shape + (1,) * (arr[src].ndim - 2))
            Bk, lbr = _pack(B[2], lb, K)
            out, lo = _contract2(U, ['%'] + ['#'] + rg, Bk, ['%'] + lbr)
            j = lo.index('#')
            out = np.moveaxis(out, j, 0)
            lo = lo[:j] + lo[j + 1:]
            return ('E', pk2, out, lo)
        out, lo = _contract2(A[2], A[1], B[2], B[1])
        return ('T', lo, out)

    tot = 0.0
    for vals in itertools.product(range(D), repeat=len(sliced)):
        r = evl((1 << n) - 1, dict(zip(sliced, vals)))
        tot += float(r[2][0]) if r[0] == 'E' else float(r[2])
    return tot


_TERMS = {}


def terms(name):
    if name not in _TERMS:
        _TERMS[name] = ev.read(name)
    return _TERMS[name]


def fevaluate(tensors, classes=ev.CLASSES, perturb=None, exact_sum=True):
    """Per-class values (unit weight, as in the files): each monomial contracted in float64, multiplied by its exact
    rational coefficient and summed exactly (Fractions), so that the only float64 error left is the roundoff inside
    each contraction, which differs between equivalent points.  exact_sum=False is the plain float64 sum (rounded
    coefficients; its error is common to equivalent points).  perturb = (class, index, factor) multiplies one
    coefficient (control)."""
    out = {}
    for name in classes:
        tot = Fr(0) if exact_sum else 0.0
        for j, (c, fs) in enumerate(terms(name)):
            if perturb and perturb[0] == name and perturb[1] == j:
                c = c * Fr(perturb[2])
            m = monomial_sign(fs) * frun(ev.prepare(fs), tensors)
            tot += c * Fr(m) if exact_sum else float(c) * m
        out[name] = float(tot) if exact_sum else tot
        if exact_sum:
            out[name + '_exact'] = tot
    if exact_sum:
        return {k: v for k, v in out.items() if not k.endswith('_exact')} | {'_exact': {k[:-6]: v for k, v in out.items() if k.endswith('_exact')}}
    return out


def ftotal(vals, w=None):
    """Weighted total; exact (Fractions) when fevaluate kept the exact class sums."""
    w = w or ev.weights()
    if '_exact' in vals:
        return float(sum(w[k] * v for k, v in vals['_exact'].items()))
    return sum(float(w[k]) * v for k, v in vals.items())


# ------------------------------------------------------------------ exact evaluation of the rounded data (CRT)
def crt_primes(n, start=699999):
    out, p = [], start
    while len(out) < n:
        p -= 1
        if p % 4 == 1 and sp.isprime(p):
            out.append(p)
    return out


def rounded_lorentzian(fr, K):
    """Frame data rounded to integers / 2^K (Fractions), Lorentzian components (as evaluate.Field.tensor expects)."""
    sc = mp.mpf(2) ** K
    out = {}
    for name, key in (('R', 'R'), ('G', 'G'), ('D', 'DG')):
        T = fr[key]
        A = np.zeros(T.shape, dtype=object)
        for idx, v in np.ndenumerate(T):
            A[idx] = Fr(int(mp.nint(v * sc)), 2 ** K)
        out[name] = A
    return out


def crt_class_values(Tr, p, classes=ev.CLASSES):
    """Per-class values mod p of the exact polynomial at the rounded data (evaluate.run on Field(p))."""
    F = ev.Field(p)
    tens = {k: F.tensor(v) for k, v in Tr.items()}
    out = {}
    for name in classes:
        tot = 0
        for c, fs in terms(name):
            tot = (tot + F.fr(c) * ev.run(ev.prepare(fs), tens, F)) % p
        out[name] = tot
    return out
