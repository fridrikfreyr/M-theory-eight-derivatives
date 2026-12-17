#!/usr/bin/env python3
"""cs_fit.py -- the local density of C ^ X8 on the uplift through eight fields, exactly.

cs.py gives at a point Y1_mu (the component of Xi with one four-dimensional leg), (*F ^ Y2)_0123 and (d omega~)_0123,
and (fit.py) the density in the units of L_red is
    CS = 3! 8! [ phi d omega~ + (sT/2) *F ^ Y2 ],     Y1 = d phi,   phi(F = 0) = 0 (the vacuum constant of phi is the
charge shift delta N, kept separate),     d omega~ = 3 sG - (sT sA/4) F ^ *F,
so the 'Phi F^2' term phi_4 (F ^ *F) is kept.  Y1 contains only the curvature at the point, i.e. (W, F, T), and no
nabla W, nabla T, so a local primitive can depend on F alone: phi = phi_2 + phi_4 + phi_6 (+ phi_8), fitted to the
gradients of the F invariants (F.F)^i (F.*F)^j of degree 2, 4, 6, 8 (parity odd ones included) from the exact
lambda orders of Y1 (s7cs logs in data/R5/points/, not distributed: configurations 1-12, lambda = -5..5).  That Y1 is such a gradient, with no W
dependence, is tested (redundant equations), not assumed.
"""
import glob, sys
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import common as cm                                       # noqa: E402
from fit import solve_q                                   # noqa: E402
import points as pts                                      # noqa: E402
from geometry import weyl_basis_4d, maxwell_jet_basis, bochner_basis, hodge4, raise4   # noqa: E402

CS_UNIT = 6 * 40320
SG, ST, SA, SJ = pts.SIGNS
BASES = None


def invs(F):
    """s = F_ab F^ab, q = F_ab (*F)^ab, exact."""
    Fu = raise4(F)
    s = sum(F[a, b] * Fu[a, b] for a in range(4) for b in range(4))
    q = sum(hodge4(F)[a, b] * Fu[a, b] for a in range(4) for b in range(4))
    return s, q


def dinvs(F, T):
    """ds_mu = 2 F^ab T_mu ab, dq_mu = 2 (*F)^ab T_mu ab."""
    Fu = raise4(F)
    sFu = raise4(hodge4(F))
    ds = [2 * sum(Fu[a, b] * T[m, a, b] for a in range(4) for b in range(4)) for m in range(4)]
    dq = [2 * sum(sFu[a, b] * T[m, a, b] for a in range(4) for b in range(4)) for m in range(4)]
    return ds, dq


def monos(deg):
    """(i, j) with 2i + 2j = deg: phi monomial s^i q^j."""
    return [(i, deg // 2 - i) for i in range(deg // 2, -1, -1)]


def grad_mono(i, j, s, q, ds, dq):
    return [(i * s ** (i - 1) * q ** j if i else 0) * ds[m] + (j * s ** i * q ** (j - 1) if j else 0) * dq[m]
            for m in range(4)]


def base(k, setname='s7'):
    global BASES
    BASES = BASES or (weyl_basis_4d(), maxwell_jet_basis(), bochner_basis())
    W, F, T, _ = pts.config(setname, k, 1, 1, BASES)
    return W, F, T


def lam_orders(csd, k, maxdeg=9):
    L = sorted(l for (s_, k_, l, m_) in csd if s_ == 's7' and k_ == k)
    A = [[l ** d for d in range(maxdeg + 1)] for l in L]
    out = []
    for comp in range(6):
        x, r, ok = solve_q(A, [csd[('s7', k, l, Q(1))][comp] for l in L])
        assert r == maxdeg + 1 and ok, (k, comp)
        out.append(x)
    return out


def fit_phi(logs=None, verbose=True):
    files = logs or sorted(glob.glob(str(cm.LOGS / 's7cs_*.log')) + glob.glob(str(cm.LOGS / 's7_w*.log'))
                           + glob.glob(str(cm.LOGS / 's7neg*.log')) + glob.glob(str(cm.LOGS / 's7zero*.log')))
    _, csd = cm.parse_vals(files)
    configs = sorted(set(k for (s_, k, l, m) in csd if s_ == 's7'))
    rows = {d: [] for d in (2, 4, 6, 8)}
    rhs = {d: [] for d in (2, 4, 6, 8)}
    even_orders_zero = True
    for k in configs:
        W, F, T = base(k)
        Y = lam_orders(csd, k)
        even_orders_zero &= all(Y[m][d] == 0 for m in range(4) for d in (0, 1, 2, 4, 6, 8))
        s, q = invs(F)
        ds, dq = dinvs(F, T)
        for deg in (2, 4, 6, 8):
            for m in range(4):
                rows[deg].append([grad_mono(i, j, s, q, ds, dq)[m] for (i, j) in monos(deg)])
                rhs[deg].append(Y[m][deg + 1])
    phi = {}
    ok = {}
    for deg in (2, 4, 6, 8):
        if deg == 8:                                   # lambda^9 of Y1: degree bound check only
            ok[8] = all(v == 0 for v in rhs[8])
            phi[8] = [Q(0)] * len(monos(8))
            continue
        x, r, cons = solve_q(rows[deg], rhs[deg])
        phi[deg] = x
        ok[deg] = cons and r == len(monos(deg))
        if verbose:
            print('Y1 at lambda^%d = d phi_%d: rank %d/%d, %d equations, consistent %s; phi_%d = %s'
                  % (deg + 1, deg, r, len(monos(deg)), len(rhs[deg]), cons, deg,
                     ' + '.join('%s s^%d q^%d' % (c, i, j) for c, (i, j) in zip(x, monos(deg)) if c)))
    if verbose:
        print('Y1 has no even orders and no lambda^1: %s; lambda^9 zero: %s' % (even_orders_zero, ok[8]))
    return phi, ok, even_orders_zero


def phi_value(phi, F):
    s, q = invs(F)
    return sum(c * s ** i * q ** j for deg in (2, 4, 6) for c, (i, j) in zip(phi[deg], monos(deg)))


def density_at(phi, F, piece):
    """CS density in L_red units at a point with Chern-Simons pieces piece = [Y1_0..3, sY2, dom]."""
    sY2, dom = piece[4], piece[5]
    return CS_UNIT * (phi_value(phi, F) * dom + Q(ST, 2) * sY2)


def split_at(phi, F, piece):
    sY2, dom = piece[4], piece[5]
    return CS_UNIT * phi_value(phi, F) * dom, CS_UNIT * Q(ST, 2) * sY2


if __name__ == '__main__':
    fit_phi()
