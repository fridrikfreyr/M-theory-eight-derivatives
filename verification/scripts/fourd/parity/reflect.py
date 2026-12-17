#!/usr/bin/env python3
"""reflect.py -- the Gauntlett-Varela uplift commutes with parity, exactly, at stored configurations.

Active parity in four dimensions: (g, A) -> (p*g, p*A) with p orientation reversing and A a polar one-form, the
orientation (eps_0123 = +1) kept fixed.  At a point, in an oriented orthonormal frame, the data J = (W, F, T = nabla F)
go to rho.J, rho = diag(+-1) acting on every frame index.  The claim is that the uplift (eq:W2-uplift,
geometry.uplift with points.SIGNS) maps it to the eleven-dimensional parity image,
    R(rho.J) = rho.R(J),   G(rho.J) = -rho.G(J),   nabla G(rho.J) = -rho.nabla G(J),
with rho extended by the identity on the internal frame, so that every monomial with b four-forms and e epsilons is
multiplied by (-1)^(b+e) = +1 (audit_classes.py).  Checked here, exactly (fractions):
  U1  the coordinate jets of the metric (fibre connection included) transform as tensors under rho;
  U2  Hodge star: *(rho.F) = -rho.(*F) with fixed orientation; the Freund-Rubin term and the J ^ *F term of G flip
      separately; the full R, G, nabla G transform as stated;
  U3  the eleven-dimensional field equations hold on the reflected uplift;
  U4  the Chern-Simons pieces of cs.py: Y1 is a polar one-form, (*F ^ Y2)_0123 and (d omega~)_0123 are invariant, so
      the C ^ X8 density of cs_fit (phi even) is pointwise invariant;
  U5  class values (mod p) of the action on J and rho.J are equal (every class, or the parity-odd ones with --odd-only);
controls (must fail / behave as stated):
  C1  a proper rotation by 90 degrees in the (1,2) plane: G(R.J) = +R.G(J) (no sign), as it must;
  C2  wrong Hodge-star sign (the star of the reflected orientation, i.e. sT -> -sT on the reflected data): G is no
      longer the parity image and the field equations fail;
  C3  reflection without A3 -> -A3: the parity-odd classes change sign (Lodd, g231, ...);
  C4  an inserted odd eleven-dimensional scalar, G_abcd G^cdef G_ef^ab (b = 3, e = 0), changes sign under parity.
Configurations: s7 (generic mixed chirality, seeds of points.py), se7 (with a Bochner tensor on the base).
Usage (from the verification directory, after python3 setup_action.py):
    OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/fourd/parity/reflect.py [--configs s7:1,s7:2,se7:1]
        [--axes 0,1,2,3] [--prime 699961] [--full s7:1]
Cost (measured): uplift 3 s, field equations 0.2 s, an odd class 0.2-6 s; all 15 classes 17 s per point.
Memory: fraction arrays of 11^5 entries (nabla G), under 1 GB; the evaluator peaks at about 1.6 GB.
"""
import argparse, itertools, sys, time
from fractions import Fraction as Q
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import points as pts                                                       # noqa: E402
import evaluate as ev                                                      # noqa: E402
import cs                                                                  # noqa: E402
from geometry import (D, Config, jets, uplift, eom_residuals, hodge4, weyl_basis_4d, maxwell_jet_basis,  # noqa: E402
                      bochner_basis, zeros)

ODD = ['Lodd', 'g231', 'g053', 'g151', 'g071']        # classes with an epsilon (audit_classes.py)


def act(L, X):
    """(L.X)_{a1..an} = L_a1^b1 ... L_an^bn X_{b1..bn} for an object array X with every axis of length len(L)."""
    out = X
    for ax in range(X.ndim):
        out = np.moveaxis(np.tensordot(L, out, axes=([1], [ax])), 0, ax)
    return out


def lift(L4):
    L = np.array([[Q(int(i == j)) for j in range(D)] for i in range(D)], dtype=object)
    L[:4, :4] = L4
    return L


def det4(L):
    return Q(round(np.linalg.det(np.array(L, dtype=float))))


def refl(i):
    L = np.array([[Q(int(a == b)) for b in range(4)] for a in range(4)], dtype=object)
    L[i, i] = Q(-1)
    return L


def rot12():
    L = np.array([[Q(0)] * 4 for _ in range(4)], dtype=object)
    L[0, 0] = L[3, 3] = Q(1)
    L[1, 2], L[2, 1] = Q(-1), Q(1)
    return L


def same(A, B):
    return all(x == y for x, y in zip(A.flat, B.flat))


def nonzero(A):
    return any(x != 0 for x in A.flat)


def data(spec, bases):
    s, k = spec.split(':')
    W, F, T, RK = pts.config(s, int(k), 1, 1, bases)
    return W, F, T, RK


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', default='s7:1,s7:2,s7:3,se7:1')
    ap.add_argument('--prime', type=int, default=699961)
    ap.add_argument('--axes', default='0,1,2,3', help='reflected axes (C2-C4 run with axis 1)')
    ap.add_argument('--full', default='', help='configuration at which every class is evaluated (about 35 s)')
    a = ap.parse_args(argv)
    sG, sT, sA, sJ = pts.SIGNS
    bases = (weyl_basis_4d(), maxwell_jet_basis(), bochner_basis())
    Fp = ev.Field(a.prime)
    claims = []

    def claim(name, ok):
        claims.append((name, bool(ok)))
        print('%s  %s' % ('PASS' if ok else 'FAIL', name), flush=True)

    G3 = [(Q(1), ('G:abcd', 'G:cdef', 'G:efab'))]              # C4: an odd eleven-dimensional scalar
    for spec in a.configs.split(','):
        t0 = time.time()
        W, F, T, RK = data(spec, bases)
        c = Config(W, F, T, RK, sG, sT, sA, sJ)
        R, G, DG, _ = uplift(c)
        j0 = jets(c)
        e, m = eom_residuals(R, G, DG)
        claim('%s: uplift solves the field equations (reference)' % spec, not nonzero(e) and not nonzero(m))
        Y1, sY2, dom = cs.pieces(R, F, sG, sT, sA)
        vals = ev.evaluate(R, G, DG, Fp, ODD)
        g3 = ev.evaluate(R, G, DG, Fp, ['x'], {'x': G3})['x']
        for i in map(int, a.axes.split(',')):
            L4 = refl(i)
            L = lift(L4)
            Wr, Fr, Tr = act(L4, W), act(L4, F), act(L4, T)
            cr = Config(Wr, Fr, Tr, RK, sG, sT, sA, sJ)
            jr = jets(cr)
            tag = '%s, x%d -> -x%d' % (spec, i, i)
            # U1: metric jets (Freund-Rubin metric, fibre connection eta = dy + 2 sigma + sA A/2) are tensors
            claim('U1 %s: metric jets c0, c1, c2 transform as tensors' % tag,
                  same(jr[0], act(L, j0[0])) and same(jr[1], act(L, j0[1])) and same(jr[2], act(L, j0[2])))
            # U2: Hodge star and the two terms of G separately, then R, G, nabla G
            claim('U2 %s: *(rho F) = -rho(*F)' % tag, same(hodge4(Fr), -act(L4, hodge4(F))))
            gfr = uplift(Config(Wr, Fr, Tr, RK, sG, 0, sA, sJ))[1]
            gfr0 = uplift(Config(W, F, T, RK, sG, 0, sA, sJ))[1]
            gj = uplift(Config(Wr, Fr, Tr, RK, 0, sT, sA, sJ))
            gj0 = uplift(Config(W, F, T, RK, 0, sT, sA, sJ))
            claim('U2 %s: Freund-Rubin term flips' % tag, nonzero(gfr0) and same(gfr, -act(L, gfr0)))
            claim('U2 %s: J ^ *F term and its derivative flip' % tag,
                  nonzero(gj0[1]) and same(gj[1], -act(L, gj0[1])) and same(gj[2], -act(L, gj0[2])))
            Rr, Gr, DGr, _ = uplift(cr)
            claim('U2 %s: R -> rho R, G -> -rho G, nabla G -> -rho nabla G' % tag,
                  same(Rr, act(L, R)) and same(Gr, -act(L, G)) and same(DGr, -act(L, DG)))
            er, mr = eom_residuals(Rr, Gr, DGr)
            claim('U3 %s: field equations on the reflected uplift' % tag, not nonzero(er) and not nonzero(mr))
            Y1r, sY2r, domr = cs.pieces(Rr, Fr, sG, sT, sA)
            claim('U4 %s: Y1 polar, (*F^Y2)_0123 and (d omega~)_0123 invariant' % tag,
                  [Y1r[k] for k in range(4)] == [L4[k, k] * Y1[k] for k in range(4)] and sY2r == sY2 and domr == dom)
            vr = ev.evaluate(Rr, Gr, DGr, Fp, ODD)
            claim('U5 %s: parity-odd classes %s invariant mod %d' % (tag, ','.join(ODD), a.prime), vr == vals)
            if i == 1:
                # C2: wrong Hodge-star sign on the reflected data
                Rw, Gw, DGw, _ = uplift(Config(Wr, Fr, Tr, RK, sG, -sT, sA, sJ))
                ew, mw = eom_residuals(Rw, Gw, DGw)
                claim('C2 %s: wrong star sign is not the parity image' % tag, not same(Gw, -act(L, G)))
                claim('C2 %s: wrong star sign violates the field equations' % tag, nonzero(ew) or nonzero(mw))
                # C3: reflection without A3 -> -A3
                vbad = ev.evaluate(Rr, -Gr, -DGr, Fp, ODD)
                claim('C3 %s: without A3 -> -A3 every odd class flips (and is nonzero)' % tag,
                      all(vals[k] != 0 and vbad[k] == (-vals[k]) % a.prime for k in ODD))
                g3r = ev.evaluate(Rr, Gr, DGr, Fp, ['x'], {'x': G3})['x']
                claim('C4 %s: inserted odd scalar G^3 flips (value %d)' % (tag, g3), g3 != 0 and g3r == (-g3) % a.prime)
        # C1: a proper rotation, no sign
        L4 = rot12()
        L = lift(L4)
        Rr, Gr, DGr, _ = uplift(Config(act(L4, W), act(L4, F), act(L4, T), RK, sG, sT, sA, sJ))
        claim('C1 %s: proper rotation, G -> +R G (det = %s)' % (spec, det4(L4)),
              same(Rr, act(L, R)) and same(Gr, act(L, G)) and same(DGr, act(L, DG)) and not same(Gr, -act(L, G)))
        print('   %s done in %.0f s' % (spec, time.time() - t0), flush=True)
    if a.full:
        t0 = time.time()
        W, F, T, RK = data(a.full, bases)
        L4 = refl(1)
        R, G, DG, _ = uplift(Config(W, F, T, RK, sG, sT, sA, sJ))
        Rr, Gr, DGr, _ = uplift(Config(act(L4, W), act(L4, F), act(L4, T), RK, sG, sT, sA, sJ))
        v0 = ev.evaluate(R, G, DG, Fp)
        v1 = ev.evaluate(Rr, Gr, DGr, Fp)
        tot0, tot1 = ev.total(v0, Fp), ev.total(v1, Fp)
        claim('U5 %s, x1 -> -x1: all 15 classes equal mod %d, total %d' % (a.full, a.prime, tot0),
              v0 == v1 and tot0 == tot1)
        print('   full evaluation %.0f s' % (time.time() - t0))
    npass = sum(ok for _, ok in claims)
    print('%d PASS, %d FAIL' % (npass, len(claims) - npass))
    return claims


if __name__ == '__main__':
    cl = main()
    sys.exit(0 if all(ok for _, ok in cl) else 1)
