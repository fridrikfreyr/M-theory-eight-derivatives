#!/usr/bin/python3
"""check_aggp.py -- regression for the (c,c,0) uplift through the STU embedding of Azizi-Godazgar-Godazgar-Pope
(1606.06954v1).  Every check has a failing control.

Run from the verification directory (after python3 setup_action.py; part A reads input/action/):
    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/masses/cc0/check_aggp.py     # ~4 min, < 1 GB

A. On the one-scalar configuration the coordinate-basis construction (aggp.py) reproduces the explicit uplift (so4.py,
   2304.12340 App. C): every class of the eight-derivative density agrees at c = 0.3.
B. 11d field equations at c = 0.3, two generic points, for FP's (c,c,0) solution read in CLP variables:
   (zt1, zt2, z3) = (c u, c u, -c^2 u), with A_{alpha 67} corrected (d alpha_3 -> d alpha_2 in the last term).
   Controls: A_{alpha 67} as printed fails; the other relative sign of the Hodge-dual terms fails.
C. Supersymmetry (integrability of the Killing spinor equation, calibrated by 32 on AdS4 x S7): (c,0,0) 16;
   FP's (c,c,0) with z3 = -c^2 u has 4; the same with z3 = +c^2 u has 0, as does z3 = 0.  The field equations alone do
   not fix z3 (each scalar decouples once one of z, zt vanishes); supersymmetry does.
D. Record of a tension, not a check of the solution: the A1 tensor of de Wit-Nicolai on the 56-bein of AGGP sec. 4 gives
   gravitino masses |1 - z1 z2 z3| / sqrt(prod(1 - |z_i|^2)) (all sign variants of conjugation), i.e. W = 1 - z1z2z3 in
   the disk variables z = tanh(lambda/2) e^{i sigma}, while the 11d test C selects FP's W = 1 + z1z2z3 in the same
   variables.  The 11d test is the one that bears on the solution used; D is kept so the discrepancy (a sign in our
   transcription of T, or in AGGP's phi^(i) relative to their uplift) stays visible.
"""
import itertools
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggp  # noqa: E402
import kse   # noqa: E402

NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


u = 1 - aggp.r**2
c = aggp.cs
CV = mp.mpf('0.3')
X1 = [mp.mpf('0.43'), mp.mpf('1.1'), mp.mpf('0.9'), 0, mp.mpf('0.7'), mp.mpf('0.6'), mp.mpf('0.5')]
X2 = [mp.mpf('0.71'), mp.mpf('0.8'), mp.mpf('1.3'), 0, mp.mpf('1.2'), mp.mpf('0.3'), mp.mpf('1.0')]
CC0 = [(0, c * u), (0, c * u), (-c**2 * u, 0)]


def geo(zz, x0, **kw):
    g, G, _ = aggp.build(zz, **kw)
    return aggp.geometry(aggp.compile_(g, G), x0, CV)


print('A. one-scalar configuration against the explicit uplift')
import series_point as spt  # noqa: E402
import sevaluate as se      # noqa: E402
se.ev.CAP = 3e6
av, bv = X1[4], X1[5]
th = mp.acos(mp.sqrt(mp.cos(av)**2 + mp.sin(av)**2 * mp.cos(bv)**2))
out, jf, sgf = spt.setup()
with mp.workdps(40):
    jv = jf(X1[0], th, CV)
    T = {}
    for n, (keys, f) in out.items():
        arr = np.zeros((1,) + (11,) * len(keys[0]))
        for k, x in zip(keys, f(*jv)):
            arr[(0,) + k] = float(mp.re(-1j * x if n in ('G', 'D') else x))
        T[n] = arr
v1 = se.sevaluate(T, 1)
Rf, Gf, nabf, gm = geo([(0, c * u), (0, 0), (0, 0)], X1)
v2 = se.sevaluate({'R': Rf.real[None], 'G': (-1j * Gf).real[None], 'D': (-1j * nabf).real[None]}, 1)
worst = max(abs(v1[k][0] - v2[k][0]) / (abs(v1[k][0]) + 1) for k in v1)
claim('A1 all 15 classes agree (relative)', worst < 1e-10, '%.1e' % worst)
Rb, Gb, nb, _ = geo([(0, c * u * mp.mpf('1.01')), (0, 0), (0, 0)], X1)
vb = se.sevaluate({'R': Rb.real[None], 'G': (-1j * Gb).real[None], 'D': (-1j * nb).real[None]}, 1)
claim('A1 control: c -> 1.01 c on one side changes g080 by > 1e-3 relative',
      abs(vb['g080'][0] - v1['g080'][0]) / abs(v1['g080'][0]) > 1e-3)

print('B. field equations on (c,c,0)')
for x0 in (X1, X2):
    e, m = aggp.eom_frame(*geo(CC0, x0)[:3], sigma=1)
    claim('B1 FP (c,c,0), A67 corrected, point %s: Einstein, Maxwell' % [float(v) for v in x0[:3]],
          e < 1e-11 and m < 1e-11, '%.1e %.1e' % (e, m))
e, m = aggp.eom_frame(*geo(CC0, X1, A67_printed=True)[:3], sigma=1)
claim('B2 control: A67 as printed fails', max(e, m) > 1e-4, '%.1e %.1e' % (e, m))
e, m = aggp.eom_frame(*geo(CC0, X1, star_sign=1)[:3], sigma=1)
claim('B2 control: the other sign of the Hodge-dual terms fails', max(e, m) > 1e-3, '%.1e %.1e' % (e, m))
e, m = aggp.eom_frame(*geo([(0, c * u), (0, c * u), (c**2 * u, 0)], X1)[:3], sigma=1)
claim('B3 (the field equations do not fix z3: z3 = +c^2 u also solves them)', max(e, m) < 1e-11, '%.1e %.1e' % (e, m))

print('C. Killing spinor integrability')
g, G, _ = aggp.build([(0, c * u), (0, 0), (0, 0)])
R0, G0, n0, _ = aggp.geometry(aggp.compile_(g, G), X1, mp.mpf(0))
nk = lambda S: int(np.sum(S < 1e-9))
claim('C1 AdS4 x S7: 32 (kappa = 1, sR = 1)', nk(kse.integrability(R0, G0, n0, 1, 1)) == 32)
claim('C1 control: sR = -1 gives 0', nk(kse.integrability(R0, G0, n0, 1, -1)) == 0)
for lab, zz, want in (('(c,0,0)', [(0, c * u), (0, 0), (0, 0)], 16), ('FP (c,c,0), z3 = -c^2 u', CC0, 4),
                      ('control z3 = +c^2 u', [(0, c * u), (0, c * u), (c**2 * u, 0)], 0),
                      ('control z3 = 0', [(0, c * u), (0, c * u), (0, 0)], 0)):
    for x0 in (X1, X2):
        S = kse.integrability(*geo(zz, x0)[:3], 1, 1)
        claim('C2 %s, point %s: kernel %d' % (lab, [float(v) for v in x0[:2]], want), nk(S) == want,
              '(s_%d = %.1e, s_%d = %.1e)' % (nk(S), S[nk(S) - 1] if nk(S) else 0, nk(S) + 1, S[nk(S)]))

print('D. A1 tensor on the AGGP 56-bein (record of a tension)')


def X4(idx):
    t = np.zeros((8,) * 4)
    for p in itertools.permutations(range(4)):
        t[tuple(idx[q] for q in p)] = kse.sign_sorted(p)
    return t


o = lambda *a: [x - 1 for x in a]
Cp = [X4(o(1, 2, 3, 4)) + X4(o(5, 6, 7, 8)), X4(o(1, 2, 5, 6)) + X4(o(3, 4, 7, 8)), X4(o(1, 2, 7, 8)) + X4(o(3, 4, 5, 6))]
Cm = [X4(o(1, 2, 3, 4)) - X4(o(5, 6, 7, 8)), X4(o(1, 2, 5, 6)) - X4(o(3, 4, 7, 8)), X4(o(1, 2, 7, 8)) - X4(o(3, 4, 5, 6))]
I8 = np.eye(8)
d2 = 0.5 * (np.einsum('ik,jl->ijkl', I8, I8) - np.einsum('il,jk->ijkl', I8, I8))


def A1(lam, sig):
    V = np.eye(128, dtype=complex)
    for i in range(3):
        CC = np.einsum('ijmn,mnkl->ijkl', Cp[i], Cp[i])
        uu = (d2 + 0.25 * (np.cosh(lam[i] / 2) - 1) * CC).reshape(64, 64).astype(complex)
        vv = (-0.5 * np.sinh(lam[i] / 2) * (np.cos(sig[i]) * Cp[i] - 1j * np.sin(sig[i]) * Cm[i])).reshape(64, 64)
        V = V @ np.block([[uu, vv], [vv.conj(), uu.conj()]])
    U, Vv = V[:64, :64].reshape((8,) * 4), V[:64, 64:].reshape((8,) * 4)
    inner = np.einsum('imJK,jmKI->ijJI', U, U.conj()) - np.einsum('imJK,jmKI->ijJI', Vv, Vv.conj())
    T = np.einsum('klIJ,ijJI->ijkl', U.conj() + Vv.conj(), inner)
    return 4 / 21 * np.einsum('kikj->ij', T)


rng = np.random.default_rng(7)
s0 = np.linalg.svd(A1([0, 0, 0], [0, 0, 0]), compute_uv=False)[0]
okm = okp = True
for _ in range(3):
    lam, sig = rng.uniform(0.2, 1.2, 3), rng.uniform(0, 2 * np.pi, 3)
    s = np.linalg.svd(A1(lam, sig), compute_uv=False) / s0
    z = np.tanh(lam / 2) * np.exp(1j * sig)
    den = np.sqrt(np.prod(1 - abs(z)**2))
    for sg, flag in ((-1, 'm'), (1, 'p')):
        vals = [abs(1 + sg * np.prod([z[i].conjugate() if cj[i] else z[i] for i in range(3)])) / den
                for cj in itertools.product((0, 1), repeat=3)]
        hit = all(np.min(np.abs(s - v)) < 1e-9 for v in vals) and all(np.min(np.abs(np.array(vals) - x)) < 1e-9 for x in s)
        if flag == 'm':
            okm &= hit
        else:
            okp &= hit
claim('D1 the eight gravitino masses are |1 - z1 z2 z3|/sqrt(prod(1-|z|^2)) and its conjugation variants', okm)
claim('D1 control: |1 + z1 z2 z3| variants do not match', not okp)

print('\n%d PASS, %d FAIL' % (NPASS, NFAIL))
raise SystemExit(1 if NFAIL else 0)
