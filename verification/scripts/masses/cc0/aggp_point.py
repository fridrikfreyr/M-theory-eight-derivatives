#!/usr/bin/python3
"""aggp_point.py -- a short subset of check_aggp.py for the (c,c,0) uplift at one point.  Writes nothing.

Run from the verification directory:
    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/masses/cc0/aggp_point.py      # see the guide for time

The claims, tolerances and controls below are copied from check_aggp.py (same names), at its first point X1 only:
B1 (field equations of the Freedman-Pufu (c,c,0) solution with A_{alpha 67} corrected), the control of B2 with
A_{alpha 67} as printed in 1606.06954v1, C1 (32 Killing spinor integrability directions on AdS4 x S7 and its
control) and C2 for FP's (c,c,0) (kernel 4) and the control z3 = +c^2 u (kernel 0).  Left out: A (the one-scalar
limit through all 15 classes of the action, which reads input/action/), the second point, the Hodge-sign control,
B3, the (c,0,0) and z3 = 0 rows of C2, and D.  Run check_aggp.py for all 19 claims.
"""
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
CC0 = [(0, c * u), (0, c * u), (-c**2 * u, 0)]


def geo(zz, x0, **kw):
    g, G, _ = aggp.build(zz, **kw)
    return aggp.geometry(aggp.compile_(g, G), x0, CV)


print('B. field equations on (c,c,0)')
gcc0 = geo(CC0, X1)
e, m = aggp.eom_frame(*gcc0[:3], sigma=1)
claim('B1 FP (c,c,0), A67 corrected, point %s: Einstein, Maxwell' % [float(v) for v in X1[:3]],
      e < 1e-11 and m < 1e-11, '%.1e %.1e' % (e, m))
e, m = aggp.eom_frame(*geo(CC0, X1, A67_printed=True)[:3], sigma=1)
claim('B2 control: A67 as printed fails', max(e, m) > 1e-4, '%.1e %.1e' % (e, m))

print('C. Killing spinor integrability')
g, G, _ = aggp.build([(0, c * u), (0, 0), (0, 0)])
R0, G0, n0, _ = aggp.geometry(aggp.compile_(g, G), X1, mp.mpf(0))
nk = lambda S: int(np.sum(S < 1e-9))
claim('C1 AdS4 x S7: 32 (kappa = 1, sR = 1)', nk(kse.integrability(R0, G0, n0, 1, 1)) == 32)
claim('C1 control: sR = -1 gives 0', nk(kse.integrability(R0, G0, n0, 1, -1)) == 0)
for lab, zz, want in (('FP (c,c,0), z3 = -c^2 u', CC0, 4),
                      ('control z3 = +c^2 u', [(0, c * u), (0, c * u), (c**2 * u, 0)], 0)):
    for x0 in (X1,):
        S = kse.integrability(*(gcc0 if zz is CC0 else geo(zz, x0))[:3], 1, 1)
        claim('C2 %s, point %s: kernel %d' % (lab, [float(v) for v in x0[:2]], want), nk(S) == want,
              '(s_%d = %.1e, s_%d = %.1e)' % (nk(S), S[nk(S) - 1] if nk(S) else 0, nk(S) + 1, S[nk(S)]))

print('\n%d PASS, %d FAIL' % (NPASS, NFAIL))
raise SystemExit(1 if NFAIL else 0)
