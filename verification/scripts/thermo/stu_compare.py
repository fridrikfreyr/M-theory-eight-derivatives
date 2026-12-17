#!/usr/bin/python3
"""stu_compare.py -- the A16 comparison of sec:W3-ads4 and app:W2-tests from the stored node table (test entry point).

At the unequal-flux horizon A16 (n = -(7/20, 3/5, 9/20, 3/5), genus 2, k = 1) the first-order entropy at fixed charges
is the sum of three pieces, in units of N dS/S0 (Lambda = k N dS/S0 + (3/2)(k^2 - 1)/24, so Lambda = N dS/S0 at k = 1):

  Lambda_loc  the local terms of the action, -(4 v1/73728) <Dt^(2/3) L> over S^7
  Lambda_Phi  the displacement shift (3/2) Phi_h at fixed Page charge, counted once
  Lambda_ex   the exact part of the four-form in A3 ^ X8, -(4 v1/73728) <Dt^(2/3) L_ex>

The pieces are summed from data/R7/A16_nodes.json with the formulas of part F of stu_unequal.py (stu_unequal.totals),
which also checks their convergence between rules; nothing is recomputed here (stu_node.py recomputes one node).
The sum on the finest rule (16,12) is compared with the twisted index on the branch of app:W2-tests, evaluated exactly
by stu_unequal.lam_ft (part A2).  The field-theory value was known before the gravity calculation; nothing is fitted.

  P1  the three pieces to the eight decimals printed in app:W2-tests, the exact part about -0.031 (sec:W3-ads4)
  P2  Lambda_grav - Lambda_FT to the two digits printed (+2.2e-7), and |Lambda_grav - Lambda_FT| < 2e-6, the estimated
      rounding uncertainty; Lambda_grav = -2.398429 to six decimals (sec:W3-ads4)
  P3  the same sum on rule (12,10) (quadrature)
  P4  controls: without the exact part, without the Page shift, or with the Page shift counted twice, the comparison
      fails; the other branch (1 - Delta) of the index is far from the gravity value

Run (from the verification directory): OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/stu_compare.py
(a few seconds, 0.1 GB).  Writes nothing.
"""
import json
import sys
import time
from pathlib import Path

import mpmath as mp
import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stu_unequal as su   # noqa: E402

TOL = mp.mpf('2e-6')       # the estimated rounding uncertainty of the local terms (app:W2-tests)
NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def printed(v, s):
    """v agrees with the printed decimal string s to its last digit (rounding)."""
    return abs(v - mp.mpf(s)) <= mp.mpf(10) ** -len(s.split('.')[1]) / 2


def main():
    t0 = time.time()
    ai = su._action_input()
    T = json.loads(ai.frozen(su.NODES, su.SHA256[su.NODES.name]).read_text())
    v1 = mp.mpf(T['v1'])
    r = 1 / sp.sqrt(193)
    Dl = [(1 + 9 * r) / 2, (1 - r) / 2, (1 - 7 * r) / 2, (1 - r) / 2]
    _, LFT = su.lam_ft(Dl)
    _, Lother = su.lam_ft([1 - d for d in Dl])
    LFT, Lother = mp.mpf(sp.N(LFT, 50)), mp.mpf(sp.N(Lother, 50))
    res = {rule: su.totals(T['rules'][rule], v1) for rule in ('12,10', '16,12')}
    f = res['16,12']
    grav = f['loc'] + f['LPhi'] + f['ex']
    print('      rule 16,12: Lambda_loc = %s  Lambda_Phi = %s  Lambda_ex = %s  sum = %s' % (
        mp.nstr(f['loc'], 12), mp.nstr(f['LPhi'], 12), mp.nstr(f['ex'], 12), mp.nstr(grav, 12)))
    print('      twisted index: Lambda_FT = -63601/24192 + 77495 sqrt(193)/4669056 = %s' % mp.nstr(LFT, 16))
    claim('P1 pieces as printed: local %s (-2.37468126), Page shift %s (+0.00675307), exact part %s (-0.03050032, '
          'about -0.031)' % (mp.nstr(f['loc'], 10), mp.nstr(f['LPhi'], 10), mp.nstr(f['ex'], 10)),
          printed(f['loc'], '-2.37468126') and printed(f['LPhi'], '0.00675307') and printed(f['ex'], '-0.03050032')
          and printed(f['ex'], '-0.031'))
    d = grav - LFT
    claim('P2 Lambda_grav = %s = -2.398429 to six decimals; Lambda_grav - Lambda_FT = %s (printed +2.2e-7), '
          'within the rounding uncertainty %s' % (mp.nstr(grav, 10), mp.nstr(d, 3), mp.nstr(TOL, 1)),
          printed(grav, '-2.398429') and printed(d * 10 ** 7, '2.2') and abs(d) < TOL)
    g12 = res['12,10']['loc'] + res['12,10']['LPhi'] + res['12,10']['ex']
    claim('P3 rule 12,10: sum %s, Lambda_grav - Lambda_FT = %s; the two rules differ by %s'
          % (mp.nstr(g12, 10), mp.nstr(g12 - LFT, 3), mp.nstr(abs(grav - g12), 2)), abs(g12 - LFT) < TOL)
    ctl = {'without the exact part': grav - f['ex'], 'without the Page shift': grav - f['LPhi'],
           'Page shift twice': grav + f['LPhi']}
    claim('P4 controls: %s; other branch of the index %s'
          % ('; '.join('%s %s' % (k, mp.nstr(v - LFT, 3)) for k, v in ctl.items()), mp.nstr(Lother - grav, 3)),
          all(abs(v - LFT) > 100 * TOL for v in ctl.values()) and abs(Lother - grav) > 100 * TOL)
    print('%d passed, %d failed (%.0f s)' % (NPASS, NFAIL, time.time() - t0))
    sys.exit(1 if NFAIL else 0)


if __name__ == '__main__':
    main()
