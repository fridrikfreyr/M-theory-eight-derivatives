#!/usr/bin/python3
"""twist_action_point.py -- short test of the published action on the near horizon of the universal twist.

A one-prime version of part D of universal_twist.py, for a reader who wants to see the action itself enter a
black-hole number without running the full `--slow` mode.  It evaluates every local operator of input/action/ (through
scripts/fourd/evaluate.py, which first checks input/action/) on the eleven-dimensional uplift of the near horizon
AdS2 x H2 of the static black hole of the universal twist, modulo one prime, and checks

  P1  the weighted sum of all local classes is congruent to 149760, the value that universal_twist.py --slow
      reconstructs from three primes and confirms at a fourth (claim D1 there).  A single congruence is a check of
      that value, not a reconstruction: a wrong total passes with probability about 1/p.
  P1c control: with the weight of g240 raised by one the congruence fails.
  P2  with the two Chern--Simons densities computed by universal_twist.py part C (-576 and +2880), the total
      149760 - 576 + 2880 is the BCHR density 152064 (claim D3 there): Lambda = -33/16.

Run from the verification directory, after python3 setup_action.py:
    OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/twist_action_point.py [p]
default p = 699793; about 20 s and 1.7 GB on one core.
"""
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                  # universal_twist.py (inserts ../fourd itself)
import universal_twist as ut                   # noqa: E402  (no top-level execution: main() is guarded)

NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def main():
    t0 = time.time()
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 699793
    import evaluate as ev                      # scripts/fourd, on the path through universal_twist
    import fit
    W, F, T, ok = ut.nh_data()
    R, G, DG, _ = ut.uplift(ut.Config(W, F, T, ut.cp3_curvature(), *ut.SIGNS))
    w = ev.weights()                           # checks input/action/ first (require_action)
    classes = list(ev.CLASSES)
    terms = {c: ev.read(c) for c in classes}
    vals = ev.evaluate(R, G, DG, ev.Field(p), classes, terms)
    res = sum(fit.modq(w[c], p) * vals[c] for c in classes) % p
    bad = (res + vals['g240']) % p
    claim('P1 whole local action on the universal-twist near horizon = 149760 modulo %d' % p,
          ok and res == 149760 % p, res)
    claim('P1c control: weight of g240 + 1 breaks the congruence', bad != 149760 % p, bad)
    L_phi, L_ex = -576, 2880                   # universal_twist.py C3
    claim('P2 149760 + (-576) + 2880 = 152064 (BCHR), Lambda = -152064/73728 = -33/16',
          149760 + L_phi + L_ex == 152064 and Fr(-152064, 73728) == Fr(-33, 16))
    print('%d passed, %d failed (%.0f s)' % (NPASS, NFAIL, time.time() - t0))
    sys.exit(1 if NFAIL else 0)


if __name__ == '__main__':
    main()
