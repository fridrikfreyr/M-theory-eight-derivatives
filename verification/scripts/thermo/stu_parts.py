#!/usr/bin/python3
"""stu_parts.py -- selected parts of stu_unequal.py, which takes about 5 min in full (test entry point).

  python3 -E -s -B scripts/thermo/stu_parts.py F          stored A16 node table and certificate (a few seconds)
  python3 -E -s -B scripts/thermo/stu_parts.py A,E,F      branch and field theory, quadrature, stored table

The parts are those of stu_unequal.py: A exact BPS branch and field theory, B eleven-dimensional uplift, C float64
evaluator, D the two pieces of A3 ^ X8, E level-set quadrature, F the stored A16 node table.  They run in the order
A..F.  Each starts at the working precision of the full script (60 digits; part C raises it to 90 when it imports
stu_bh.py, and part D sets its own), so each claim is evaluated exactly as in the full run.  Prints one PASS/FAIL line
per claim and '<n> passed, <m> failed'; exit status 1 on any failure.
"""
import sys
import time
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stu_unequal as su   # noqa: E402

PARTS = {'A': su.part_A, 'B': su.part_B, 'C': su.part_C, 'D': su.part_D, 'E': su.part_E, 'F': su.part_F}


def main():
    if len(sys.argv) != 2 or not set(sys.argv[1].replace(',', '')) <= set(PARTS):
        sys.exit('usage: stu_parts.py PARTS   (comma-separated letters from A,B,C,D,E,F)')
    want = sorted(set(sys.argv[1].replace(',', '')))
    t0 = time.time()
    for p in want:
        mp.mp.dps = 60
        PARTS[p]()
    print('%d passed, %d failed (%.0f s; parts %s)' % (su.NPASS, su.NFAIL, time.time() - t0, ','.join(want)))
    sys.exit(1 if su.NFAIL else 0)


if __name__ == '__main__':
    main()
