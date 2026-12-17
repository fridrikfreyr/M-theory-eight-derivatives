#!/usr/bin/python3
"""compare_c00.py -- compare the frozen gravity record along (c,0,0) with the predicted series.

Run from the verification directory:
    python3 -E -s -B scripts/masses/cc0/compare_c00.py [--control]      # < 1 s, 20 MB

Reads the gravity record data/R6/c00_gravity.json and the prediction data/R6/prediction_cc0.json (key
deltaF_over_n_c00), both checksum-checked, and applies the pre-registered decision rule with the grid difference as
sigma, floored by the stated rounding bound (the record's 'uncertainty').  Writes nothing.  Exit status 0 if every
order n = 4, 6, 8 gives 'agreement', 1 otherwise.
--control: the prediction multiplied by 1.0005 (a change of 5e-4 relative); every order must then give 'tension'.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import r6data  # noqa: E402

grav = json.loads(r6data.gravity_path().read_text())
pred = r6data.prediction()['deltaF_over_n_c00']
scale = 1.0005 if '--control' in sys.argv else 1.0
print('gravity record:', grav['source'])
if scale != 1.0:
    print('CONTROL: prediction multiplied by %s' % scale)
print(' n   gravity            sigma      prediction        deviation   deviation/sigma   verdict')
verdicts = []
for n in ('4', '6', '8'):
    g, s, p = grav['coefficients'][n], grav['uncertainty'][n], pred[n] * scale
    dev = g - p
    if abs(dev) <= 2 * s and s <= 0.05 * abs(p):
        v = 'agreement'
    elif abs(dev) > 3 * s:
        v = 'tension'
    else:
        v = 'insufficient convergence'
    verdicts.append(v)
    print(' %s  %+.12f  %.1e  %+.12f  %+.2e  %9.1f        %s' % (n, g, s, p, dev, dev / s if s else math.inf, v))
print('odd orders (zero after the x-integral):', {k: '%.1e' % v for k, v in grav['odd_orders'].items()},
      'against class scale', {k: '%.1e' % v for k, v in grav['odd_scale'].items()})
print('%d of 3 orders in agreement' % verdicts.count('agreement'))
raise SystemExit(0 if verdicts == ['agreement'] * 3 else 1)
