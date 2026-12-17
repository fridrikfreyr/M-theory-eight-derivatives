#!/usr/bin/python3
"""printed.py -- arithmetic on the real-mass numbers printed in Section 4.4 and Appendix E.6 (app:W2-tests).

Run from the verification directory:
    python3 -E -s -B scripts/masses/printed.py      # < 1 s, 30 MB

A comparison, not a calculation: it checks the printed numbers against the predicted series (data/R6/prediction_cc0.json)
and, for the line (c,0,0), against the integrated gravity record (data/R6/c00_gravity.json).  The printed numbers for
the line (c,c,0) come from quadratures that are not part of this release; only their arithmetic is checked here.
Writes nothing.  Exit status 1 on any failure.
"""
import json
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r6data  # noqa: E402

mp.mp.dps = 30
NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


P = r6data.prediction()
G = json.loads(r6data.gravity_path().read_text())
f = mp.mpf

# printed in app:W2-tests, paragraph "Supersymmetric saddles and real masses": value, last printed digit, uncertainty
PRINTED_C00 = {'4': ('-2.09441', 5, 13), '6': ('-2.094397', 6, 28), '8': ('-2.094395', 6, 15)}
CC0_6 = [f('-4.256'), f('-4.157')]          # two quadratures at sixth order, (c,c,0)
CC0_8_LOCAL, CC0_8_CS = f('-4.17893'), f('0.01388')

print('A. the line (c,0,0): printed values, gravity record and prediction')


def printed_ok(table, rec):
    for n, (val, digits, unc) in table.items():
        unit = f(10)**-digits
        if abs(f(val) - f(rec['coefficients'][n])) > unit / 2:
            return False
        if int(mp.nint(f(rec['uncertainty'][n]) / unit)) != unc:
            return False
    return True


claim('A1 the printed -2.09441(13), -2.094397(28), -2.094395(15) are the record\'s coefficients and uncertainties '
      'rounded to the printed digits', printed_ok(PRINTED_C00, G))
bad = dict(PRINTED_C00, **{'4': ('-2.09451', 5, 13)})
claim('A1 control: a transcription error of 1e-4 at n = 4 is detected', not printed_ok(bad, G))
T00 = -2 * mp.pi / 3
claim('A2 prediction -2 pi/3 at n = 4, 6, 8 (eq:W2-Bmass: coefficient 2/3 of (1-c^2) B, times -pi)',
      all(abs(f(P['deltaF_over_n_c00'][n]) - T00) < 1e-15 for n in '468'))
dev = {n: f(val) - T00 for n, (val, d, u) in PRINTED_C00.items()}
claim('A3 each printed value agrees with -2 pi/3 within its printed uncertainty',
      all(abs(dev[n]) <= PRINTED_C00[n][2] * f(10)**-PRINTED_C00[n][1] for n in dev),
      str({n: mp.nstr(v, 2) for n, v in dev.items()}))
lg = {n: mp.log10(sum(abs(f(v[n])) for v in G['per_class'].values()) / abs(f(G['coefficients'][n]))) for n in '468'}
claim('A4 "cancellations of seven orders of magnitude": log10(sum |class| / |total|) between 6.5 and 8 at n = 4, 6, 8',
      all(6.5 < v < 8 for v in lg.values()), str({n: mp.nstr(v, 3) for n, v in lg.items()}))

print('B. the line (c,c,0): printed arithmetic')
T = f(P['deltaF_over_n']['6'])
T8 = f(P['deltaF_over_n']['8'])
claim('B1 prediction -4 pi/3 at n = 6 and 8, twice the (c,0,0) coefficient ("a coefficient twice as large")',
      abs(T + 4 * mp.pi / 3) < 1e-14 and abs(T8 - T) < 1e-14
      and all(abs(f(P['deltaF_over_n'][n]) / f(P['deltaF_over_n_c00'][n]) - 2) < 1e-14 for n in '68'))
claim('B2 the two sixth-order quadratures -4.256 and -4.157 bracket -4 pi/3', min(CC0_6) < T < max(CC0_6))
rel6 = [abs(v - T) / abs(T) for v in CC0_6]
claim('B3 "agrees at the level of two per cent": both within 2% of -4 pi/3', max(rel6) < f('0.02'),
      str([mp.nstr(v, 3) for v in rel6]))
alt = f(P['alternative_e3_dropped_C_and_B']['6'])
claim('B3 control: the e3-dropped alternative (%s) is not within 2%%' % mp.nstr(alt, 6), abs(alt - T) / abs(T) > 0.02)
tot8 = CC0_8_LOCAL + CC0_8_CS
d8 = abs(tot8 - T8) / abs(T8)
claim('B4 eighth order: -4.17893 + 0.01388 = -4.16505, which differs from -4 pi/3 by 0.57%',
      tot8 == f('-4.16505') and abs(100 * d8 - f('0.57')) < f('0.005'), '%s%%' % mp.nstr(100 * d8, 4))
claim('B4 control: the opposite sign of the Chern-Simons part gives a different percentage',
      abs(100 * abs(CC0_8_LOCAL - CC0_8_CS - T8) / abs(T8) - f('0.57')) > f('0.005'))

print('\n%d PASS, %d FAIL' % (NPASS, NFAIL))
raise SystemExit(1 if NFAIL else 0)
