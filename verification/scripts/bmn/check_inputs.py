"""check_inputs.py -- the inputs of the BMN calculation, read from the action, and the BFSS coefficient.

Run from the verification directory, after python3 setup_action.py:
    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -B scripts/bmn/check_inputs.py     (a few seconds)

The fast part of check_bmn.py, for a reader who wants to see what is read from the action before the two-minute
regression:
  * the weights of the four operators that contribute at order mu^2 (t8t8R^4, E, G2R3, B32), read by evaluator.weights();
  * the monomials of their files, read by evaluator.read(); the coefficients of input/action/ are written p//q
    (G2R3 contains 20//9 and -40//9), and a control shows that the plain Fraction(c) parser refuses them;
  * the exact response coefficients on the D0 background (density.tables(), the same call as in check_bmn.py) and the
    Euler homogeneity sum K R0 = 4 J0;
  * the BFSS coefficient b0 = 3 f0/5 from J0 against the closed form of eq:W3-b0, with the control of the reversed
    Euler weight.
Exit status 1 if a check fails or a control passes.  Writes nothing.
"""
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpmath as mp

mp.mp.dps = 40

import evaluator as ev

bad = []


def report(name, ok, detail=''):
    print(('PASS  ' if ok else 'FAIL  ') + name + ('   ' + detail if detail else ''), flush=True)
    if not ok:
        bad.append(name)


def control(name, failed, detail=''):
    print(('      control: %s FAILS as it should' if failed else 'FAIL  control: %s does not fail') % name
          + ('   ' + detail if detail else ''), flush=True)
    if not failed:
        bad.append('control ' + name)


t_start = time.time()

# ---------------------------------------------------------------- 1. weights and monomials
w = ev.weights()
want = {'t8t8R^4': Fraction(1), 'E': Fraction(1, 4), 'G2R3': Fraction(1), 'B32': Fraction(16)}
report('weights of the operators at order mu^2: t8t8R^4 1, E 1/4, G2R3 1, B32 16',
       all(w.get(k) == v for k, v in want.items()), ', '.join('%s %s' % (k, w.get(k)) for k in want))

rows = {n: ev.read(n) for n in ('t8t8R4', 'E', 'G2R3', 'B32')}
print('      monomials: ' + ', '.join('%s %d' % (n, len(r)) for n, r in rows.items()))
raw = [line.split()[0] for line in (ev.ACTION / 'G2R3.txt').read_text().splitlines()
       if line.strip() and not line.startswith('#')]
frac = [c for c in raw if '//' in c]
parsed = sorted({c for c, _ in rows['G2R3'] if c.denominator != 1})
report('G2R3 coefficients written p//q are read as fractions', frac == ['20//9', '-40//9']
       and parsed == [Fraction(-40, 9), Fraction(20, 9)], '%s -> %s' % (frac, [str(q) for q in parsed]))
try:
    [Fraction(c) for c in raw]
    old = False
except ValueError:
    old = True
control('plain Fraction(c) on the coefficients of G2R3', old)
report('only R, G and nabla G factors (no epsilon) in the four files',
       all(t in ev.SLOTS for r in rows.values() for _, facs in r for t, _ in facs))

# ---------------------------------------------------------------- 2. exact response coefficients on the D0 background
import density
import forms
import integrate as it

T = density.tables()
Fx = T['exact']
print('      J0: t8t8R4 %s, E %s' % (Fx['J0']['t8t8R4'], Fx['J0']['E']))
K0 = forms.sectional0()
for n in ('t8t8R4', 'E'):
    s = sum(Fx['K'][n][forms.pair_class(a, b)] * v for (a, b), v in K0.items())
    report('Euler homogeneity sum K R0 = 4 J0 for %s' % n, s == 4 * Fx['J0'][n])
print('      G2R3 form %dx%d, B32 form %dx%d' % (len(Fx['G2R3']), len(Fx['G2R3']), len(Fx['B32']), len(Fx['B32'])))

# ---------------------------------------------------------------- 3. BFSS limit, no fitted prefactor
f0 = it.coefficients({k: 0 for k in it.KEYS})[0]
b0 = 3 * f0 / 5
target = -mp.mpf(61) / 140 * mp.mpf(14)**(mp.mpf(3) / 5) * mp.mpf(15)**(mp.mpf(1) / 5) * mp.pi**(mp.mpf(2) / 5)
report('BFSS: b0 = 3 f0/5 equals the closed form of eq:W3-b0', abs(b0 - target) < mp.mpf(10)**-35,
       'b0 = %s' % mp.nstr(b0, 25))
j0_rev = T['J0']['t8t8R4'] - T['J0']['E'] / 4
b0_rev = 3 * it.prefactor() * 32 * mp.pi**4 / 105 * j0_rev / 27 / 5
control('reversed Euler weight (-1/4)', abs(b0_rev - target) > 1, 'b0 = %s' % mp.nstr(b0_rev, 8))

print('\n%d failures; %.1f s' % (len(bad), time.time() - t_start))
for b in bad:
    print('  failed:', b)
sys.exit(1 if bad else 0)
