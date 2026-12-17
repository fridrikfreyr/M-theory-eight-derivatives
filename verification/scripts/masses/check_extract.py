#!/usr/bin/python3
"""check_extract.py -- regression script for extract.py on synthetic grids.  Every check has a failing control.

Run from the verification directory:
    OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/masses/check_extract.py      # ~1 s, < 0.1 GB

No external data are used: the grids are synthetic, built from the closed form of the predicted series
(data/R6/prediction_cc0.json, J B = (c^4 - 2c^2 - 23)/24 + (4/3)/(1 - c^2)) or from chosen polynomials.
"""
import io
import json
import os
import sys

import mpmath as mp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract as ex  # noqa: E402
import r6data  # noqa: E402

NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


mp.mp.dps = 40
PRED = r6data.prediction()            # data/R6/prediction_cc0.json, checksum checked
TARGET8 = -mp.pi * mp.mpf(4) / 3


def JB(c):
    x = c * c
    return (x * x - 2 * x - 23) / 24 + mp.mpf(4) / 3 / (1 - x)


def make_grid(name, nr, M, rho0, sampled, classes, f, n_ang=5, drop=(), dup=(), dps=None):
    """synthetic grid: classes = {name: (h(r), g(c))}; integrand of class k is h_k(r) g_k(c) on Gauss-Legendre [0,1]"""
    rs, ws = ex.legendre_rule(nr)
    meta = {'grid': name, 'n_radial': nr, 'n_ang': n_ang, 'M': M, 'rho0': str(rho0), 'sampled': sampled,
            'classes': list(classes)}
    out = io.StringIO()
    out.write('grid,rnode,r,w,m,class,re,im\n')
    g0 = ex.Grid(meta, [])
    for i in range(nr):
        for m in range(M):
            t = g0.point(m)
            c = mp.sqrt(t) if sampled == 'c2' else t
            for k, (h, g) in classes.items():
                if (i, m, k) in drop:
                    continue
                v = h(rs[i]) * g(c)
                if dps is not None:                      # round the stored value to dps digits (roundoff test)
                    v = mp.mpc(mp.mpf(mp.nstr(v.real, dps)), mp.mpf(mp.nstr(v.imag, dps)))
                line = '%s,%d,%s,%s,%d,%s,%s,%s\n' % (name, i, mp.nstr(rs[i], 45), mp.nstr(ws[i], 45), m, k,
                                                      mp.nstr(v.real, 45), mp.nstr(v.imag, 45))
                out.write(line)
                if (i, m, k) in dup:
                    out.write(line)
    out.seek(0)
    import csv
    return ex.Grid(meta, list(csv.DictReader(out)))


one = lambda r: mp.mpf(1)

# ------------------------------------------------------------------------------------------------ 1. known series
print('1. extraction of the known series (closed form of J B) at M = 24, rho0 = 0.3')
gc = make_grid('S1', 3, 24, '0.3', 'c', {'tot': (one, lambda c: -mp.pi * JB(c))}, None)
a6, a8 = gc.coefficient(6).real, gc.coefficient(8).real
alias8 = -mp.pi * mp.mpf(4) / 3 * (mp.mpf('0.3')**24 / (1 - mp.mpf('0.3')**24))   # all a_{8+24q} = -4pi/3
claim('1a c^6, c^8 = -4pi/3 up to the aliasing of the tail a_{n+24q} rho^{24q} (4/3 rho^24 = 3.8e-13 relative)',
      abs(a6 - (TARGET8 + alias8)) < mp.mpf(10)**-30 and abs(a8 - (TARGET8 + alias8)) < mp.mpf(10)**-30,
      'a8 - target = %s, predicted alias %s' % (mp.nstr(a8 - TARGET8, 5), mp.nstr(alias8, 5)))
claim('1a lower orders: c^0, c^2, c^4 = -pi(3/8, 5/4, 11/8) up to the same aliasing',
      all(abs(gc.coefficient(2 * j).real - (-mp.pi * v + alias8)) < mp.mpf(10)**-30
          for j, v in ((0, mp.mpf(3) / 8), (1, mp.mpf(5) / 4), (2, mp.mpf(11) / 8))))
claim('1a matches the frozen prediction file at c^6, c^8',
      abs(a6 - alias8 - PRED['deltaF_over_n']['6']) < 1e-14 and abs(a8 - alias8 - PRED['deltaF_over_n']['8']) < 1e-14)
g2 = make_grid('S1b', 3, 24, '0.09', 'c2', {'tot': (one, lambda c: -mp.pi * JB(c))}, None)
claim('1b sampling t = c^2 on |t| = 0.09 (|c| = 0.3): c^8 = t^4 aliases with t^28 = c^56, 4/3 * 0.09^24 ~ 1e-25; '
      'on |t| = 0.3 the alias would be 0.3^24 again (rho0 must be quoted with the sampled variable)',
      abs(g2.coefficient(8).real - TARGET8) < mp.mpf(10)**-24 and g2.aliases(8)[0][0] == 56)
claim('1 control: a 1% change in the c^8 term of the input is seen',
      abs(make_grid('S1c', 3, 24, '0.3', 'c', {'tot': (one, lambda c: -mp.pi * (JB(c) + mp.mpf('0.0133') * c**8))},
                    None).coefficient(8).real - a8 + mp.pi * mp.mpf('0.0133')) < mp.mpf(10)**-30)

# ------------------------------------------------------------------------------------------------ 2. aliasing
print('2. aliasing at M = 24, rho0 = 0.3')
A = mp.mpf(10)**12
poly = lambda c: c**8 + A * c**32
ga = make_grid('S2', 2, 24, '0.3', 'c', {'tot': (one, poly)}, None)
claim('2a sampled c: c^8 picks up a_32 rho^24 = 1e12 * 0.3^24 = 0.282', abs(ga.coefficient(8).real - 1 - A * mp.mpf('0.3')**24)
      < mp.mpf(10)**-25, mp.nstr(ga.coefficient(8).real, 8))
gb = make_grid('S2b', 2, 24, '0.2', 'c', {'tot': (one, poly)}, None)
gm = make_grid('S2c', 2, 32, '0.3', 'c', {'tot': (one, poly)}, None)
claim('2b detected by changing the radius (0.2: shift 1.7e-5) or M (32: c^8 now aliases with c^40, absent)',
      abs(gb.coefficient(8).real - 1) < 2e-5 and abs(gm.coefficient(8).real - 1) < mp.mpf(10)**-30
      and abs(ga.coefficient(8).real - gb.coefficient(8).real) > 0.28)
claim('2 control: c^31 does not alias into c^8 at M = 24 (31 - 8 not a multiple of 24)',
      abs(make_grid('S2d', 2, 24, '0.3', 'c', {'tot': (one, lambda c: c**8 + A * c**31)}, None).coefficient(8).real - 1)
      < mp.mpf(10)**-20)
claim('2 the alias list of the grid object: c^8 <- c^32, c^56 (sampled c); <- c^56, c^104 (sampled c^2)',
      [p for p, _ in ga.aliases(8)] == [32, 56] and [p for p, _ in g2.aliases(8)] == [56, 104])

# ------------------------------------------------------------------------------------------------ 3. cancellation
print('3. cancellation between large sectors and the precision it costs')
L = mp.mpf(10)**8
h1 = lambda r: 1 + r**3            # both integrate to 5/4 on [0,1] and are integrated exactly by 3 nodes
h2 = lambda r: mp.mpf(5) / 4
small = lambda c: -mp.pi * JB(c)
cls = {'big+': (h1, lambda c: L * (1 + c**2)**6), 'big-': (h2, lambda c: -L * (1 + c**2)**6),
       'tot': (one, small)}
errs = {}
for d in (15, 30):
    gd = make_grid('S3_%d' % d, 3, 24, '0.3', 'c', cls, None, dps=d)
    errs[d] = abs(gd.coefficient(8).real - (TARGET8 + alias8))
est15 = L * mp.mpf(10)**-15 * mp.mpf('0.3')**-8          # stored relative precision x sector size x rho^-n
claim('3a stored at 15 digits (double): c^8 error ~ 1e8 * 1e-15 * 0.3^-8 ~ 1e-3 (within a factor 30)',
      est15 / 30 < errs[15] < est15 * 30, 'err %s, estimate %s' % (mp.nstr(errs[15], 3), mp.nstr(est15, 3)))
claim('3b stored at 30 digits: c^8 error < 1e-17', errs[30] < mp.mpf(10)**-17, mp.nstr(errs[30], 3))
claim('3 control: without the large sectors the 15-digit error is < 1e-10',
      abs(make_grid('S3c', 3, 24, '0.3', 'c', {'tot': cls['tot']}, None, dps=15).coefficient(8).real
          - (TARGET8 + alias8)) < 1e-10)

# ------------------------------------------------------------------------------------------------ 4. missing and duplicated
print('4. incomplete grids')
try:
    make_grid('S4', 3, 24, '0.3', 'c', {'tot': (one, small)}, None, dup={(1, 5, 'tot')})
    claim('4a duplicated node rejected at load', False)
except ex.GridError as e:
    claim('4a duplicated node rejected at load', 'duplicated' in str(e))
gp = make_grid('S4b', 3, 24, '0.3', 'c', {'tot': (one, small)}, None, drop={(2, 7, 'tot')})
try:
    gp.coefficient(8)
    claim('4b missing node: no estimate without allow_partial', False)
except ex.GridError as e:
    claim('4b missing node: no estimate without allow_partial', 'partial' in str(e))
part = gp.coefficient(8, allow_partial=True).real
claim('4c with allow_partial the sum is returned but the grid stays flagged incomplete and is off target',
      (not gp.complete) and gp.missing == [(2, 7, 'tot')] and abs(part - TARGET8) > 1e-3)
claim('4 control: the same grid without the dropped node is complete',
      make_grid('S4d', 3, 24, '0.3', 'c', {'tot': (one, small)}, None).complete)

# ------------------------------------------------------------------------------------------------ 5. radial quadrature
print('5. radial quadrature with cancellation after integration (synthetic)')
# h1 - h2 integrates to zero on [0,1] but is not a polynomial: Gauss-n leaves L * err_n(h1)
H1 = lambda r: mp.exp(-3 * r)
H2 = lambda r: (1 - mp.exp(-3)) / 3
cls5 = {'g+': (H1, lambda c: L * c**8), 'g-': (H2, lambda c: -L * c**8), 'tot': (one, small)}
val = {n: make_grid('R%d' % n, n, 24, '0.3', 'c', cls5, None).coefficient(8).real for n in (5, 6, 7)}
err = {n: val[n] - (TARGET8 + alias8) for n in val}
claim('5a Gauss-5,6,7 radial errors fall fast; |G5 - G6| estimates the G5 error to 10%',
      abs(err[7]) < abs(err[6]) < abs(err[5]) and abs(abs(val[5] - val[6]) / abs(err[5]) - 1) < 0.1,
      'errors %s' % [mp.nstr(err[n], 3) for n in (5, 6, 7)])
claim('5b |G5 - G6| overestimates the G6 error (conservative for the finer grid)', abs(val[5] - val[6]) > abs(err[6]))
claim('5 control: a single grid carries no estimate of its own error (G6 alone equals the target to |err6|, '
      'unknown without G7)', abs(err[6]) > 0 and ex.verdict(TARGET8, [('R6', val[6], True, True)], 0)[0]
      == 'insufficient convergence')

# ------------------------------------------------------------------------------------------------ 6. decision rule
print('6. the pre-registered decision rule')
t = TARGET8
f = mp.mpf('1e-3')
claim('6a one complete grid -> insufficient convergence', ex.verdict(t, [('M2', t + 0.02, True, True)], f)[0]
      == 'insufficient convergence')
claim('6b partial second grid is not counted', ex.verdict(t, [('M2', t + 0.02, True, True), ('M3', t, True, False)], f)[0]
      == 'insufficient convergence')
claim('6c non-angular-exact grid is not counted', ex.verdict(t, [('M1', t, False, True), ('M2', t + 0.02, True, True)], f)[0]
      == 'insufficient convergence')
claim('6d two grids, deviation 1 sigma, sigma 0.5% -> agreement',
      ex.verdict(t, [('M2', t + 0.04, True, True), ('M3', t + 0.02, True, True)], f)[0] == 'agreement')
claim('6e deviation 4 sigma -> tension',
      ex.verdict(t, [('M2', t + 0.105, True, True), ('M3', t + 0.1, True, True)], f)[0] == 'tension')
claim('6f sigma above 5% of the target -> insufficient convergence even if the deviation is small',
      ex.verdict(t, [('M2', t + 0.3, True, True), ('M3', t, True, True)], f)[0] == 'insufficient convergence')
claim('6 control: the floor is applied (two identical grids, deviation 3e-3, floor 1e-3 -> tension)',
      ex.verdict(t, [('A', t + 3.5e-3, True, True), ('B', t + 3.5e-3, True, True)], f)[0] == 'tension')

# ------------------------------------------------------------------------------------------------ 7. angular rule
print('7. Gauss-Legendre exactness used for the angular bookkeeping')
for n in (4, 5, 6):
    xs, ws = ex.legendre_rule(n, -1, 1)
    q = lambda p: mp.fsum(w * x**p for x, w in zip(xs, ws))
    exact = lambda p: mp.mpf(2) / (p + 1) if p % 2 == 0 else 0
    claim('7 n = %d nodes exact through degree %d, not at %d' % (n, 2 * n - 1, 2 * n),
          all(abs(q(p) - exact(p)) < mp.mpf(10)**-35 for p in range(2 * n)) and abs(q(2 * n) - exact(2 * n)) > 1e-6)

print('\n%d PASS, %d FAIL' % (NPASS, NFAIL))
raise SystemExit(1 if NFAIL else 0)
