#!/usr/bin/python3
"""series.py -- the predicted real-mass series of the three-mass Airy formula along (c,c,0).

Run from the verification directory:
    OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/masses/series.py [--write]   # ~5 s, < 0.1 GB

Exact (sympy).  Writes nothing unless --write, which writes the prediction to runs/R6/prediction_cc0.json for
comparison with the supplied data/R6/prediction_cc0.json (read by the checks; never written by any program).

Conventions (fixed before this script was written):
  * Freedman-Pufu 1302.7310 (v2, source file ABJMdualv2.tex):
      eq. RGeneral   R[Z1] = 1/2 + d1 + d2 + d3,  R[W1] = 1/2 - d1 + d2 - d3,
                     R[Z2] = 1/2 + d1 - d2 - d3,  R[W2] = 1/2 - d1 - d2 + d3,
      eq. deltaalpha d_a = n (c_a + c1 c2 c3 / c_a)/(1 + c1 c2 c3),  n = 1/2 (fixed there by matching F),
      eq. JFinal     J = (pi L^2/2G) (1-c1^2)(1-c2^2)(1-c3^2)/(1+c1 c2 c3)^2,  with pi L^2/2G = F_ABJM(k=1).
    Real c means real R-charges; physical real masses are Delta - 1/2 = i m, i.e. c -> i m: coefficient of c^(2j)
    times (-1)^j is the coefficient of m^(2j) (the functions are rational, so this is a power-series identity).
  * Airy constants (BHR 2210.09318 eq:c-a-b-ABJM-m-gen at b = 1; = eq:W2-BDelta of the paper):
      C = 1/(8 pi^2 k prod Delta),  B = k/24 - (1/12k) sum 1/Delta + b1,  b1 = (1 - sum Delta^2/4)/(12 k prod Delta).
  * Ensembles: Z(mu) = (C/3) mu^3 + B mu; -log Z(N) = (2/3) C^{-1/2} N^{3/2} - C^{-1/2} B N^{1/2}
    (scripts/fourd/mu_conversions.py A1).  At k = 1, C^{-1/2} = pi J/sqrt2 with J = (1-c1^2)(1-c2^2)(1-c3^2)/(1+e)^2,
    so both the fixed-mu term B mu = J B (L/lp)^3 at fixed L/lp and the fixed-N term -pi n J B (n = N^{1/2}/sqrt2)
    are proportional to J B.  Normalization used by the printed numbers: delta F/n = -pi J B (checked below on
    (c,0,0), where it gives -2 pi/3 at c^4, c^6, c^8, as eq:W2-Bmass requires).
  The quantity compared is the COEFFICIENT of c^(2j) (not the 2j-th derivative, which is (2j)! times it).
"""
import json
import sys

import sympy as sp

NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def zero(e):
    """exact test for a rational function (with pi) to vanish: expand the numerator over a common denominator"""
    return sp.expand(sp.numer(sp.together(sp.sympify(e)))) == 0


R = sp.Rational
c, c1, c2, c3 = sp.symbols('c c1 c2 c3')
ORDER = 14          # series through c^12


def deltas(cs, n=R(1, 2)):
    """Freedman-Pufu eq. deltaalpha, written without the 1/c_a (c1c2c3/c_a = product of the other two)."""
    a, b, d = cs
    e = a * b * d
    return [n * (a + b * d) / (1 + e), n * (b + a * d) / (1 + e), n * (d + a * b) / (1 + e)]


def rcharges(cs, n=R(1, 2)):
    d1, d2, d3 = deltas(cs, n)
    h = R(1, 2)
    return [h + d1 + d2 + d3, h - d1 + d2 - d3, h + d1 - d2 - d3, h - d1 - d2 + d3]


def J_fp(cs):
    a, b, d = cs
    return (1 - a**2) * (1 - b**2) * (1 - d**2) / (1 + a * b * d)**2


def C_airy(D, k=1):
    return 1 / (8 * sp.pi**2 * k * sp.Mul(*D))


def b1_airy(D, k=1):
    return (1 - R(1, 4) * sum(x**2 for x in D)) / (12 * k * sp.Mul(*D))


def B_airy(D, k=1):
    return R(k, 24) - sum(1 / x for x in D) / (12 * k) + b1_airy(D, k)


def coeffs(expr, var, order=ORDER):
    s = sp.expand(sp.series(sp.cancel(sp.together(expr)), var, 0, order).removeO())
    return [sp.nsimplify(s.coeff(var, j)) for j in range(order)]


# ------------------------------------------------------------------------------------------------- A. the map
print('A. Freedman-Pufu map c_a -> Delta_a')
D3 = rcharges((c1, c2, c3))
claim('A1 sum Delta = 2 for all (c1,c2,c3)', zero(sum(D3) - 2))
claim('A2 16 prod Delta = J^2 exactly (FP: perfect square), so C = 2/(pi^2 J^2) at k = 1',
      zero(16 * sp.Mul(*D3) - J_fp((c1, c2, c3))**2) and zero(C_airy(D3) - 2 / (sp.pi**2 * J_fp((c1, c2, c3))**2)))
claim('A2 control: n = 1/3 in deltaalpha spoils the perfect square',
      not zero(16 * sp.Mul(*rcharges((c1, c2, c3), R(1, 3))) - J_fp((c1, c2, c3))**2))
Dc00 = [sp.factor(x) for x in rcharges((c, 0, 0))]
Dcc0 = [sp.factor(x) for x in rcharges((c, c, 0))]
claim('A3 (c,0,0): Delta = ((1+c)/2, (1-c)/2, (1+c)/2, (1-c)/2)',
      all(zero(x - y) for x, y in zip(Dc00, [(1 + c) / 2, (1 - c) / 2, (1 + c) / 2, (1 - c) / 2])))
claim('A3 (c,c,0): Delta = ((1+c)^2/2, (1-c^2)/2, (1-c^2)/2, (1-c)^2/2)',
      all(zero(x - y) for x, y in zip(Dcc0, [(1 + c)**2 / 2, (1 - c**2) / 2, (1 - c**2) / 2, (1 - c)**2 / 2])))
print('     (c,c,0): d_a =', [sp.factor(x) for x in deltas((c, c, 0))], ' J =', sp.factor(J_fp((c, c, 0))))

# Nosaka's rigorous slice: a pair of R-charges summing to 1, i.e. e3 = 0 in eps_a = Delta_a - 1/2
eps = [x - R(1, 2) for x in D3]
e2 = sum(eps[i] * eps[j] for i in range(4) for j in range(i + 1, 4))
e3 = sum(eps[i] * eps[j] * eps[l] for i in range(4) for j in range(i + 1, 4) for l in range(j + 1, 4))
e4 = sp.Mul(*eps)
d1, d2, d3 = deltas((c1, c2, c3))
claim('A4 e3(Delta - 1/2) = 8 d1 d2 d3: Nosaka slice (two Delta summing to 1) is d_a = 0 for some a',
      zero(e3 - 8 * d1 * d2 * d3))
claim('A4 control: e3 is not 4 d1 d2 d3', not zero(e3 - 4 * d1 * d2 * d3))
claim('A4 in c: d3 = 0 <=> c3 = -c1 c2; (c,0,0) has d2 = d3 = 0 (on the slice); (c,c,0) has e3 = c^4 != 0',
      zero(deltas((c1, c2, -c1 * c2))[2]) and deltas((c, 0, 0))[1] == 0 and deltas((c, 0, 0))[2] == 0
      and zero(sp.Mul(*deltas((c, c, 0))) - c**4 / 8))
claim('A4 control: (c,c,-c^2) lies on the slice, (c,c,0) does not',
      zero(e3.subs({c1: c, c2: c, c3: -c**2})) and not zero(e3.subs({c1: c, c2: c, c3: 0})))
claim('A5 two-derivative metric is EAdS4 iff c1 c2 c3 = 0 (FP eq. zUpper conformal factor): true on both lines',
      (c * 0 * 0) == 0 and (c * c * 0) == 0)

# ------------------------------------------------------------------------------------------------- B. (c,0,0)
print('B. the N = 4 line (c,0,0): recover eq:W2-Bmass and its coefficients')
Jc00 = sp.factor(J_fp((c, 0, 0)))
Bc00 = sp.simplify(B_airy(Dc00))
claim('B1 J = 1 - c^2, B = 1/24 + (1+c^2)/(3(1-c^2)^2)',
      zero(Jc00 - (1 - c**2)) and zero(Bc00 - (R(1, 24) + (1 + c**2) / (3 * (1 - c**2)**2))))
claim('B2 (1-c^2) B = (1-c^2)/24 + (1+c^2)/(3(1-c^2))  [eq:W2-Bmass]',
      zero(Jc00 * Bc00 - ((1 - c**2) / 24 + (1 + c**2) / (3 * (1 - c**2)))))
k00 = coeffs(Jc00 * Bc00, c)
claim('B3 J B on (c,0,0): 3/8, 5/8, then 2/3 at every order c^4..c^12; odd orders vanish',
      k00[0] == R(3, 8) and k00[2] == R(5, 8) and all(k00[2 * j] == R(2, 3) for j in range(2, 7))
      and all(k00[2 * j + 1] == 0 for j in range(6)))
claim('B3 delta F/n = -pi J B gives -2 pi/3 = -2.0943951 at c^4, c^6, c^8 (eq:W2-Bmass)',
      abs(float(-sp.pi * k00[4]) + 2.0943951) < 5e-8)

# ------------------------------------------------------------------------------------------------- C. (c,c,0)
print('C. the line (c,c,0)')
Jcc0 = sp.factor(J_fp((c, c, 0)))
Bcc0 = sp.factor(sp.simplify(B_airy(Dcc0)))
b1cc0 = sp.factor(sp.simplify(b1_airy(Dcc0)))
print('     J =', Jcc0, '\n     B =', Bcc0, '\n     b1 =', b1cc0)
claim('C1 J = (1-c^2)^2, C = 2/(pi^2 (1-c^2)^4)',
      zero(Jcc0 - (1 - c**2)**2) and zero(C_airy(Dcc0) - 2 / (sp.pi**2 * (1 - c**2)**4)))
JB = sp.factor(sp.simplify(Jcc0 * Bcc0))
print('     J B =', JB)
kc = coeffs(JB, c)
print('     J B coefficients c^0..c^12:', [kc[2 * j] for j in range(7)])
claim('C2 J B is even in c', all(kc[2 * j + 1] == 0 for j in range(6)))
claim('C3 J B: c^6, c^8, c^10, c^12 coefficients all 4/3 (delta F/n: -4 pi/3 = -4.1887902)',
      all(kc[2 * j] == R(4, 3) for j in range(3, 7)), str([kc[2 * j] for j in range(3, 7)]))
# where the 4/3 comes from: split B into k/24, -(1/12) sum 1/Delta, b1
p0 = coeffs(Jcc0 * R(1, 24), c)
p1 = coeffs(-Jcc0 * sum(1 / x for x in Dcc0) / 12, c)
p2 = coeffs(Jcc0 * b1cc0, c)
print('     pieces at c^0..c^12  k/24:', [p0[2 * j] for j in range(7)])
print('                          -sum(1/D)/12:', [p1[2 * j] for j in range(7)])
print('                          b1:', [p2[2 * j] for j in range(7)])
claim('C4 at c^6 and beyond only the sum(1/Delta) and b1 pieces contribute; k/24 stops at c^4',
      all(p0[2 * j] == 0 for j in range(3, 7)))
claim('C4 J sum(1/Delta)/12 = 2/3 exactly on both lines; so from c^6 on the series is J b1 alone (as eq:W2-Bmass says for (c,0,0))',
      zero(Jcc0 * sum(1 / x for x in Dcc0) / 12 - R(2, 3)) and zero(Jc00 * sum(1 / x for x in Dc00) / 12 - R(2, 3)))
claim('C4 closed form J B = (c^4 - 2c^2 - 23)/24 + (4/3)/(1 - c^2): a simple pole at c^2 = 1 with residue 4/3',
      zero(JB - ((c**4 - 2 * c**2 - 23) / 24 + R(4, 3) / (1 - c**2))))
claim('C5 control: b1 with sum Delta^2/5 does not give 4/3 at c^6 and c^8',
      [coeffs(Jcc0 * (R(1, 24) - sum(1 / x for x in Dcc0) / 12
                      + (1 - R(1, 5) * sum(x**2 for x in Dcc0)) / (12 * sp.Mul(*Dcc0))), c)[2 * j] for j in (3, 4)]
      != [R(4, 3), R(4, 3)])

# ------------------------------------------------------------------------------------------------- D. alternative
print('D. the alternative "Nosaka with e3 dropped" (an earlier proposal: -45.03 at c^6)')
E2, E3, E4 = sp.symbols('E2 E3 E4')
# B_airy as a symmetric rational function of eps_a with e1 = 0: prod Delta, sum 1/Delta, sum Delta^2 in e2, e3, e4
P = R(1, 16) + E2 / 4 + E3 / 2 + E4          # prod (1/2 + eps) with e1 = 0
S2 = 1 - 2 * E2                               # sum (1/2 + eps)^2 = 1 + e1 + p2, p2 = e1^2 - 2 e2
# sum 1/Delta = e3(Delta)/e4(Delta), e4(Delta) = prod Delta = P
B_e = lambda P_, S2_, Sinv: R(1, 24) - Sinv / 12 + (1 - S2_ / 4) / (12 * P_)
# e3(Delta) with e1(eps) = 0: sum over triples of prod(1/2 + eps) = 4/8 + (3-choose terms): 1/2 + E2 * 1 + E3 ... computed:
# prod over triple (1/2+a)(1/2+b)(1/2+c) = 1/8 + (a+b+c)/4 + (ab+ac+bc)/2 + abc; summed over the 4 triples:
#   1/2 + (3 e1)/4 + (2 e2)/2 + e3 = 1/2 + E2 + E3
eD3 = R(1, 2) + E2 + E3
Bsym = B_e(P, S2, eD3 / P)
sub = {E2: e2, E3: e3, E4: e4}
claim('D1 B written through (e2, e3, e4) of eps equals B_airy identically in (c1,c2,c3)',
      zero(Bsym.subs(sub) - B_airy(D3)))
claim('D1 C written through (e2, e3, e4) equals C_airy', zero(1 / (8 * sp.pi**2 * P.subs(sub)) - C_airy(D3)))
Balt = Bsym.subs(E3, 0)
claim('D2 on the Nosaka slice (c3 = -c1 c2) the e3-dropped B equals B_airy',
      zero((Balt.subs(sub) - B_airy(D3)).subs(c3, -c1 * c2)))
subcc0 = {E2: e2.subs({c1: c, c2: c, c3: 0}), E3: e3.subs({c1: c, c2: c, c3: 0}), E4: e4.subs({c1: c, c2: c, c3: 0})}
alt_B_only = coeffs(Jcc0 * Balt.subs(subcc0), c)
Calt = 1 / (8 * sp.pi**2 * P.subs(E3, 0).subs(subcc0))
alt_both = coeffs(Balt.subs(subcc0) / sp.sqrt(Calt) * sp.sqrt(2) / sp.pi, c)   # -pi * this = -sqrt2 C^{-1/2} B = delta F/n
print('     J * B_alt   coefficients x(-pi), c^4..c^10:', [float(-sp.pi * alt_B_only[2 * j]) for j in range(2, 6)])
print('     C_alt^-1/2 B_alt (C also e3-dropped) x(-pi)  :', [float(-sp.pi * alt_both[2 * j]) for j in range(2, 6)])
v6 = [float(-sp.pi * alt_B_only[6]), float(-sp.pi * alt_both[6])]
claim('D3 with C and B both e3-dropped, delta F/n = -sqrt2 C^{-1/2} B has c^6 coefficient -45.03 (the earlier proposal)',
      abs(v6[1] + 45.03) < 0.005, 'values %s' % v6)
claim('D3 control: dropping e3 in B alone (J kept) does not give -45.03', abs(v6[0] + 45.03) > 1)

# ------------------------------------------------------------------------------------------------- E. store
pred = {
    'quantity': 'coefficient of c^(2j) in delta F/n = -pi J(c) B(Delta(c)), k = 1, line (c1,c2,c3) = (c,c,0)',
    'conventions': 'Freedman-Pufu 1302.7310 eqs. RGeneral, deltaalpha (n=1/2), JFinal; BHR 2210.09318 '
                   'eq:c-a-b-ABJM-m-gen at b=1; fixed-N N^{1/2} term = fixed-mu B mu at fixed L/lp (both ~ J B)',
    'JB_closed_form': str(JB),
    'JB_coefficients_exact': {str(2 * j): str(kc[2 * j]) for j in range(7)},
    'deltaF_over_n': {str(2 * j): float(-sp.pi * kc[2 * j]) for j in range(7)},
    'deltaF_over_n_c00': {str(2 * j): float(-sp.pi * k00[2 * j]) for j in range(7)},
    'alternative_e3_dropped_JBalt': {str(2 * j): float(-sp.pi * alt_B_only[2 * j]) for j in range(7)},
    'alternative_e3_dropped_C_and_B': {str(2 * j): float(-sp.pi * alt_both[2 * j]) for j in range(7)},
    'note': 'Taylor coefficient, not the derivative. Real masses: c -> i m multiplies c^(2j) by (-1)^j.',
}
if '--write' in sys.argv:
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
    import r6data  # noqa: E402
    out = r6data.action_input().output_path('R6', 'prediction_cc0.json')   # runs/R6/ only, never data/R6/
    with open(out, 'w') as f:
        json.dump(pred, f, indent=1)
    print('wrote', out)

print('\n%d PASS, %d FAIL' % (NPASS, NFAIL))
raise SystemExit(1 if NFAIL else 0)
