#!/usr/bin/env python3
"""mu_conversions.py -- the holographic tests of Section 4 restated in the ensemble of fixed mu.

Run from the verification directory:
    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -B scripts/fourd/mu_conversions.py      # a few s, < 0.1 GB

Every relation used in Section 4.3 (sec:holo-mu) of the paper to turn a fixed-N statement (N^{1/2} terms in units of
pi n, n = N^{1/2}/sqrt(2k); N xi_2; delta F/n at orders c^4..c^8; the universal-twist Lambda) into the constants
(C, B, b_1) of Z_M2(mu) = (C/3) mu^3 + B mu + ..., is checked here exactly with sympy, each with a control that
fails when one number is changed.  Conventions as in Section 4 of the paper:
  (C, B) on S^7/Z_k, the display after eq:W2-bvalues (labelled eq:W2-ZmuABJM below):
                  C = 2/(pi^2 k F^2),  B = k/24 - 2/(3k) + chi/(k F)    (F = calF, chi Euler number)
  eq:W2-Zmu       B = (chi/F - 1) b_1 + (1/2)(2 b_2 + pi b_0)
  charge shift    dN = (k - 1/k)/24 on S^7/Z_k
  fixed N         F(N) = -log Z(N) = (2/3) C^{-1/2} N^{3/2} - C^{-1/2} B N^{1/2} + O(log N)   (saddle of the Laplace transform)
Sources of the field-theory formulas (equation labels of the arXiv sources): BGvM 2607.06493
four_dimensional_approach.tex (eq:calBcalC, TTI and SCI displays); BHR 2210.09318 ABJM-TTI.tex (eq:c-a-b-ABJM-m, -b,
-m-gen; their C = gamma/k, B = beta k + alpha/k); Benetti Genolini et al. 2609.31829 eq. (Hatsuda_ABC_Us) (mABJM
slice); Freedman-Pufu 1302.7310 (J = (1-c1^2)(1-c2^2)(1-c3^2)/(1+c1c2c3)^2).  The universal twist (part D) and
N^{0,1,0} (part I) are described in sec:holo-mu, app:W2-SE and app:W2-tests of the paper.
Inputs: the numbers a_0, a_2 of the action on each vacuum (31104, 3456, ..., tab:W2-FR and tab:W2-SE7 of the paper), the universal-
twist densities -65/32, 1/128, -5/128 and the transgression terms of eq:W2-To, eq:W2-To3 enter as literals; they are
not recomputed here.  Labels eq:W2-ZmuABJM and eq:W2-FchiTable in the output refer to the display after
eq:W2-bvalues and to eq:W2-BCsaddles of the paper.
"""
import sympy as sp

NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


def zero(e):
    return sp.simplify(sp.together(sp.expand(e))) == 0


R = sp.Rational
k, N, F, chi, b, w, g, c, n, x, mu = sp.symbols('k N F chi b omega g c n x mu', positive=True)
C0, bt, b1, eps = sp.symbols('C0 btilde b1 epsilon', positive=True)

dN = (k - 1 / k) / 24


def C_ABJM(Fv):
    return 2 / (sp.pi**2 * k * Fv**2)


def B_ABJM(Fv, chiv, m23=R(2, 3)):
    return k / 24 - m23 / k + chiv / (k * Fv)


def fixedN_half(Cv, Bv):
    """coefficient of N^{1/2} in F(N) = -log Z(N)"""
    return -Bv / sp.sqrt(Cv)


def fixedN_half_F(Fv, Bv):
    """the same for C = 2/(pi^2 k F^2), with C^{-1/2} = pi sqrt(k/2) F continued to F < 0 (twisted index, g > 1)"""
    return -Bv * sp.pi * sp.sqrt(k / 2) * Fv


# ---------------------------------------------------------------------------------------------- A. fixed mu <-> fixed N
print('A. Laplace transform at large N')
Bs, Cs = sp.symbols('B C', positive=True)
# F(N) = ext_mu [N mu - Z(mu)], Z = C mu^3/3 + B mu ; mu* = sqrt((N - B)/C)
mus = sp.sqrt((N - Bs) / Cs)
FN = N * mus - (Cs / 3 * mus**3 + Bs * mus)
ser = sp.series(FN.subs(N, 1 / eps**2) * eps**3, eps, 0, 4).removeO()   # in powers of eps = N^{-1/2}
c32 = ser.coeff(eps, 0)
c12 = ser.coeff(eps, 2)
claim('A1 F(N) = (2/3) C^{-1/2} N^{3/2} - C^{-1/2} B N^{1/2} + ...',
      zero(c32 - R(2, 3) / sp.sqrt(Cs)) and zero(c12 + Bs / sp.sqrt(Cs)) and ser.coeff(eps, 1) == 0)
claim('A1 control: coefficient -2B/sqrt(C) is not the N^{1/2} term', not zero(c12 + 2 * Bs / sp.sqrt(Cs)))

# fixed-N values: N^{1/2} term after the charge shift is removed = pi n (5F/8 - chi)
Nh = sp.sqrt(2 * k) * n            # N^{1/2} = sqrt(2k) n
v = fixedN_half(C_ABJM(F), B_ABJM(F, chi) - dN) * Nh
claim('A2 -C^{-1/2}(B - dN) N^{1/2} = pi n (5F/8 - chi) for eq:W2-ZmuABJM',
      zero(sp.simplify(v - sp.pi * n * (R(5, 8) * F - chi))))
v_bad = fixedN_half(C_ABJM(F), B_ABJM(F, chi, R(1, 3)) - dN) * Nh
claim('A2 control: -1/(3k) in place of -2/(3k) fails', not zero(sp.simplify(v_bad - sp.pi * n * (R(5, 8) * F - chi))))
# inverse map used for every row: B = dN - v/(pi k F n)
vv = sp.Symbol('v')
Binv = dN - vv / (sp.pi * k * F * n)
claim('A3 inverse map B = dN - v/(pi k F n) reproduces eq:W2-ZmuABJM',
      zero(sp.simplify(Binv.subs(vv, sp.pi * n * (R(5, 8) * F - chi)) - B_ABJM(F, chi))))

# ---------------------------------------------------------------------------------------------- B. the ABJM vacuum
print('B. AdS4 x S^7/Z_k')
a0, a2 = 31104, 3456
bfr1 = sp.Integer(a2) / (3456 * k)
loc = sp.Integer(a0) / 24 / (3456 * k)
claim('B1 b_1 = 1/k and local part 3/(8k)', zero(bfr1 - 1 / k) and zero(loc - R(3, 8) / k))
claim('B1 B = 3/(8k) + (k - 1/k)/24 = k/24 + 1/(3k)', zero(loc + dN - (k / 24 + R(1, 3) / k)))
claim('B1 control: a_0 = 31105 fails', not zero(sp.Integer(31105) / 24 / (3456 * k) + dN - (k / 24 + R(1, 3) / k)))
frak_a0 = 4 / (3 * sp.pi**3 * k)
claim('B2 C = (3 pi/2) a_0frak = 2/(pi^2 k)', zero(R(3, 2) * sp.pi * frak_a0 - 2 / (sp.pi**2 * k)))
Bround = k / 24 + R(1, 3) / k
claim('B3 N^{1/2} term of F_S3 = -pi (k^2+8)/(24 sqrt(2k))',
      zero(sp.simplify(fixedN_half(C_ABJM(1), Bround) + sp.pi * (k**2 + 8) / (24 * sp.sqrt(2 * k)))))
claim('B3 control: (k^2+7) fails',
      not zero(sp.simplify(fixedN_half(C_ABJM(1), Bround) + sp.pi * (k**2 + 7) / (24 * sp.sqrt(2 * k)))))
Bmu = (chi / F - 1) * (1 / k) + Bround          # eq:W2-Zmu with eq:W2-bvalues
claim('B4 eq:W2-Zmu with b_1 = 1/k, (2b_2+pi b_0)/2 = k/24+1/(3k) is eq:W2-ZmuABJM', zero(Bmu - B_ABJM(F, chi)))
# K at fixed mu (S^7/Z_k, calF = 1): 32 pi^2 K = (L/lp)^3/(3456 k); at fixed N (L/lp)^3 = pi sqrt(kN/2)
Lp3 = sp.pi * sp.sqrt(k * N / 2)
K_mu = Lp3 / (110592 * sp.pi**2 * k)
claim('B5 K = (L/lp)^3/(110592 pi^2 k) = n/(110592 pi) with n = N^{1/2}/sqrt(2k)',
      zero(sp.simplify(K_mu - sp.sqrt(N) / sp.sqrt(2 * k) / (110592 * sp.pi))))
claim('B5 (L/lp)^6 = N/C = pi^2 k N/2', zero(sp.simplify(Lp3**2 - N / C_ABJM(1))))

# ---------------------------------------------------------------------------------------------- C. saddles of minimal sugra
print('C. supersymmetric saddles (eq:W2-FchiTable) and the fixed-N table values')
Q = b + 1 / b
saddles = {
    'TN (S^3_b)': (Q**2 / 4, 1, 32 / (sp.pi**2 * k * Q**4), k / 24 - R(2, 3) / k + 4 / (k * Q**2),
                   sp.pi * n * (R(5, 32) * Q**2 - 1)),
    'KN (SCI)': ((w + 1)**2 / (2 * w), 2, 8 * w**2 / (sp.pi**2 * k * (w + 1)**4),
                 k / 24 - R(2, 3) / k + 4 * w / (k * (w + 1)**2), sp.pi * n * (5 * (w + 1)**2 / (16 * w) - 2)),
    'RN (TTI)': (1 - g, 2 * (1 - g), 2 / (sp.pi**2 * k * (1 - g)**2), k / 24 + R(4, 3) / k,
                 -R(11, 8) * sp.pi * n * (1 - g)),
}
for name, (Fv, chiv, Cref, Bref, vref) in saddles.items():
    okC = zero(sp.simplify(C_ABJM(Fv) - Cref))
    okB = zero(sp.simplify(B_ABJM(Fv, chiv) - Bref))
    vcalc = sp.simplify(fixedN_half_F(Fv, B_ABJM(Fv, chiv) - dN) * Nh)
    okv = zero(sp.simplify(vcalc - vref))
    claim('C1 %s: (C, B) as in BGvM and the fixed-N value %s' % (name, sp.simplify(vref)), okC and okB and okv)
    claim('C1 %s control: B + 1/(24k) fails' % name,
          not zero(sp.simplify(fixedN_half_F(Fv, Bref + 1 / (24 * k) - dN) * Nh - vref)))
alphab = -R(2, 3) * (b**2 - 4 + b**-2) / Q**2          # BHR eq:c-a-b-ABJM-b
claim('C2 BHR squashed-sphere conjecture (gamma(b), alpha(b)) equals the TN row',
      zero(sp.simplify(k / 24 + alphab / k - saddles['TN (S^3_b)'][3]))
      and zero(sp.simplify(32 / (sp.pi**2 * Q**4) / k - saddles['TN (S^3_b)'][2])))
# BHR TTI: log Z ~ -(2/3)(N-B)^{3/2}/sqrt(C) with C = 2/(pi^2 k (g-1)^2): leading -(pi sqrt(2k)/3)(1-g)N^{3/2}
claim('C3 TTI leading term pi sqrt(2k)(1-g)/3 N^{3/2} from C = 2/(pi^2 k (1-g)^2) with sqrt(C) -> pi sqrt(k/2)(1-g)',
      zero(sp.simplify(R(2, 3) * sp.pi * sp.sqrt(k / 2) * (1 - g) - sp.pi * sp.sqrt(2 * k) * (1 - g) / 3)))

# ---------------------------------------------------------------------------------------------- D. universal twist
print('D. universal-twist black hole')
# Lambda = kN dS/S0 + (3/2)(k^2-1)/24 = -(3/2) k [B - dN]
lam = lambda Bv: -R(3, 2) * k * (Bv - dN)
Bl = lambda L: dN - R(2, 3) * L / k                    # inverse
parts = {'local': R(-65, 32), 'charge(F)': R(1, 128), 'exact': R(-5, 128)}
Bparts = {p: sp.simplify(Bl(L) - dN) for p, L in parts.items()}
claim('D1 local -65/32 -> 65/(48k); +1/128 -> -1/(192k); -5/128 -> +5/(192k)',
      zero(Bparts['local'] - R(65, 48) / k) and zero(Bparts['charge(F)'] + R(1, 192) / k)
      and zero(Bparts['exact'] - R(5, 192) / k))
Btot = dN + sum(Bparts.values())
claim('D2 B = dN + 65/(48k) + 1/(48k) = k/24 + 4/(3k) = TTI', zero(sp.simplify(Btot - (k / 24 + R(4, 3) / k))))
claim('D2 Lambda_total = -33/16', zero(lam(Btot) + R(33, 16)))
claim('D2 control: opposite sign of A3^X8 gives Lambda = -2, not -33/16',
      zero(parts['local'] - parts['charge(F)'] - parts['exact'] + 2)
      and not zero(parts['local'] - parts['charge(F)'] - parts['exact'] + R(33, 16)))
# entropy = log Z: N^{1/2} term +C^{-1/2}(B - dN) N^{1/2}, sqrt(C)^{-1} = pi sqrt(k/2)(1-g) (continued)
S12 = sp.pi * sp.sqrt(k / 2) * (1 - g) * (Btot - dN) * Nh
claim('D3 entropy at order N^{1/2} after the charge shift = (11/8) pi n (1-g)',
      zero(sp.simplify(S12 - R(11, 8) * sp.pi * n * (1 - g))))
claim('D3 the parts in units of pi n (1-g): 65/48 local, -1/192 and +5/192 from A3^X8',
      all(zero(sp.simplify(sp.pi * sp.sqrt(k / 2) * (1 - g) * Bparts[p] * Nh / (sp.pi * n * (1 - g)) - val))
          for p, val in (('local', R(65, 48)), ('charge(F)', R(-1, 192)), ('exact', R(5, 192)))))

# ---------------------------------------------------------------------------------------------- E. C_T and b_1
print('E. C_T at fixed N from Z(mu) on the squashed sphere')
calF = Q**2 / 4
Cb = C0 / calF**2
Bb = bt + b1 * (1 / calF - 1)          # chi = 1
dB2 = sp.simplify(sp.diff(Bb, b, 2).subs(b, 1))
claim('E1 d^2 B/db^2 at b = 1 is -2 b_1', zero(dB2 + 2 * b1))
Fb = R(2, 3) / sp.sqrt(Cb) * N**R(3, 2) - Bb / sp.sqrt(Cb) * sp.sqrt(N)
CT = 32 / sp.pi**2 * sp.diff(Fb, b, 2).subs(b, 1)
F1 = Fb.subs(b, 1)
ratio = sp.simplify(CT / F1)
rser = sp.series(ratio.subs(N, 1 / eps), eps, 0, 2).removeO()
claim('E2 C_T/F_S3 = (64/pi^2)(1 + 3 b_1/(2N) + O(N^-2)), independent of C0 and of btilde',
      zero(sp.simplify(rser - 64 / sp.pi**2 * (1 + R(3, 2) * b1 * eps))))
claim('E2 control: the N^{1/2} term of C_T alone depends on btilde (the charge shift)',
      sp.diff(sp.expand(CT * sp.sqrt(C0)), bt) != 0)
FA = R(2, 3) / sp.sqrt(saddles['TN (S^3_b)'][2]) * N**R(3, 2) - saddles['TN (S^3_b)'][3] / sp.sqrt(saddles['TN (S^3_b)'][2]) * sp.sqrt(N)
rA = sp.simplify(32 / sp.pi**2 * sp.diff(FA, b, 2).subs(b, 1) / FA.subs(b, 1))
rAs = sp.series(rA.subs(N, 1 / eps), eps, 0, 2).removeO()
claim('E3 ABJM from the TN row: C_T/F_S3 = (64/pi^2)(1 + 3/(2kN))',
      zero(sp.simplify(rAs - 64 / sp.pi**2 * (1 + R(3, 2) * eps / k))))
claim('E3 control: not (64/pi^2)(1 + 3/(4kN))', not zero(sp.simplify(rAs - 64 / sp.pi**2 * (1 + R(3, 4) * eps / k))))
# BCHR normalization on Sasaki-Einstein: 32 pi c_1 N^{-1/2} = -b_1/sqrt(2V), C = 2V/pi^2
V = sp.Symbol('V', positive=True)
Lp3_SE = sp.sqrt(N / (2 * V / sp.pi**2))
c1N = -b1 * Lp3_SE / (32 * sp.pi**2)        # c_1 = -K a_2 = -b_1 (L/lp)^3/(32 pi^2)
claim('E4 32 pi c_1 N^{-1/2} = -b_1/sqrt(2V)', zero(sp.simplify(32 * sp.pi * c1N / sp.sqrt(N) + b1 / sp.sqrt(2 * V))))
se_bcher = [(R(81, 128), R(3, 4), -R(2, 3)), (R(3, 8), R(1, 2), -sp.sqrt(3) / 3), (R(27, 128), R(1, 4), -2 * sp.sqrt(3) / 9),
            (1 / k, 1 / k, -1 / sp.sqrt(2 * k))]
claim('E4 V52, Q111, M111, S^7/Z_k: -2/3, -sqrt3/3, -2sqrt3/9, -1/sqrt(2k)',
      all(zero(sp.simplify(-bb / sp.sqrt(2 * VV) - val)) for VV, bb, val in se_bcher))
claim('E4 control: Q111 with b_1 = 3/4 fails', not zero(sp.simplify(-R(3, 4) / sp.sqrt(2 * R(3, 8)) + sp.sqrt(3) / 3)))

# ---------------------------------------------------------------------------------------------- F. xi_n <-> b_1, B_loc
print('F. relative coefficients xi_n and the constants of the mu ensemble')
# K a_n = xi_n/(16 pi G) (L = 1); F_S3 = pi L^2/(2G) = (2/3) C^{-1/2} N^{3/2}, N = C (L/lp)^6  =>  L^2/G = 4C(L/lp)^9/(3 pi)
Lp = sp.Symbol('Lp', positive=True)
xi2, xi0 = sp.symbols('xi2 xi0')
invG = 4 * C0 * Lp**9 / (3 * sp.pi)
Ka2 = xi2 * invG / (16 * sp.pi)
bfrak1 = 32 * sp.pi**2 * Ka2 / Lp**3
claim('F1 b_1 = (8/3) N xi_2 for any vacuum (N = C0 (L/lp)^6)',
      zero(sp.simplify(bfrak1.subs(Lp, (N / C0)**R(1, 6)) - R(8, 3) * N * xi2)))
claim('F1 local B = (32 pi^2 K a_0/24)/(L/lp)^3 = N xi_0/9',
      zero(sp.simplify((32 * sp.pi**2 * xi0 * invG / (16 * sp.pi) / 24 / Lp**3).subs(Lp, (N / C0)**R(1, 6)) - N * xi0 / 9)))
claim('F1 control: 4/3 N xi_2 is not b_1', not zero(sp.simplify(bfrak1.subs(Lp, (N / C0)**R(1, 6)) - R(4, 3) * N * xi2)))
# the chain on S^7/Z_k: xi_n = a_n/(9216 kN), b_1 = a_2/(3456k)
claim('F2 S^7/Z_k: kN xi_2 = 3456/9216 = 3/8 -> b_1 = 1/k; kN xi_0 = 27/8 -> 3/(8k)',
      zero(R(8, 3) * R(3, 8) / k - 1 / k) and zero(R(27, 8) / k / 9 - R(3, 8) / k)
      and R(3456, 9216) == R(3, 8) and R(31104, 9216) == R(27, 8))
# BGvM's G_N is twice the standard one: 1/(16 pi G_std) = (2L)^7 Vol/(2 kappa^2), 2 kappa^2 = (2 pi)^8 lp^9
std = 2**7 / (2 * sp.pi)**8
bgvm = R(1, 4) / sp.pi**8
claim('F3 1/(16 pi G) of eq:W2-S4two is twice that of BGvM eq:I2der (fixed-mu on-shell action = 1/2 fixed-N)',
      zero(std - 2 * bgvm))
claim('F3 L^2/G_std = 2 a0frak (L/lp)^9 on S^7/Z_k: 4C/(3pi) = 8/(3 pi^3 k)',
      zero(4 * C_ABJM(1) / (3 * sp.pi) - 2 * frak_a0))
for name, Nx2, bref in (('mABJM', R(9, 16), R(3, 2)), ('GMPS p=3', R(405, 1024), R(135, 128))):
    claim('F4 %s: N xi_2 = %s -> b_1 = %s' % (name, Nx2, bref), R(8, 3) * Nx2 == bref)
# the relation N delta_0 = 9 (B - T_o), T_o = dB_X8 of eq:W2-To, eq:W2-To3
To_m, To_g = sp.Float('4.216269e-4', 30), sp.Float('-2.0075109e-5', 30)
claim('F5 N xi_0 = 9(B - dB_X8): mABJM 6.3712054, GMPS 3.6798682',
      abs(9 * (R(17, 24) - To_m) - sp.Float('6.3712054')) < 1e-6 and abs(9 * (R(157, 384) - To_g) - sp.Float('3.6798682')) < 1e-6)

# ---------------------------------------------------------------------------------------------- G. R-charge deformed ABJM
print('G. ABJM with R-charges Delta_a (BHR 2210.09318 eq:c-a-b-ABJM-m-gen) at the round sphere')
D = sp.symbols('D1:5', positive=True)


def bhr(Dv, kk=k, bb=1):
    P = sp.Mul(*Dv)
    Qb = bb + 1 / sp.S(bb)
    gam = 2 / (sp.pi**2 * P) * Qb**-4
    alp = -R(1, 12) * sum(1 / d for d in Dv) + (1 - R(1, 4) * sum(d**2 for d in Dv)) / (3 * P) * Qb**-2
    return gam / kk, k / 24 * (kk / k) + alp / kk          # (C, B)


def bfr1_D(Dv, kk=k):
    P = sp.Mul(*Dv)
    return (1 - R(1, 4) * sum(d**2 for d in Dv)) / (12 * kk * P)


def C_D(Dv, kk=k):
    return 1 / (8 * sp.pi**2 * kk * sp.Mul(*Dv))


# b-dependence has the structure of eq:W2-Zmu with chi = 1, calF = Q^2/4
Dg = D
Cb_, Bb_ = bhr(Dg, k, b)
C1_, B1_ = bhr(Dg, k, 1)
claim('G1 BHR: C(b) = C(1)/calF^2 and B(b) = B(1) + b_1 (1/calF - 1), b_1 = (1 - sum D^2/4)/(12 k prod D)',
      zero(sp.simplify(Cb_ - C1_ / calF**2)) and zero(sp.simplify(Bb_ - B1_ - bfr1_D(Dg) * (1 / calF - 1)))
      and zero(sp.simplify(C1_ - C_D(Dg))))
claim('G1 B(1) = k/24 - (1/12k) sum 1/D + b_1', zero(sp.simplify(B1_ - (k / 24 - sum(1 / d for d in Dg) / (12 * k) + bfr1_D(Dg)))))
half = [R(1, 2)] * 4
claim('G2 Delta = 1/2: C = 2/(pi^2 k), b_1 = 1/k, B = k/24 + 1/(3k)',
      zero(C_D(half) - 2 / (sp.pi**2 * k)) and zero(bfr1_D(half) - 1 / k) and zero(bhr(half)[1] - Bround))
m = [1, R(1, 3), R(1, 3), R(1, 3)]
gm = [R(2, 3), R(4, 9), R(4, 9), R(4, 9)]
claim('G3 mABJM (k=1, Delta = (1,1/3,1/3,1/3)): C = 27/(8 pi^2), b_1 = 3/2, B = 17/24',
      zero(C_D(m, 1) - 27 / (8 * sp.pi**2)) and bfr1_D(m, 1) == R(3, 2) and zero(bhr(m, 1)[1].subs(k, 1) - R(17, 24)))
claim('G3 mABJM leading F ratio sqrt(C_ABJM/C) = 4/(3 sqrt 3)', zero(sp.sqrt(C_ABJM(1).subs(k, 1) / C_D(m, 1)) - 4 / (3 * sp.sqrt(3))))
claim('G4 GMPS p=3 (Delta = (2/3,4/9,4/9,4/9)): C = 2187/(1024 pi^2), b_1 = 135/128, B = 157/384',
      zero(C_D(gm, 1) - R(2187, 1024) / sp.pi**2) and bfr1_D(gm, 1) == R(135, 128)
      and zero(bhr(gm, 1)[1].subs(k, 1) - R(157, 384)) and sum(gm) == 2)
claim('G4 control: Delta = (2/3,4/9,4/9,4/9) with 1/12 -> 1/11 in the first term fails',
      not zero(R(1, 24) - sum(1 / d for d in gm) / 11 + bfr1_D(gm, 1) - R(157, 384)))
# Hatsuda / 2609.31829 on the slice (1, d1, d2, d3), d1+d2+d3 = 1, k = 1
d1, d2 = sp.symbols('d1 d2', positive=True)
d3 = 1 - d1 - d2
sl = [1, d1, d2, d3]
Bh = (1 + d1**2 + d2**2 + d3**2) / (48 * d1 * d2 * d3) - R(1, 24)
Ch = 1 / (8 * sp.pi**2 * d1 * d2 * d3)
claim('G5 BHR general-Delta formula = Hatsuda (2609.31829 eq. Hatsuda_ABC_Us) on the slice Delta_1 = 1',
      zero(sp.simplify(bhr(sl, 1)[1].subs(k, 1) - Bh)) and zero(sp.simplify(C_D(sl, 1) - Ch)))
claim('G5 Hatsuda at d = 1/3: B = 17/24', Bh.subs({d1: R(1, 3), d2: R(1, 3)}) == R(17, 24))

# ---------------------------------------------------------------------------------------------- H. Freedman-Pufu N = 4 slice
print('H. real-mass deformation on the Freedman-Pufu slice (c, 0, 0), k = 1')
fp = [(1 + c) / 2, (1 + c) / 2, (1 - c) / 2, (1 - c) / 2]
Cc, Bc = bhr(fp, 1)
Bc = sp.simplify(Bc.subs(k, 1))
claim('H1 on Nosaka\'s locus: Delta_1 + Delta_3 = Delta_2 + Delta_4 = 1', fp[0] + fp[2] == 1 and fp[1] + fp[3] == 1)
claim('H1 C(c) = 2/(pi^2 (1-c^2)^2), B(c) = 1/24 + (1+c^2)/(3(1-c^2)^2)',
      zero(sp.simplify(Cc - 2 / (sp.pi**2 * (1 - c**2)**2))) and zero(sp.simplify(Bc - (R(1, 24) + (1 + c**2) / (3 * (1 - c**2)**2)))))
J = (1 - c**2)          # Freedman-Pufu on-shell action at (c, 0, 0)
claim('H1 FP two-derivative action J = 1 - c^2 = 4 sqrt(prod Delta)', zero(sp.expand(J**2 - 16 * sp.Mul(*fp))))
# Nosaka form (BHR eq:c-a-b-ABJM-m) with m_+^2 = m_-^2 = -c^2
mp2 = -c**2
alpha_m = (2 - 2 * mp2) / (6 * (1 + mp2)**2)
claim('H2 same as Nosaka (via BHR eq:c-a-b-ABJM-m) at m_+^2 = m_-^2 = -c^2', zero(sp.simplify(R(1, 24) + alpha_m - Bc)))
dF_over_n = -sp.pi * J * Bc                # delta F / n = -pi k (1-c^2) B at k = 1
s = sp.series(dF_over_n, c, 0, 11).removeO()
co = [sp.simplify(s.coeff(c, 2 * j)) for j in range(6)]
claim('H3 delta F/n: -3pi/8, -5pi/8, then -2pi/3 at c^4, c^6, c^8, c^10',
      co[0] == -3 * sp.pi / 8 and co[1] == -5 * sp.pi / 8 and all(co[j] == -2 * sp.pi / 3 for j in (2, 3, 4, 5)))
sB = sp.series(J * Bc, c, 0, 11).removeO()
claim('H3 (1-c^2) B has coefficient 2/3 at c^4, c^6, c^8', all(sB.coeff(c, 2 * j) == R(2, 3) for j in (2, 3, 4)))
sB2 = sp.series(Bc, c, 0, 11).removeO()
claim('H3 B itself: 3/8, 1, 5/3, 7/3, 3 at c^0..c^8 ((2j+1)/3 + 1/24 delta_j0)',
      [sB2.coeff(c, 2 * j) for j in range(5)] == [R(3, 8), 1, R(5, 3), R(7, 3), 3])
claim('H3 the coefficients beyond c^2 come from b_1(Delta) alone: -sum(1/Delta)/12 = -(2/3)/(1-c^2) cancels against J',
      zero(sp.simplify(J * sum(1 / d for d in fp) / 12 - R(2, 3))))
Bbad = sp.simplify(R(1, 24) - sum(1 / d for d in fp) / 12 + (1 - R(1, 5) * sum(d**2 for d in fp)) / (12 * sp.Mul(*fp)))
claim('H3 control: (1 - sum Delta^2/5) in b_1 changes the c^4 coefficient of delta F/n',
      sp.simplify(sp.series(-sp.pi * J * Bbad, c, 0, 6).removeO().coeff(c, 4)) != -2 * sp.pi / 3)

# ---------------------------------------------------------------------------------------------- I. Sasaki-Einstein table
print('I. tab:W2-SE7 in the mu ensemble')
# (V, |B|^2, L3, a0, a2, chi_bnd, chi(Y), b1, B)
se = {
    'S7': (1, 0, 0, 31104, 3456, 1, 1, 1, R(3, 8)),
    'V52': (R(81, 128), R(640, 3), -R(10240, 3), 34944, 4096, R(51, 128), 2, R(3, 4), R(1, 3)),
    'Q111': (R(3, 8), 384, 6144, -17280, 4608, R(17, 8), 4, R(1, 2), 0),
    'M111': (R(27, 128), R(640, 3), 2048, 10368, 4096, R(81, 128), 6, R(1, 4), R(1, 4)),
}
for name, row in se.items():
    Vv, B2, L3, A0, A2, cb, cY, bb1, BB = [sp.nsimplify(z) for z in row]
    ok = (A0 == 31104 - 54 * B2 - R(9, 2) * L3 and A2 == 3456 + 3 * B2 and Vv * A2 / 3456 == bb1
          and Vv * A0 / 82944 + cY / 24 - cb / 24 == BB
          and BB == cY / 24 + Vv * (R(1, 3) - B2 / 1152 - L3 / 13824)
          and cb == Vv * (1 + B2 / 192 + L3 / 2304))
    claim('I1 %s: a_0, a_2, b_1 = %s, B = %s, eq:W2-bSE' % (name, bb1, BB), ok)
claim('I1 control: V52 with -55|B|^2 in a_0 does not give 1/3',
      R(81, 128) * R(31104 - 55 * R(640, 3) + R(9, 2) * R(10240, 3), 82944) + R(2, 24) - R(51, 128) / 24 != R(1, 3))
# N^{0,1,0} with flux (sec:holo-SE and app:W2-SE of the paper)
VN = R(3, 8)
Bn = lambda xv: VN * R(10368, 82944) + R(3, 24) - R(9, 8) / 24 - R(3, 2) * xv**2
claim('I2 N010: B = 1/8 - 3x^2/2; x = 1/6 -> 1/12, x = 1/2 -> -1/4; dN = 5/64 - 1/24 = 7/192',
      Bn(0) == R(1, 8) and Bn(R(1, 6)) == R(1, 12) and Bn(R(1, 2)) == -R(1, 4) and R(5, 64) - R(1, 24) == R(7, 192)
      and VN * R(10368, 82944) + R(7, 192) == R(1, 12))
claim('I2 N010: C = 2V/pi^2 = 3/(4 pi^2), b_1 = 1/2', zero(2 * VN / sp.pi**2 - 3 / (4 * sp.pi**2)) and VN * 4608 / 3456 == R(1, 2))
claim('I2 control: no x in 1/6 + Z/3 gives 1/16',
      all(Bn(R(1, 6) + R(j, 3)) - R(1, 16) != 0 and (Bn(R(1, 6) + R(j, 3)) - R(1, 16)) % 1 != 0 for j in range(-6, 7)))

# ---------------------------------------------------------------------------------------------- J. AdS7 normalization
print('J. AdS7 x S^4 (fixed N): order-N part of a')
claim('J1 delta a/a = -xi_0/12 with N^2 xi_0 = a_0/4608 = 27/4 gives -(9/7) N on a = (16/7) N^3',
      R(31104, 4608) == R(27, 4) and R(16, 7) * (-R(27, 4) / 12) == -R(9, 7))
claim('J1 control: a_0 = 31104 with 1/9216 fails', R(16, 7) * (-R(31104, 9216) / 12) != -R(9, 7))

print('\n%d PASS, %d FAIL' % (NPASS, NFAIL))
raise SystemExit(1 if NFAIL else 0)
