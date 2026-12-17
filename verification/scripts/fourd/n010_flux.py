#!/usr/bin/env python3
"""n010_flux.py -- the Airy constant of AdS4 x N^{0,1,0}: flux on the filling T*CP2 and the Fermi gas of the
dual N=3 theory with (k, r1, r2) = (1, 1, 0).

Run from the verification directory:
    OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -B scripts/fourd/n010_flux.py               # 72 s, 0.53 GB
    ... n010_flux.py --exact-only                                                               # part A, < 1 s
The last line reads "<n> passed, <m> failed"; the exit status is 1 if any claim failed.

Part A (exact, Fractions).  Topology of Y = T*CP2 (zero section CP2, H the hyperplane class):
c(TY)|_CP2 = c(T CP2) c(T* CP2) = (1+H)^3 (1-H)^3, so c1 = 0, c2 = -3H^2, p1 = -2 c2 = 6H^2, lambda = p1/2 = 3H^2.
H^4_c(Y) = H_4(Y) = Z[CP2], H^4(Y) = Z H^2; the map H^4_c -> H^4 sends PD[CP2] to e(N) = c2(T*CP2) = 3H^2, so the
intersection form on H^4_c is (+3) in the complex orientation and H^4(N010) = coker = Z_3.  Witten's condition
(hep-th/9609122 eq. (1.2)): [G/2pi] - lambda/2 in H^4(Y, Z).  With G/2pi = x PD[CP2] (the L^2 class):
3x - 3/2 in Z, i.e. x in 1/6 + Z/3, and the C-field class at infinity is (3x - 3/2) mod 3.
Charge: N_inf = N + (1/2) g.g - (chi(Y) - chi_bnd)/24 (complex orientation; flux and M2-branes on the same side,
the curvature term on the other, as in the Calabi-Yau tadpole), so
B = nu a_0/82944 + (chi(Y) - chi_bnd)/24 - (1/2) g.g = 1/8 - 3x^2/2.
Sign controls: (i) the sextic fourfold (chi = 2610, lambda/2 = -15H^2/2): N = chi/24 - g^2/2 is an integer for every
allowed g, N = chi/24 + g^2/2 is not; (ii) ABJ: on Tot(O(-k) -> CP3) the torsion M gives -(1/2) g.g = +M^2/(2k),
the quadratic part of the field-theory shift (AHHO 0906.2390, Q_2^Maxwell of their sec. 3.4); the other sign fails.

Part B (numerical, double precision, checked on two grids).  The S^3 partition function of
U(N)_k x U(N)_{-k} with r1 (r2) fundamental hypermultiplets on the first (second) node as a Fermi gas
(Marino-Putrov 1110.4066 eq. (rho_wigner_quiv)): rho = f(p) g1(q) f(p+q) g2(q), hbar = 2 pi k,
f(p) = 1/(2cosh(p/2)), g_i(q) = (2cosh(q/2k))^(-r_i); f(p+q) = e^{-iq^2/2hbar} f(p) e^{iq^2/2hbar}.
In the q-representation f(p) has kernel 1/(2 hbar cosh(pi(q-q')/hbar)); we diagonalize
g1^{1/2} f(p+q) g2 f(p) g1^{1/2} (same traces) by the trapezoid rule (inner variable on a longer grid), take
Z(N) = e_N(eigenvalues), and solve |Z(N+1)/Z(N)| = Ai[C^{-1/3}(N+1-B)]/Ai[C^{-1/3}(N-B)] for B with
C = (2k+r)/(pi^2 (k+r)^2).  Controls: ABJM k=1 (B = 3/8, Z(1) = 1/4, Z(2) = 1/(16 pi)); Marino-Putrov's r1 = r2
formula at (1,1,1) (B = -5/108); the direct N = 1 matrix integral.
Memory: two complex matrices of 2001 x 3501 and one of 2001^2 (L = 80, h = 0.08): 0.34 GB stored, peak RSS
0.53 GB measured; 7-13 s per configuration, 72 s in all (this machine).
"""
import argparse, resource, sys, time
from fractions import Fraction as Q

NPASS = NFAIL = 0


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


# ---------------------------------------------------------------- part A: exact topology and arithmetic
def polymul(a, b, n):
    """product of truncated polynomials in H (lists of Fractions), degree <= n"""
    c = [Q(0)] * (n + 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            if i + j <= n:
                c[i + j] += x * y
    return c


def polypow(a, e, n):
    r = [Q(1)] + [Q(0)] * n
    for _ in range(e):
        r = polymul(r, a, n)
    return r


def binomial_series_inv(a, n):
    """1/a for a truncated polynomial with a[0] = 1"""
    r = [Q(0)] * (n + 1)
    r[0] = Q(1)
    for m in range(1, n + 1):
        r[m] = -sum(a[i] * r[m - i] for i in range(1, min(m, len(a) - 1) + 1))
    return r


def part_a():
    # Chern classes of T*CP2 on the zero section
    cT = polypow([Q(1), Q(1)], 3, 2)          # c(T CP2) = (1+H)^3
    cTs = polypow([Q(1), Q(-1)], 3, 2)        # c(T* CP2) = (1-H)^3
    cY = polymul(cT, cTs, 2)
    c1, c2 = cY[1], cY[2]
    p1 = c1 * c1 - 2 * c2
    lam = p1 / 2
    claim('T*CP2: c1 = 0, c2 = -3H^2, p1 = 6H^2, lambda = 3H^2', (c1, c2, p1, lam) == (0, -3, 6, 3))
    claim('T*CP2: lambda/2 = 3/2 H^2 is not integral (G = 0 forbidden; w4 = H^2 mod 2 != 0)',
          (lam / 2).denominator == 2 and lam % 2 == 1)
    # self-intersection of the zero section = int_X c_n(T*X) = (-1)^n chi(X); control on T*CP1 (Eguchi-Hanson, -2)
    eN = cTs[2]
    claim('self-intersection of the zero section of T*CP2 = c2(T*CP2) = +3 = (-1)^2 chi(CP2)', eN == 3)
    eN1 = polypow([Q(1), Q(-1)], 2, 1)[1]
    claim('control: zero section of T*CP1 has self-intersection -2 (the -2 curve of Eguchi-Hanson)', eN1 == -2)
    # cohomology of the boundary from the pair sequence: H^4_c = Z --(x3)--> H^4 = Z -> H^4(dY) -> H^5_c = H_3 = 0
    claim('H^4(N010) = coker(H^4_c -> H^4) = Z_3, H^3(N010) = 0 (injective), H^2(N010) = Z (H^2_c = H_6 = 0)',
          abs(eN) == 3)
    # flux quantization: [G/2pi] = x PD[CP2] |-> 3x H^2 ; 3x - lambda/2 in Z
    allowed = [Q(p, 6) for p in range(-30, 31) if (3 * Q(p, 6) - lam / 2).denominator == 1]
    claim('allowed x = 1/6 + Z/3 (= p/6, p odd); x = 0 excluded',
          allowed == [Q(p, 6) for p in range(-30, 31) if p % 2] and Q(0) not in allowed,
          '[%s, ...]' % ', '.join(str(x) for x in allowed if abs(x) < 1))
    bnd = {x: int(3 * x - lam / 2) % 3 for x in allowed}
    claim('C-field class at infinity: x = +-1/2 trivial, x = +-1/6 the two non-trivial classes of Z_3',
          bnd[Q(1, 2)] == bnd[Q(-1, 2)] == 0 and {bnd[Q(1, 6)], bnd[Q(-1, 6)]} == {1, 2})
    half_gg = {x: eN * x * x / 2 for x in allowed}
    cls = {}
    for x in allowed:
        cls.setdefault(bnd[x], set()).add(half_gg[x] % 1)
    claim('(1/2) g.g mod 1 depends only on the class at infinity: 3/8 (trivial), 1/24 (non-trivial)',
          cls == {0: {Q(3, 8)}, 1: {Q(1, 24)}, 2: {Q(1, 24)}}, str(cls))
    # B at G = 0 from the table of Sasaki-Einstein data (tab:W2-SE7, eq:W2-bSE; input): chi(Y)/24 + nu [1/3 - |B|^2/1152 - L3/13824]
    nu, B2, L3, chiY, chib, a0 = Q(3, 8), Q(384), Q(0), Q(3), Q(9, 8), Q(10368)
    B0 = chiY / 24 + nu * (Q(1, 3) - B2 / 1152 - L3 / 13824)
    loc, dN = nu * a0 / 82944, (chiY - chib) / 24
    claim('B(G=0) = 1/8 = local 3/64 + delta N 5/64', (B0, loc, dN, loc + dN) == (Q(1, 8), Q(3, 64), Q(5, 64), Q(1, 8)))
    Bx = {x: B0 - half_gg[x] for x in allowed}
    claim('B(x = +-1/6) = 1/12, B(x = +-1/2) = -1/4, B(x = +-5/6) = -11/12 = 1/12 - 1',
          (Bx[Q(1, 6)], Bx[Q(-1, 6)], Bx[Q(1, 2)], Bx[Q(-1, 2)], Bx[Q(5, 6)]) ==
          (Q(1, 12), Q(1, 12), Q(-1, 4), Q(-1, 4), Q(-11, 12)))
    claim("split of tab:W2-SE7: 5/64 = 7/192 + 1/24 and 3/64 + 7/192 = 1/12",
          Q(5, 64) == Q(7, 192) + Q(1, 24) and Q(3, 64) + Q(7, 192) == Q(1, 12))
    # 1/16 is attained by no allowed flux: 1/8 - 3x^2/2 = 1/16 needs x^2 = 1/24 (irrational x), and
    # 1/16 is congruent mod 1 to neither 1/12 nor -1/4
    x2 = (B0 - Q(1, 16)) * 2 / eN
    claim('B = 1/16 corresponds to no allowed flux (x^2 = 1/24; 1/16 != 1/12, -1/4 mod 1)',
          x2 == Q(1, 24) and (Q(1, 16) - Q(1, 12)) % 1 != 0 and (Q(1, 16) + Q(1, 4)) % 1 != 0)
    claim('control: B = 1/16 is not among the allowed values', not any(b == Q(1, 16) for b in Bx.values()))
    # sign control (i): the sextic fourfold in P^5, c(X) = (1+H)^6/(1+6H), int H^4 = 6
    cX = polymul(polypow([Q(1), Q(1)], 6, 4), binomial_series_inv([Q(1), Q(6)], 4), 4)
    chi = cX[4] * 6
    lamX = -cX[2]                                # c1 = 0: lambda = -c2
    gs = [Q(2 * m + 1, 2) for m in range(-4, 4)] if (lamX / 2).denominator == 2 else []
    good = all((chi / 24 - 6 * g * g / 2).denominator == 1 for g in gs)
    bad = all((chi / 24 + 6 * g * g / 2).denominator == 1 for g in gs)
    claim('sextic fourfold: chi = 2610, c2 = 15H^2, lambda/2 half-integral; N = chi/24 - g^2/2 integral for all g',
          cX[1] == 0 and chi == 2610 and cX[2] == 15 and len(gs) > 0 and good)
    claim('control: with the opposite sign, N = chi/24 + g^2/2 is not integral', not bad)
    # sign control (ii): ABJ.  Tot(O(-k) -> CP3): PD[CP2 in zero section] |-> h * (-k h); intersection -k.
    # AHHO: Q2 = N2 + k/8 + b0 (N4 - k/2) + k b0^2/2 + Q_anom, b0 = 1/2 - N4/k  ->  N2 + N4/2 - N4^2/(2k) + Q_anom.
    ok_ahho = ok_sign = True
    bad_sign = True
    for k in range(1, 9):
        for M in range(0, k + 1):
            b0 = Q(1, 2) - Q(M, k)
            qf = Q(k, 8) + b0 * (M - Q(k, 2)) + Q(k, 2) * b0 * b0
            ok_ahho &= qf == Q(M, 2) - Q(M * M, 2 * k)
            gg = -k * Q(M, k) ** 2                    # y = M/k, intersection -k
            # field theory B(M) - B(0) = -qf; with the mean rank N + M/2: -qf + M/2 = M^2/(2k)
            ok_sign &= (-qf + Q(M, 2)) == -gg / 2
            bad_sign &= (-qf + Q(M, 2)) == gg / 2 or M == 0
    claim('AHHO Maxwell charge: k/8 + b0(N4 - k/2) + k b0^2/2 = N4/2 - N4^2/(2k)  (k <= 8)', ok_ahho)
    claim('ABJ: B(M) - B(0) at fixed mean rank = M^2/(2k) = -(1/2) g.g on Tot(O(-k) -> CP3)', ok_sign)
    claim('control: +(1/2) g.g in place of -(1/2) g.g does not reproduce ABJ', not bad_sign)
    # K_{CP3} (k = 4, the Calabi-Yau case): lambda = 10 h^2 is even, so G = 0 is allowed and y in Z/4
    cK = polymul(polypow([Q(1), Q(1)], 4, 2), [Q(1), Q(-4)], 2)
    claim('K_CP3: c1 = 0, lambda = -c2 = 10 h^2 even (integral flux, torsion M <-> y = M/4)',
          cK[1] == 0 and -cK[2] == 10)


# ---------------------------------------------------------------- part B: Fermi gas
def fermi_eigs(k, r1, r2, L, h, D=60.0):
    import numpy as np
    hb = 2 * np.pi * k
    q = np.arange(-L, L + h / 2, h)
    s = np.arange(-L - D, L + D + h / 2, h)
    Mqs = h / (2 * hb * np.cosh(np.pi * (q[:, None] - s[None, :]) / hb))
    Msq = np.ascontiguousarray(Mqs.T)
    g = lambda x, nf: (2 * np.cosh(x / (2 * k))) ** (-nf)
    Pq, Ps = np.exp(1j * q ** 2 / (2 * hb)), np.exp(1j * s ** 2 / (2 * hb))
    A = (np.sqrt(g(q, r1)) * np.conj(Pq))[:, None] * Mqs * (Ps * g(s, r2))[None, :]
    del Mqs
    R = (A @ Msq) * np.sqrt(g(q, r1))[None, :]
    del A, Msq
    ev = np.linalg.eigvals(R)
    return ev[np.argsort(-np.abs(ev))]


def esym(ev, nmax):
    import numpy as np
    e = np.zeros(nmax + 1, dtype=complex)
    e[0] = 1
    for x in ev:
        e[1:] = e[1:] + x * e[:-1]
    return e


def Z1_direct(k, r1, r2, L=40.0, h=0.04):
    import numpy as np
    x = np.arange(-L, L + h / 2, h)
    mu, nu = x[:, None], x[None, :]
    f = (np.exp(1j * k * (mu ** 2 - nu ** 2) / (4 * np.pi)) * (2 * np.cosh(mu / 2)) ** (-r1)
         * (2 * np.cosh(nu / 2)) ** (-r2) / (2 * np.cosh((mu - nu) / 2)) ** 2)
    return f.sum() * h * h / (4 * np.pi ** 2)


def airy_B(Z, C):
    import mpmath as mp
    mp.mp.dps = 30
    C = mp.mpf(C)
    c = C ** (-mp.mpf(1) / 3)
    la = lambda z: mp.log(mp.airyai(z))
    out = {}
    for N in range(1, len(Z) - 1):
        t = mp.log(abs(Z[N + 1])) - mp.log(abs(Z[N]))
        out[N] = mp.findroot(lambda B: la(c * (N + 1 - B)) - la(c * (N - B)) - t, mp.mpf('0.05'))
    return out


def airy_CB(Z, N):
    import mpmath as mp
    t1 = mp.log(abs(Z[N + 1])) - mp.log(abs(Z[N]))
    t2 = mp.log(abs(Z[N + 2])) - mp.log(abs(Z[N + 1]))
    la = lambda z: mp.log(mp.airyai(z))

    def F(C, B):
        c = C ** (-mp.mpf(1) / 3)
        return [la(c * (N + 1 - B)) - la(c * (N - B)) - t1, la(c * (N + 2 - B)) - la(c * (N + 1 - B)) - t2]
    return mp.findroot(F, (mp.mpf('0.08'), mp.mpf('0.05')))


def aitken(b, n):
    d1, d2 = b[n] - b[n - 1], b[n - 1] - b[n - 2]
    return b[n] - d1 * d1 / (d1 - d2)


def part_b():
    import numpy as np
    import mpmath as mp
    NMAX = 22
    cases = [  # (k, r1, r2, target B, label)
        (1, 0, 0, Q(3, 8), 'ABJM k=1 (control)'),
        (1, 1, 1, Q(-5, 108), 'Marino-Putrov r1=r2=1, k=1 (control)'),
        (1, 1, 0, Q(1, 12), 'N010 theory (1,1,0)'),
        (1, 0, 1, Q(1, 12), 'N010 theory (1,0,1) (parity image)'),
        (1, 2, 0, None, 'closed-form test (1,2,0)'),
        (2, 2, 0, None, 'closed-form test (2,2,0)'),
        (2, 1, 1, Q(0), 'Marino-Putrov r1=r2=1, k=2 = N010/Z2 (control)'),
    ]

    def b_closed(k, r1, r2):  # a conjectured closed form, tested here; r1 = r2 is Marino-Putrov's (shiftmatter)
        r = r1 + r2
        return Q(2 * k - 3 * r, 48) + Q(k, 3 * (k + r) ** 2) + Q((r1 - r2) ** 2, 16 * (2 * k + r))
    claim('Marino-Putrov (shiftmatter) with N_f = r/2, alpha = N_f/k equals 2304.01734 eq. (N010:S3)',
          all(Q(1, 3 * k) / (1 + 2 * Q(r, 2 * k)) ** 2 + Q(k, 24) * (1 - 3 * Q(r, 2 * k)) ==
              Q(2 * k - 3 * r, 48) + Q(k, 3 * (k + r) ** 2) for k in range(1, 6) for r in range(0, 8)))
    claim('(N010:S3) at k = r = 1 is 1/16; closed form at (1,1,0): 1/16 + 1/48 = 1/12',
          b_closed(1, Q(1, 2), Q(1, 2)) == Q(1, 16) and b_closed(1, 1, 0) == Q(1, 12))
    claim('Marino-Putrov C = 2(1+alpha)/(pi^2 k (1+2 alpha)^2) = (2k+r)/(pi^2 (k+r)^2) at alpha = r/(2k)',
          all(2 * (1 + Q(r, 2 * k)) / (k * (1 + 2 * Q(r, 2 * k)) ** 2) == Q(2 * k + r, (k + r) ** 2)
              for k in range(1, 6) for r in range(0, 8)))
    # 2304.01734 eq. (N010:TTI:all), r1 = r2 = r/2: N^{3/2} - c N^{1/2} with hat N = N + (7r-2k)/48 + 2/(3(k+r)),
    # c = r/4 + (3k+2r)/(k+r)^2; the effective shift hat N - 2c/3 - N, minus (-B_S3), against b_1 = nu(1+|B|^2/1152)
    def tti_minus_s3(k, r):
        sh = Q(7 * r - 2 * k, 48) + Q(2, 3 * (k + r)) - Q(2, 3) * (Q(r, 4) + Q(3 * k + 2 * r, (k + r) ** 2))
        return -sh - (Q(2 * k - 3 * r, 48) + Q(k, 3 * (k + r) ** 2))
    claim('TTI: at k = r = 1 the shift is N - 9/16 = N - (1/2 + 1/16), i.e. b_1 + B_S3 at r1 = r2 = 1/2',
          tti_minus_s3(1, 1) == Q(1, 2))
    claim('TTI minus S3 shift = 1/k = b_1(S7/Z_k) for ABJM (r = 0), k <= 8',
          all(tti_minus_s3(k, 0) == Q(1, k) for k in range(1, 9)))
    claim('TTI minus S3 shift at r = k (N010/Z_k, r1 = r2) = k/12 + 5/(12k), equal to b_1 = 1/(2k) only at k = 1',
          all(tti_minus_s3(k, k) == Q(k, 12) + Q(5, 12 * k) for k in range(1, 9)) and
          [k for k in range(1, 9) if tti_minus_s3(k, k) == Q(1, 2 * k)] == [1])
    for (k, r1, r2, target, label) in cases:
        t0 = time.time()
        ev = fermi_eigs(k, r1, r2, 80.0, 0.08)
        Z = esym(ev, NMAX)
        r = r1 + r2
        C = mp.mpf(2 * k + r) / (mp.pi ** 2 * (k + r) ** 2)
        Bs = airy_B([complex(z) for z in Z], C)
        Bext = aitken(Bs, NMAX - 1)
        tgt = target if target is not None else b_closed(k, r1, r2)
        tol = 20 * abs(Bs[NMAX - 1] - Bs[NMAX - 2])
        err = abs(Bext - mp.mpf(tgt.numerator) / tgt.denominator)
        claim('%s: B(N) -> %s' % (label, tgt), err < tol,
              'B(21) = %s, Aitken %s, |diff| %.1e < %.1e (%.0f s)' % (
                  mp.nstr(Bs[NMAX - 1], 10), mp.nstr(Bext, 10), float(err), float(tol), time.time() - t0))
        if (k, r1, r2) == (1, 0, 0):
            claim('ABJM k=1: Z(1) = 1/4, Z(2) = 1/(16 pi)',
                  abs(Z[1] - 0.25) < 1e-11 and abs(Z[2] - 1 / (16 * np.pi)) < 1e-13)
        if r1 != r2 or (k, r1) == (1, 1):
            z1 = Z1_direct(k, r1, r2)
            claim('%s: Tr rho = direct N=1 matrix integral (up to parity conjugation)' % label,
                  min(abs(Z[1] - z1), abs(Z[1] - np.conj(z1))) < 1e-9 * abs(z1),
                  '%s vs %s' % (complex(Z[1]), complex(z1)))
        if (k, r1, r2) == (1, 1, 0):
            Cf, Bf = airy_CB([complex(z) for z in Z], 19)
            claim('(1,1,0): joint fit at N = 19..21 gives C pi^2 = 3/4', abs(Cf * mp.pi ** 2 - 0.75) < 1e-6,
                  'C pi^2 = %s, B = %s' % (mp.nstr(Cf * mp.pi ** 2, 10), mp.nstr(Bf, 8)))
            claim('control: (1,1,0) B(N) does not tend to 1/16', abs(Bext - mp.mpf(1) / 16) > 1e-2)
            ph = np.angle(Z[2:NMAX] / Z[1:NMAX - 1])
            dv = np.abs(ph - np.pi / 12)
            claim('(1,1,0): arg Z(N+1)/Z(N) -> pi/12, deviation decreasing to < 1e-5 at N = 21 (Z ~ e^{i pi N/12}|Z|)',
                  np.all(np.diff(dv) < 0) and dv[-1] < 1e-5, 'deviation %.1e (N=1), %.1e (N=21)' % (dv[0], dv[-1]))
            ev2 = fermi_eigs(k, r1, r2, 60.0, 0.1)
            Z2 = esym(ev2, NMAX)
            dev = np.max(np.abs(Z2[1:] / Z[1:] - 1))
            claim('(1,1,0): Z(N), N <= 22, agrees on the grids (L,h) = (80,0.08), (60,0.1) to 1e-9', dev < 1e-9,
                  'max rel dev %.1e' % dev)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exact-only', action='store_true')
    args = ap.parse_args()
    t0 = time.time()
    part_a()
    if not args.exact_only:
        part_b()
    print('%d passed, %d failed (%.0f s, maxrss %.0f MB)' % (NPASS, NFAIL, time.time() - t0,
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20))
    sys.exit(1 if NFAIL else 0)
