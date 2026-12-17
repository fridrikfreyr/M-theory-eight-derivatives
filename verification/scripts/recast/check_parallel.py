#!/usr/bin/python3
"""check_parallel.py -- the cubic consistency of the shifted curvature at parallel-flux points, and the
comparison with the supercovariant curvature of eleven-dimensional supergravity (paper, app:shifted,
eq:W5-cubic and eq:W5-susy).

Run from the verification directory:
    OPENBLAS_NUM_THREADS=1 python3 -B scripts/recast/check_parallel.py [prime]
About 6 min and 120 MB on one local core (2026-12-12). Exact: Lorentzian parts in rationals,
the rest modulo a prime p = 1 mod 4 below 2^21 (default 2097133; also run with 2097097).

A point is a pair (R, G) at one tangent space: R an algebraic curvature tensor with zero Ricci tensor
whose bivector image annihilates G (the integrability condition of a parallel G), and G with G^G = 0.
Every relation used by build.py at R-degree three (cyclic identity, Ricci terms moved to lower degree,
the commutator U, the eight-form W) vanishes there, so evaluation at points factors through the seven
cubic coordinates of the quotient. The points are Euclidean or complex; every identity is polynomial.
"""
import sys, time, resource, random, itertools
import numpy as np
import modp

results = []


def check(name, ok):
    results.append(bool(ok))
    print(('PASS ' if ok else 'FAIL ') + name, flush=True)


RECAST = ['-1/6', '-1/24', '1/24', '-1/288']
SUSY = ['0', '-1/24', '-1/216', '1/864']
INVISIBLE = ['-117/4', '117/4', '-13/4', '1']


def lorentzian():
    import sympy as sp, spinor
    sign, fit, ok = spinor.lorentz_projection(1, 1, seed=1)
    check('integrability: Gamma^(1) part of Gamma^b[D_a,D_b] gives the Einstein equation with our sign of M '
          '(the opposite sign fails)', sign == 1)
    check('Gamma^(2) part of [D_a,D_b] = R - (H_ac,bd - H_ad,bc)/24 - g^M/216 + S I/864, exact, rank 4',
          ok and fit == [sp.Rational(x) for x in SUSY])
    check('the supercovariant shift differs from the recast shift', fit != [sp.Rational(x) for x in RECAST])
    v11 = spinor.lorentz_projection(1, 0, seed=2)[1]
    v22 = spinor.lorentz_projection(0, 1, seed=2)[1]
    v = spinor.lorentz_projection(1, 1, seed=2)[1]
    v12 = [a - b - c for a, b, c in zip(v, v11, v22)]
    A = sp.Matrix([v11, v12, v22, [sp.Rational(x) for x in INVISIBLE]]).T
    target = sp.Matrix([sp.Rational(x) for x in RECAST])
    check('deformed connections nabla + c1 Gamma_a G - c2 G_a: no H_ab,cd term, g^M : S I = -4 : 1; '
          'the recast shift is outside their span even with the invisible combination added',
          v11 == [0, 0, sp.Rational(-1, 216), sp.Rational(1, 864)] and v22 == [0, sp.Rational(-1, 8), 0, 0]
          and v12 == [0, sp.Rational(1, 12), 0, 0] and A.rank() == 3 and A.row_join(target).rank() == 4)


def cubic(P):
    import points as V
    fams = dict(V.FAMILIES); fams.update(V.null_families())
    E, g2r3, dirs, bad = [], [], [], 0
    for name, nh, nk, R, G in V.points(4, 7, fams):
        A = (np.einsum('abce,edfg->abcdfg', R, G) + np.einsum('abde,cefg->abcdfg', R, G)
             + np.einsum('abfe,cdeg->abcdfg', R, G) + np.einsum('abge,cdfe->abcdfg', R, G)) % P
        cyc = (R + np.einsum('acdb->abcd', R) + np.einsum('adbc->abcd', R)) % P
        bad += A.any() or cyc.any() or (np.einsum('eaeb->ab', R) % P).any() or not V.wedge_zero(
            {k: int(G[k]) for k in itertools.combinations(range(11), 4) if G[k]})
        E.append([modp.monomial(f, {'R': R, 'G': G}) for f in V.REPS])
        g2r3.append(V.poly_value(V.ROOT + 'G2R3.txt', R, G))
        dirs.append([V.J_first(R, X) for X in V.directions(V.bilinears(G))])
    check(f'{len(E)} points in {len(fams)} families: cyclic, Ricci-flat, R.G = 0, G^G = 0', bad == 0)
    E = np.array(E, np.int64); Em = np.array(dirs, np.int64); b = np.array(g2r3, np.int64).reshape(-1, 1)
    t = [modp.fr(x) for x in V.TARGET_BUILD]
    m = [[modp.fr(x) for x in row] for row in V.M_BUILD]
    check('the seven cubic coordinates of build.py reproduce G2R3 and the four shift directions at every point',
          all((sum(int(E[i, j])*t[j] for j in range(7)) - g2r3[i]) % P == 0 for i in range(len(E)))
          and all((sum(int(E[i, j])*m[j][k] for j in range(7)) - dirs[i][k]) % P == 0
                  for i in range(len(E)) for k in range(4)))
    s = [modp.fr(x) for x in RECAST]
    fit = lambda sh: all((sum(int(Em[i, k])*sh[k] for k in range(4)) - g2r3[i]) % P == 0 for i in range(len(E)))
    check('J(R + recast shift) reproduces the algebraic G2R3 at every point', fit(s))
    check('control: the opposite sign of H_ab,cd in the shift fails', not fit([(-s[0]) % P] + s[1:]))
    r, rd, rt = modp.rank(E), modp.rank(Em), modp.rank(np.hstack([Em, b]))
    null = [modp.lift(x) for x in modp.nullspace(E)[0]]
    inv = [modp.lift(x) for x in modp.nullspace(Em)[0]]
    print(f'     points see {r} of 7 coordinates (invisible: {null}); directions rank {rd}, with G2R3 {rt};'
          f' invisible shift combination {inv}')
    check('points see 6 cubic coordinates, the shift directions span 3, G2R3 lies in their span: '
          '3 consistency conditions', r == 6 and rd == 3 and rt == 3)
    check('shift combination invisible at the points is (-117/4, 117/4, -13/4, 1)',
          [modp.fr(x) for x in inv] == [modp.fr(x) for x in INVISIBLE])
    from fractions import Fraction as Fr
    mm = [[Fr(x) for x in row] for row in V.M_BUILD]
    res = [sum(mm[i][k]*Fr(SUSY[k]) for k in range(4)) - Fr(V.TARGET_BUILD[i]) for i in range(7)]
    md = [sum(mm[i][k]*Fr(INVISIBLE[k]) for k in range(4)) for i in range(7)]
    check('the supercovariant shift misses all seven coordinates, and adding the invisible combination changes '
          'only the fifth and sixth', all(res) and md[:4] == [0]*4 and md[6] == 0)
    lines = list(modp.read(V.ROOT + 'G2R3.txt'))
    detected = 0
    for c, f in lines:
        bb = b.ravel().copy()
        for k, (name, nh, nk, R, G) in enumerate(V.points(4, 7, fams)):
            bb[k] = (bb[k] + modp.monomial(f, {'R': R, 'G': G})) % P
        detected += modp.rank(np.hstack([Em, bb.reshape(-1, 1)])) > rd
    print(f'     a unit change of one G2R3 coefficient is detected for {detected} of {len(lines)}')
    check('control: a unit change of a G2R3 coefficient is detected for 21 of the 24', detected == 21)


def clifford(P):
    import points as V, spinor as C
    cl = C.Cliff()
    rng = random.Random(11)
    STRUCT = {'str': lambda *c: C.t8_trace(c, 'str'), 'tt': lambda *c: C.t8_trace(c, 'tt'),
              'eul': lambda *c: C.euler_trace(c, cl)}
    multi = lambda f, A, B: sum(f(*[B if j == k else A for j in range(4)]) for k in range(4)) % P

    def generic_R():
        R = np.zeros((11,)*4, np.int64)
        for _ in range(3):
            A = np.zeros((11, 11), np.int64)
            for a in range(11):
                for b in range(a, 11):
                    A[a, b] = A[b, a] = rng.randrange(-3, 4)
            R = (R + np.einsum('ac,bd->abcd', A, A) - np.einsum('ad,bc->abcd', A, A)) % P
        return R
    t8rows, t8rhs, erows, erhs = [], [], [], []
    for _ in range(4):
        R = generic_R(); Rh = cl.Rhat(R)
        t8rows.append([STRUCT['str'](Rh, Rh, Rh, Rh), STRUCT['tt'](Rh, Rh, Rh, Rh)])
        t8rhs.append(sum(modp.fr(c)*modp.monomial(f, {'R': R}) for c, f in modp.read(V.ROOT + 't8t8R4.txt')) % P)
        erows.append([STRUCT['eul'](Rh, Rh, Rh, Rh)])
        erhs.append(sum(modp.fr(c)*modp.monomial(f, {'R': R}) for c, f in modp.read(V.ROOT + 'E.txt')) % P)
    s1, s2 = modp.solve(t8rows, t8rhs), modp.solve(erows, erhs)
    check('t8t8R^4 and the Euler term are spinor traces of (1/4) R Gamma^(2) (four generic tensors, three weights)',
          s1 is not None and s2 is not None)
    al, be = s1; ga, = s2
    print(f'     t8t8R^4 = {modp.lift(al)} t8 Str(C^4) + {modp.lift(be)} t8 Tr(C^2)Tr(C^2);'
          f'  E = {modp.lift(ga)} Tr(Gamma^(8) C^4)')
    W = {'str': al, 'tt': be, 'eul': ga*pow(4, P - 2, P) % P}
    J = lambda d: sum(W[s]*d[s] for s in W) % P
    rows, okK = [], True
    for name, nh, nk, R, G in V.points(3, 7, V.FAMILIES):
        B = V.bilinears(G); K = cl.K(G); half = pow(2, P - 2, P)
        want1 = ((B['M']*pow(12, P - 2, P) - B['S']*np.eye(11, dtype=np.int64)*pow(144, P - 2, P)) % P)*half % P
        K2, kco = cl.project2(K)
        susy = V.shift_tensor(B, SUSY)
        okK &= ((cl.one_form_part(K) - want1) % P == 0).all() and ((kco - susy*half) % P == 0).all()
        Rh = cl.Rhat(R)
        rows.append(dict(full={s: multi(f, Rh, K) for s, f in STRUCT.items()},
                         two={s: multi(f, Rh, K2) for s, f in STRUCT.items()},
                         rest={s: multi(f, Rh, (K - K2) % P) for s, f in STRUCT.items()},
                         g2r3=V.poly_value(V.ROOT + 'G2R3.txt', R, G), dj=V.J_first(R, susy)))
    check('Euclidean points: the Gamma^(1) and Gamma^(2) parts of [D_a,D_b] as in the Lorentzian check', okK)
    check('positive control: the spinor-trace J of the Gamma^(2) part equals J(R_susy) from the monomials',
          all(J(r['two']) == r['dj'] for r in rows))
    check('J(R_susy) does not reproduce G2R3', not all(r['dj'] == r['g2r3'] for r in rows))
    check('the spinor-trace J of the full Clifford-valued curvature does not reproduce G2R3',
          not all(J(r['full']) == r['g2r3'] for r in rows))
    A = np.array([[r['rest'][s] for s in ('str', 'tt', 'eul')] for r in rows], np.int64)
    b = np.array([(r['g2r3'] - r['dj']) % P for r in rows], np.int64).reshape(-1, 1)
    ra, rb = modp.rank(A), modp.rank(np.hstack([A, b]))
    check(f'free weights on the Gamma^(6) and Gamma^(10) parts do not help: rank {ra}, with the residual {rb}', rb > ra)


def main():
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 2097133
    modp.setprime(p)
    print(f'prime {p}', flush=True)
    t0 = time.time()
    lorentzian()
    cubic(p)
    clifford(p)
    expected = 18
    print(f'{sum(results)} PASS, {len(results) - sum(results)} FAIL ({len(results)} of {expected} checks ran); '
          f'{time.time() - t0:.0f} s, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//2**20} MB')
    sys.exit(0 if all(results) and len(results) == expected else 1)


if __name__ == '__main__':
    main()
