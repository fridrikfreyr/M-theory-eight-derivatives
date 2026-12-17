#!/usr/bin/env python3
"""n010_torsion.py -- the torsion class of the AdS4 x N^{0,1,0} duals of T(k,r1,r2)_{N1,N2} (app:W2-SE of the paper).

T(k,r1,r2)_{N1,N2} = U(N1)_k x U(N2)_{-k} with r1 (r2) fundamental hypermultiplets on the level +k (-k) node.
Run from the verification directory (standard library only, exact integer and Fraction arithmetic, < 10 s):
    python3 -E -B scripts/fourd/n010_torsion.py

Part A (topology of the filling Y = T*CP2 and of X7 = N^{0,1,0} = S(T*CP2)).  Cohomology of X7 from the pair
sequence with the map H^4_c(Y) -> H^4(Y) given by the self-intersection e = +3 of the zero section; the linking
form on H^4(X7) = Z_3 and its quadratic refinement (1/2) g.g mod 1; the shifted set x in 1/6 + Z/3, its boundary
classes, the action of parity x -> -x, integer shifts x -> x + 1 (other bulk lift, same class), and the absence of
an orientation-reversing self-equivalence of X7 (-1 is not a square mod 3).  Control: T*CP1, X = RP3 (e = -2).

Part B (Hanany-Witten).  IIB circle configurations of 5-branes with charges (p,q): A = (1,0), B = (1,k), D = (0,1)
(several D allowed); n_i D3-branes in the interval after brane i.  Crossing adjacent a, b replaces the middle number
by n_prev + n_next - n_mid + |<a,b>|, <a,b> = a1 b2 - a2 b1 (ABJ move: k D3-branes, 0906.2390 sec. 3.1).  All affine
functions of the n_i (one per cyclic ordering) that are invariant under every move are found from the Smith normal
form of the integer system: their group is Z (the constant) + Z_m.  Parity reverses the cyclic order.

Part C (the map).  With (A3) additivity the bulk class is an affine invariant, c = alpha L + beta in Z_m; parity
covariance c(P x) = -c(x) fixes beta; then the classes of the equal-rank one-flavour theories follow, and only then
the Airy constants are compared (the Fermi-gas value 0.08333323 of n010_flux.py, entered as a literal).

Part D (N^{0,1,0}/Z_2: k = 2, two D5-branes).  Brane invariants, parity, and the fixed locus of the Z_2.
"""
import itertools
import random
import sys
import time
from fractions import Fraction as Q

NPASS = NFAIL = 0


def note(text):
    """a statement of the argument that is not a computed check (not counted)"""
    print('NOTE  %s' % text, flush=True)


def claim(name, ok, detail=''):
    global NPASS, NFAIL
    ok = bool(ok)
    NPASS += ok
    NFAIL += not ok
    print('%s  %s %s' % ('PASS' if ok else 'FAIL', name, detail), flush=True)


# ------------------------------------------------------------------ integer linear algebra
def snf_diag(M):
    """nonzero invariant factors of an integer matrix (list of rows), by elementary row/column operations"""
    A = [list(r) for r in M]
    m, n = len(A), len(A[0]) if A else 0
    diag = []
    t = 0
    while t < min(m, n):
        piv = None
        for i in range(t, m):
            for j in range(t, n):
                if A[i][j] != 0 and (piv is None or abs(A[i][j]) < abs(A[piv[0]][piv[1]])):
                    piv = (i, j)
        if piv is None:
            break
        i, j = piv
        A[t], A[i] = A[i], A[t]
        for r in A:
            r[t], r[j] = r[j], r[t]
        done = False
        while not done:
            done = True
            for i in range(t + 1, m):           # clear column t
                if A[i][t]:
                    qt = A[i][t] // A[t][t]
                    A[i] = [x - qt * y for x, y in zip(A[i], A[t])]
                    if A[i][t]:
                        A[t], A[i] = A[i], A[t]
                        done = False
            for j in range(t + 1, n):           # clear row t
                if A[t][j]:
                    qt = A[t][j] // A[t][t]
                    for r in A:
                        r[j] -= qt * r[t]
                    if A[t][j]:
                        for r in A:
                            r[t], r[j] = r[j], r[t]
                        done = False
            if done:                            # divisibility: d_t must divide every remaining entry
                bad = [(i, j) for i in range(t + 1, m) for j in range(t + 1, n) if A[i][j] % A[t][t]]
                if bad:
                    i, j = bad[0]
                    A[t] = [x + y for x, y in zip(A[t], A[i])]
                    done = False
        diag.append(abs(A[t][t]))
        t += 1
    return diag


# ------------------------------------------------------------------ part A: topology
def part_a():
    print('--- part A: topology of T*CP2 and N^{0,1,0}')
    for (name, b, e) in [('T*CP2', 2, 3), ('T*CP1 (control)', 1, -2)]:
        # Y retracts on CP^b: H^{2j}(Y) = Z (j <= b); H^q_c(Y) = H_{4b-q}(Y); the only map H^q_c -> H^q that is not
        # zero between nonzero groups is q = 2b, multiplication by e (Thom class -> Euler class of T*CP^b).
        D = 4 * b
        HY = {q: (1 if q % 2 == 0 and q <= 2 * b else 0) for q in range(D + 1)}
        Hc = {q: (1 if (D - q) % 2 == 0 and D - q <= 2 * b else 0) for q in range(D + 1)}
        HX = {}
        for q in range(D):                      # H^q(X) from ... H^q_c -> H^q(Y) -> H^q(X) -> H^{q+1}_c -> H^{q+1}(Y)
            free = (HY[q] - (1 if (q == 2 * b and e != 0) else 0)) + \
                   (Hc[q + 1] - (1 if (q + 1 == 2 * b and e != 0) else 0))
            tors = abs(e) if q == 2 * b else 1
            HX[q] = (free, tors)
        if b == 2:
            claim('H^*(N010) = Z, 0, Z, 0, Z_3, Z, 0, Z (pair sequence, e = 3)',
                  [HX[q] for q in range(8)] == [(1, 1), (0, 1), (1, 1), (0, 1), (0, 3), (1, 1), (0, 1), (1, 1)],
                  str([HX[q] for q in range(8)]))
        else:
            claim('control: H^*(RP3) = Z, 0, Z_2, Z (pair sequence for T*CP1, e = -2)',
                  [HX[q] for q in range(4)] == [(1, 1), (0, 1), (0, 2), (1, 1)], str([HX[q] for q in range(4)]))
    # second route: N010 -> F(1,2;3) (the twistor space) is a circle bundle with Euler class e = c1(F)/2.
    # H^*(F) = Z[x1,x2,x3]/(e1,e2,e3); H^4(F) = Z<x1^2, x1x2> with x2^2 = -x1^2 - x1x2; Gysin: H^4(X) = coker(e: H^2 -> H^4).
    def coker_det(a, b, ring):
        if ring == 'flag':      # x1 -> a x1^2 + b x1x2 ; x2 -> a x1x2 + b x2^2 = -b x1^2 + (a - b) x1x2
            return abs(a * (a - b) + b * b)
        return abs(a * a)       # ring Z[w1,w2]/(w1^3, w2^2): w1 -> a w1^2 + b w1w2, w2 -> a w1w2
    c1F = (4, 2)                # c1(F) = sum over positive roots = 2(x1 - x3) = 4x1 + 2x2
    e = (c1F[0] // 2, c1F[1] // 2)
    claim('Gysin on N010 -> F(1,2;3) with e = c1(F)/2 = 2x1 + x2 gives H^4(N010) = Z_3 (second route), H^3 = 0',
          coker_det(*e, 'flag') == 3)
    claim('control: the ring Z[w1,w2]/(w1^3,w2^2) of CP2 x CP1 (used in hep-th/9907219 (B.3)) is not that of the '
          'flag manifold: x2^2 != 0 there, and every primitive e gives |coker| = a^2 - ab + b^2, never 0',
          all(coker_det(a, b, 'flag') > 0 for a in range(-4, 5) for b in range(-4, 5) if (a, b) != (0, 0)))
    # H^2(X) = Z u with u = H|X; H^4(X) = Z_3 generated by u^2 = H^2|X (H^4(Y) = Z H^2 -> coker(x3)); a diffeomorphism acts
    # on H^2 by s = +-1, hence on u^2 by s^2 = 1.  Linking form lk(a,b) = ab/e mod 1 (complex orientation); an
    # orientation-reversing self-equivalence would need lk(f a, f b) = -lk(a,b) with f = s^2 = id.
    lk = lambda a, b, e: Q(a * b, e) % 1
    claim('diffeomorphisms act trivially on H^4(N010) = Z_3 (u^2 -> (+-u)^2), so lk(fa,fb) = -lk(a,b) has no solution',
          all(lk(s * s * a, s * s * a, 3) != (-lk(a, a, 3)) % 1 for s in (1, -1) for a in (1, 2)))
    claim('-1 is not a square mod 3 (N010 is chiral: no orientation-reversing homotopy equivalence)',
          all((u * u) % 3 != 2 for u in range(3)))
    claim('control: -1 is a square mod 2 and RP3 = L(2,1) is amphichiral (1^2 = -1 mod 2)', (1 * 1) % 2 == (-1) % 2)
    # [S^3 fibre] generates H_3(X) = Z_3: H_4(Y, dY) = Z[cotangent fibre], H_4(Y) = Z[CP2] maps to 3[fibre]
    # (CP2 . fibre = 1, CP2 . CP2 = 3), and the boundary of the fibre class generates the cokernel.
    note('the S^3 fibre of S(T*CP2) bounds a cotangent fibre F with F.CP2 = 1, and H_4(Y) -> H_4(Y,dY) is CP2 -> 3F, '
         'so the fibre generates H_3(N010) = Z_3')
    # shifted set and classes
    lam = Q(3)
    X = [Q(p, 6) for p in range(-17, 18) if (3 * Q(p, 6) - lam / 2).denominator == 1]
    cls = lambda x: int(3 * x - lam / 2) % 3
    half_gg = lambda x: Q(3) * x * x / 2
    claim('allowed x = 1/6 + Z/3; the step 1/3 changes the boundary class by one unit',
          X == [Q(p, 6) for p in range(-17, 18) if p % 2] and
          all((cls(x + Q(1, 3)) - cls(x)) % 3 == 1 for x in X))
    claim('x -> x + 1 keeps the class and shifts (1/2) g.g by the integer 3x + 3/2 (another bulk lift, N relabelled)',
          all(cls(x + 1) == cls(x) and half_gg(x + 1) - half_gg(x) == 3 * x + Q(3, 2) and
              (3 * x + Q(3, 2)).denominator == 1 for x in X))
    claim('parity x -> -x preserves the shifted set and sends the class a -> -a; only a = 0 (x = 1/2 mod 1) is fixed',
          all(-x in X or abs(x) > 2 for x in X) and all(cls(-x) == (-cls(x)) % 3 for x in X) and
          {cls(x) for x in X if cls(-x) == cls(x)} == {0} and all(cls(x) == 0 for x in X if (x - Q(1, 2)) % 1 == 0))
    q = {}
    for x in X:
        q.setdefault(cls(x), set()).add(half_gg(x) % 1)
    claim('q(a) = (1/2) g.g mod 1 depends on the class only: q(0) = 3/8, q(1) = q(2) = 1/24 (parity even)',
          q == {0: {Q(3, 8)}, 1: {Q(1, 24)}, 2: {Q(1, 24)}}, str(q))
    lift = {a: [x for x in X if cls(x) == a][0] for a in range(3)}
    qa = {a: half_gg(lift[a]) % 1 for a in range(3)}
    pol = all((qa[(a + b) % 3] - qa[a] - qa[b] + qa[0] - lk(a, b, 3)) % 1 == 0 for a in range(3) for b in range(3))
    claim('q is a quadratic refinement of the linking form: q(a+b) - q(a) - q(b) + q(0) = ab/3 mod 1', pol)
    claim('control: the opposite linking form -ab/3 is not the polarization of q',
          not all((qa[(a + b) % 3] - qa[a] - qa[b] + qa[0] + lk(a, b, 3)) % 1 == 0 for a in range(3) for b in range(3)))
    Bx = {a: Q(1, 8) - qa[a] for a in range(3)}
    claim('B mod 1 by class (B = 1/8 - (1/2) g.g): trivial -1/4 = 3/4, non-trivial 1/12 (both)',
          {a: Bx[a] % 1 for a in range(3)} == {0: Q(3, 4), 1: Q(1, 12), 2: Q(1, 12)})


# ------------------------------------------------------------------ part B: Hanany-Witten moves on the circle
def make_content(k, nD):
    ch = {'A': (1, 0), 'B': (1, k), 'D': (0, 1)}
    branes = ['A', 'B'] + ['D'] * nD
    orders = sorted({('A',) + p for p in itertools.permutations(branes[1:])})
    return ch, orders


def pairing(ch, a, b):
    return abs(ch[a][0] * ch[b][1] - ch[a][1] * ch[b][0])


def canon(br, n):
    i = br.index('A')
    return tuple(br[i:] + br[:i]), tuple(n[i:] + n[:i])


def move(ch, br, n, i):
    m = len(br)
    j = (i + 1) % m
    br2, n2 = list(br), list(n)
    n2[i] = n[i - 1] + n[j] - n[i] + pairing(ch, br[i], br[j])
    br2[i], br2[j] = br[j], br[i]
    return canon(br2, n2)


def parity(br, n):
    """reverse the cyclic order: brane i keeps its interval on the other side"""
    m = len(br)
    rb = [br[0]] + [br[m - j] for j in range(1, m)]
    rn = [n[(m - 1 - j) % m] for j in range(m)]   # interval after rb[j] = interval before br[m-j]
    return canon(rb, rn)


def invariant_system(ch, orders):
    """rows: for each ordering and move, the condition L_new(move(n)) - L_old(n) = 0 identically in n.
    unknowns: per ordering, (c_1..c_m, c_0)."""
    m = len(orders[0])
    idx = {o: t for t, o in enumerate(orders)}
    nunk = len(orders) * (m + 1)
    rows = []
    for o in orders:
        for i in range(m):
            # move is affine in n: evaluate at the origin and at unit vectors
            pts = [[0] * m] + [[1 if s == t else 0 for s in range(m)] for t in range(m)]
            imgs = [move(ch, list(o), p, i) for p in pts]
            o2 = imgs[0][0]
            for r in range(m + 1):              # coefficient of n_r (r < m) and constant (r = m)
                row = [0] * nunk
                if r == m:
                    base = imgs[0][1]
                    for s in range(m):
                        row[idx[o2] * (m + 1) + s] += base[s]
                    row[idx[o2] * (m + 1) + m] += 1
                    row[idx[o] * (m + 1) + m] -= 1
                else:
                    lin = [imgs[r + 1][1][s] - imgs[0][1][s] for s in range(m)]
                    for s in range(m):
                        row[idx[o2] * (m + 1) + s] += lin[s]
                    row[idx[o] * (m + 1) + r] -= 1
                rows.append(row)
    return rows


def part_b():
    print('--- part B: Hanany-Witten invariants on the circle')
    # the move rule reproduces ABJ: A |N+M| B |N| -> U(N)_k x U(N+k-M)_{-k}
    ok = True
    for k in range(1, 6):
        ch, _ = make_content(k, 0)
        for N in range(3, 7):
            for M in range(0, k + 1):
                br, n = move(ch, ['A', 'B'], [N + M, N], 0)
                ok &= (br, n) == (('A', 'B'), (N, N + k - M))
    claim('move rule: crossing A and B gives U(N+M)_k x U(N)_{-k} -> U(N)_k x U(N+k-M)_{-k} (ABJ), k <= 5', ok)
    okP = all(parity(*standard(r1, r2, N1, N2)) == standard(r2, r1, N2, N1)
              for r1 in range(3) for r2 in range(3) for N1 in range(4) for N2 in range(4))
    claim('reversing the circle maps T(k,r1,r2)_{N1,N2} to T(k,r2,r1)_{N2,N1} (field-theory parity)', okP)
    ch, _ = make_content(1, 1)
    claim('move rule: a D5 crossing the NS5 or the (1,k) 5-brane creates one D3-brane (|<D,A>| = |<D,B>| = 1)',
          pairing(ch, 'D', 'A') == 1 and pairing(ch, 'D', 'B') == 1)
    # group of affine invariants for (k, nD)
    res = {}
    for k in range(1, 7):
        for nD in (0, 1, 2):
            ch, orders = make_content(k, nD)
            M = invariant_system(ch, orders)
            d = snf_diag(M)
            nunk = len(M[0])
            free = nunk - len(d)
            tors = [x for x in d if x > 1]
            res[(k, nD)] = (free, tors)
    claim('ABJ (no D5): affine invariants = Z (constant) + Z_k, k = 1..6',
          all(res[(k, 0)] == (1, [k] if k > 1 else []) for k in range(1, 7)), str({k: res[(k, 0)] for k in range(1, 7)}))
    claim('one D5: affine invariants = Z (constant) + Z_{2k+1}, k = 1..6 (|H^4(N010)| = 3 at k = 1)',
          all(res[(k, 1)] == (1, [2 * k + 1]) for k in range(1, 7)), str({k: res[(k, 1)] for k in range(1, 7)}))
    claim('two D5: affine invariants = Z + Z_{2k+2} (k = 2 is N010/Z_2)',
          all(res[(k, 2)] == (1, [2 * k + 2]) for k in range(1, 7)), str({k: res[(k, 2)] for k in range(1, 7)}))
    rk = {}
    for k in range(1, 5):
        ch, orders = make_content(k, k)
        M = invariant_system(ch, orders)
        d = snf_diag(M)
        rk[k] = (len(M[0]) - len(d), [x for x in d if x > 1])
    claim('r = k (N010/Z_k): affine invariants = Z + Z_{3k}, reducing to Z_3 for the unquotiented N010 (k = 1)',
          all(rk[k] == (1, [3 * k]) for k in range(1, 5)), str(rk))
    return res


def L1(o, n, k):
    """the explicit invariant for one D5, valued in Z_{2k+1}"""
    a, d, b = n
    if o == ('A', 'D', 'B'):
        return (-a - d + 2 * b + 1) % (2 * k + 1)
    if o == ('A', 'B', 'D'):
        return (-2 * a + d + b) % (2 * k + 1)
    raise ValueError(o)


def reading(o, n):
    """standard gauge-theory reading (no D3-brane ends on a D5): (r1, r2, N1, N2) or None"""
    br = list(o)
    m = len(br)
    for i, b in enumerate(br):
        if b == 'D' and n[i - 1] != n[i]:
            return None
    iB = br.index('B')
    r1 = sum(1 for i in range(1, iB) if br[i] == 'D')
    r2 = sum(1 for i in range(iB + 1, m) if br[i] == 'D')
    return (r1, r2, n[0], n[iB])


def standard(r1, r2, N1, N2):
    br = ['A'] + ['D'] * r1 + ['B'] + ['D'] * r2
    n = [N1] * (r1 + 1) + [N2] * (r2 + 1)
    return tuple(br), tuple(n)


def part_c():
    print('--- part C: the one-flavour map')
    rng = random.Random(20261216)
    for k in range(1, 7):
        ch, orders = make_content(k, 1)
        p = 2 * k + 1
        ok_inv = ok_par = ok_comm = True
        bad = True
        for _ in range(400):
            o = rng.choice(orders)
            n = tuple(rng.randint(0, 40) for _ in range(3))
            Lv = L1(o, n, k)
            for i in range(3):
                o2, n2 = move(ch, list(o), list(n), i)
                ok_inv &= L1(o2, n2, k) == Lv
                Po, Pn = parity(o, n)
                Po2, Pn2 = parity(o2, n2)
                ok_comm &= any(move(ch, list(Po), list(Pn), j) == (Po2, Pn2) for j in range(3))
            Po, Pn = parity(o, n)
            ok_par &= L1(Po, Pn, k) == (1 - Lv) % p
        claim('k = %d: L is invariant under every move (400 random configurations, all three moves)' % k, ok_inv)
        claim('k = %d: parity commutes with the moves and acts as L -> 1 - L' % k, ok_comm and ok_par)
        # control: L' = L + (coefficient of b changed) is not invariant
        Lbad = lambda o, n: (L1(o, n, k) + (n[2] if o == ('A', 'D', 'B') else 0)) % p
        okc = False
        for _ in range(50):
            o = rng.choice(orders)
            n = tuple(rng.randint(0, 40) for _ in range(3))
            for i in range(3):
                o2, n2 = move(ch, list(o), list(n), i)
                okc |= Lbad(o2, n2) != Lbad(o, n)
        claim('k = %d: control: changing one coefficient of L breaks invariance' % k, okc)
        # equal ranks
        L110 = {L1(*standard(1, 0, N, N), k) for N in range(0, 30)}
        L101 = {L1(*standard(0, 1, N, N), k) for N in range(0, 30)}
        claim('k = %d: L(T(k,1,0)_{N,N}) = 1, L(T(k,0,1)_{N,N}) = 0 for all N: not related by any sequence of moves'
              % k, L110 == {1} and L101 == {0})
        # class map c = alpha L + beta, parity covariant
        sols = [(al, be) for al in range(p) for be in range(p)
                if all((al * L1(*parity(o, n), k) + be) % p == (-(al * L1(o, n, k) + be)) % p
                       for o in orders for n in [(rng.randint(0, 30), rng.randint(0, 30), rng.randint(0, 30))
                                                 for _ in range(10)])]
        claim('k = %d: parity covariance c(Px) = -c(x) of c = alpha L + beta forces beta = alpha k' % k,
              sorted(sols) == sorted((al, (al * k) % p) for al in range(p)))
        cl = lambda r1, r2, N1, N2, al: (al * (L1(*standard(r1, r2, N1, N2), k) + k)) % p
        ok = all(cl(1, 0, N, N, al) == (al * (k + 1)) % p != 0 and cl(0, 1, N, N, al) == (al * k) % p != 0 and
                 (cl(1, 0, N, N, al) + cl(0, 1, N, N, al)) % p == 0 for al in range(1, p) for N in range(0, 20))
        claim('k = %d: for alpha != 0 the equal-rank theories (k,1,0), (k,0,1) carry the non-trivial classes '
              'alpha(k+1), alpha k = -alpha(k+1)' % k, ok)
        triv = sorted({(r1, r2, N1 - N2) for (r1, r2) in ((1, 0), (0, 1)) for N1 in range(10) for N2 in range(10)
                       if cl(r1, r2, N1, N2, 1) == 0 and abs(N1 - N2) <= p})
        if k == 1:
            claim('k = 1: the trivial class is carried by T(1,1,0) with N1 - N2 = 1 mod 3 and T(1,0,1) with '
                  'N1 - N2 = -1 mod 3 (a parity pair: T(1,1,0)_{N+1,N} <-> T(1,0,1)_{N,N+1})',
                  triv == [(0, 1, -1), (0, 1, 2), (1, 0, -2), (1, 0, 1)], str(triv))
    # ABJ control: invariant M mod k, parity M -> -M; parity covariance alone leaves beta in {0, k/2} for even k
    for k in range(2, 7):
        sols = [be for be in range(k) if all((-(M + be)) % k == (-M + be) % k for M in range(k))]
        exp = [0] if k % 2 else [0, k // 2]
        claim('ABJ control k = %d: parity alone fixes the zero of Z_k only for odd k (fixed: %s)' % (k, exp),
              sols == exp)
    # sum of coefficients: a full D3-brane (one in every interval) carries no class
    claim('one D5: a D3-brane around the whole circle leaves L unchanged (the mobile M2-brane), k = 1..6',
          all(L1(o, tuple(x + 1 for x in n), k) == L1(o, n, k) for k in range(1, 7)
              for o in (('A', 'D', 'B'), ('A', 'B', 'D')) for n in [(3, 5, 7), (2, 2, 9)]))
    note('k = 1: in each ordering the three segment coefficients of L agree mod 3 (-1,-1,2 and -2,1,1), as they '
         'must if every fractional segment is an M5-brane on the S^3 fibre (one generator, up to orientation)')


def part_airy():
    print('--- the Airy constant, compared after the assignment')
    B_fermi = Q(8333323, 10 ** 8)        # n010_flux.py part B: Aitken value at N = 22, error ~ 1e-7 (input)
    tol = Q(1, 10 ** 6)
    Bclass = {'non-trivial (derived)': Q(1, 12), 'trivial (control)': Q(-1, 4)}
    d = {nm: min(abs((B_fermi - b) % 1), 1 - abs((B_fermi - b) % 1)) for nm, b in Bclass.items()}
    claim('derived class (x = +-1/6 mod 1) predicts B = 1/12 mod 1: Fermi gas 0.08333323 agrees to < 1e-6',
          d['non-trivial (derived)'] < tol, '(distance %.1e)' % float(d['non-trivial (derived)']))
    claim('control: the trivial class (x = 1/2 mod 1, B = -1/4) disagrees with the Fermi gas',
          d['trivial (control)'] > Q(1, 10), '(distance %.3f)' % float(d['trivial (control)']))


def part_d(res):
    print('--- part D: N^{0,1,0}/Z_2, k = 2, two D5-branes')
    k = 2
    ch, orders = make_content(k, 2)
    m = 2 * k + 2
    # build an explicit generator of the torsion invariant: solve the system mod m by brute force over a small
    # parametrization: L = sum c_r n_r + c_0 per ordering, c in Z_m; search with the constraint rows
    rows = invariant_system(ch, orders)
    nunk = len(rows[0])
    # Gaussian elimination is not available mod 6; enumerate solutions with c_0 of ('A','B','D','D') = 0 by CRT of
    # solutions mod 2 and mod 3 (prime fields)
    def null_mod(p):
        A = [[x % p for x in r] for r in rows]
        piv_cols, r = [], 0
        for c in range(nunk):
            pr = next((i for i in range(r, len(A)) if A[i][c]), None)
            if pr is None:
                continue
            A[r], A[pr] = A[pr], A[r]
            inv = pow(A[r][c], p - 2, p)
            A[r] = [(x * inv) % p for x in A[r]]
            for i in range(len(A)):
                if i != r and A[i][c]:
                    f = A[i][c]
                    A[i] = [(x - f * y) % p for x, y in zip(A[i], A[r])]
            piv_cols.append(c)
            r += 1
        free = [c for c in range(nunk) if c not in piv_cols]
        basis = []
        for f in free:
            v = [0] * nunk
            v[f] = 1
            for i, c in enumerate(piv_cols):
                v[c] = (-A[i][f]) % p
            basis.append(v)
        return basis
    b2, b3 = null_mod(2), null_mod(3)
    claim('two D5, k = 2: the invariants mod 2 and mod 3 are each one constant plus one non-constant direction',
          len(b2) == 2 and len(b3) == 2, '(dims %d, %d)' % (len(b2), len(b3)))
    idx = {o: t for t, o in enumerate(orders)}
    mm = len(orders[0])
    def ev(v, o, n, p):
        base = idx[o] * (mm + 1)
        return (sum(v[base + s] * n[s] for s in range(mm)) + v[base + mm]) % p
    const = lambda v: len({v[idx[o] * (mm + 1) + mm] for o in orders}) == 1 and \
        all(v[idx[o] * (mm + 1) + s] == 0 for o in orders for s in range(mm))
    g2 = next(v for v in b2 if not const(v))
    g3 = next(v for v in b3 if not const(v))
    th = {(r1, r2): (ev(g2, *standard(r1, r2, 5, 5), 2), ev(g3, *standard(r1, r2, 5, 5), 3))
          for (r1, r2) in ((2, 0), (1, 1), (0, 2))}
    # differences are what is meaningful (the constants are arbitrary)
    d2 = {key: (v[0] - th[(1, 1)][0]) % 2 for key, v in th.items()}
    d3 = {key: (v[1] - th[(1, 1)][1]) % 3 for key, v in th.items()}
    claim('(2,2,0), (2,1,1), (2,0,2) at equal ranks are pairwise inequivalent: they differ in the Z_3 part',
          len({d3[key] for key in d3}) == 3, 'mod 2: %s, mod 3: %s' % (d2, d3))
    claim('the Z_2 part separates (2,1,1) from the pair (2,2,0), (2,0,2), which share it',
          d2[(2, 0)] == d2[(0, 2)] != d2[(1, 1)])
    rng = random.Random(7)
    okp = True
    for _ in range(300):
        o = rng.choice(orders)
        n = tuple(rng.randint(0, 30) for _ in range(4))
        for i in range(4):
            o2, n2 = move(ch, list(o), list(n), i)
            okp &= any(move(ch, list(parity(o, n)[0]), list(parity(o, n)[1]), j) == parity(o2, n2) for j in range(4))
    claim('two D5: parity commutes with the moves', okp)
    # parity on the Z_3 part: L3(Px) = s - L3(x) for a constant s; check and find s
    svals = set()
    for _ in range(200):
        o = rng.choice(orders)
        n = tuple(rng.randint(0, 30) for _ in range(4))
        svals.add((ev(g3, *parity(o, n), 3) + ev(g3, o, n, 3)) % 3)
    claim('two D5: parity acts on the Z_3 invariant as L3 -> s - L3 with one constant s', len(svals) == 1, str(svals))
    s = svals.pop()
    c3 = {key: (ev(g3, *standard(*key, 5, 5), 3) - s * 2) % 3 for key in th}   # c = L3 - s/2, s/2 = 2s mod 3
    claim('Z_3 part, parity-covariant zero: (2,1,1) is the parity-fixed class, (2,2,0), (2,0,2) the pair',
          c3[(1, 1)] == 0 and c3[(2, 0)] != 0 and (c3[(2, 0)] + c3[(0, 2)]) % 3 == 0, str(c3))
    # parity on Z_2: every class is fixed; the zero is not fixed by parity
    t2 = set()
    for _ in range(200):
        o = rng.choice(orders)
        n = tuple(rng.randint(0, 30) for _ in range(4))
        t2.add((ev(g2, *parity(o, n), 2) - ev(g2, o, n, 2)) % 2)
    claim('two D5: parity acts trivially on the Z_2 invariant (both Z_2 values are parity fixed)', t2 == {0})
    # the Z_2 of the HK quotient: C(N010)/Z_2 = (H x H x H)///U(1)_{(1,-1,1)} / {q_D -> -q_D}; the fixed points
    # modulo the U(1) are q_D = 0 or q_A = q_B = 0 (g = -1); on the zero level of the moment map the second is the
    # tip, the first is H^2///U(1) = C^2/Z_2, whose link is RP3.  Check: a charge +-1 quaternion has moment map zero
    # only at the origin, and two quaternions of charges (1,-1) have a zero level of real dimension 8 - 3 = 5
    # the quotient: charges of the hyperkaehler quotient = integer kernel of the map Z^n -> Z^2 of charge vectors
    def kernel(vecs, box=3):
        return [c for c in itertools.product(range(-box, box + 1), repeat=len(vecs))
                if any(c) and sum(ci * v[0] for ci, v in zip(c, vecs)) == 0 and
                sum(ci * v[1] for ci, v in zip(c, vecs)) == 0]
    K1 = kernel([(1, 0), (1, 1), (0, 1)])
    K2 = kernel([(1, 0), (1, 2), (0, 1), (0, 1)])
    claim('N010: the cone is H^3///U(1) with charges (1,-1,1) (every kernel vector is a multiple)',
          (1, -1, 1) in K1 and all(c[0] == -c[1] == c[2] for c in K1))
    in_span = lambda c: c in K2
    claim('two D5, k = 2: kernel generated by Q1 = (0,0,1,-1) and Q2 = (1,-1,2,0); after the Q1 quotient '
          '(H x H)///U(1) = C^2/Z_2, Q2 acts with charges (1,-1,2): the cone of N010 divided by -1 on q_D',
          in_span((0, 0, 1, -1)) and in_span((1, -1, 2, 0)) and
          all(any((c[0], c[1], c[2] + c[3]) == (s * a, -s * a, 2 * s * a) for s in (1, -1) for a in range(0, 4))
              for c in K2))
    note('the Z_2 acts trivially on H^4(N010) = Z_3 (every diffeomorphism does), so by transfer the 3-primary part of '
         'H^4(N010/Z_2) is Z_3, matching the Z_3 of the brane invariants; parity acts on it by -1')
    note('fixed points of q_D -> -q_D modulo U(1): q_D = 0 (g = 1) or q_A = q_B = 0 (g = -1, only the tip on the zero '
         'level); {q_D = 0} is (H x H)///U(1) = C^2/Z_2, link RP3: an A_1 singularity along RP3, so no smooth filling')


if __name__ == '__main__':
    t0 = time.time()
    part_a()
    res = part_b()
    part_c()
    part_airy()
    part_d(res)
    print('%d passed, %d failed (%.1f s)' % (NPASS, NFAIL, time.time() - t0))
    sys.exit(1 if NFAIL else 0)
