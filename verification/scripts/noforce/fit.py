"""fit.py -- the coupling-to-structure matrix of L_(1,6,0) and L_(0,8,0) on the smeared M2 _|_ M2 background.

Reads the VAL lines of points.py, evaluates the 51 structures (structures.m2m2_structures) exactly at the same jet
points, and solves, for every monomial of g160 and g080 and every prime, values = structures . c (unique and
consistent: more points than structures, rank checked).  Rationals by CRT and rational reconstruction from the
first three primes, checked at the fourth.  G^8 is fitted on the 15 structures without second derivatives (it
contains no derivative of G); consistency on all its points is the check that nothing else is needed.

Output (--out): one line per monomial:  class  index  c_1 ... c_51  (rationals; zero where absent).
Run: python3 -E -s -B scripts/noforce/fit.py LOGS... --out coupling_structures.txt   (written to runs/R8/)
"""
import argparse, sys
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import structures as S                                   # noqa: E402
from points import jets                                  # noqa: E402
from pointwise import _ai                                # noqa: E402


def solve_mod(rows, rhs_list, p):
    """rows: npts x ns; rhs_list: list of npts-vectors.  Returns (rank, solutions or None if inconsistent)."""
    ns = len(rows[0])
    aug = [list(r) + [b[k] for b in rhs_list] for k, r in enumerate(rows)]
    aug = [[x % p for x in r] for r in aug]
    nr, nc = len(aug), len(aug[0])
    piv = []
    r = 0
    for c in range(ns):
        pr = next((i for i in range(r, nr) if aug[i][c]), None)
        if pr is None:
            continue
        aug[r], aug[pr] = aug[pr], aug[r]
        inv = pow(aug[r][c], p - 2, p)
        aug[r] = [x * inv % p for x in aug[r]]
        for i in range(nr):
            if i != r and aug[i][c]:
                f = aug[i][c]
                aug[i] = [(x - f * y) % p for x, y in zip(aug[i], aug[r])]
        piv.append(c)
        r += 1
    sols = []
    for j in range(len(rhs_list)):
        if any(aug[i][ns + j] for i in range(r, nr)):
            sols.append(None)
            continue
        x = [0] * ns
        for i, c in enumerate(piv):
            x[c] = aug[i][ns + j]
        sols.append(x)
    return r, sols


def ratrec(a, m):
    """Rational reconstruction of a mod m with |num|, den <= sqrt(m/2)."""
    import math
    bound = math.isqrt(m // 2)
    r0, r1, s0, s1 = m, a % m, 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1, s0, s1 = r1, r0 - q * r1, s1, s0 - q * s1
    if s1 == 0 or abs(s1) > bound or math.gcd(abs(s1), m) != 1 or (r1 - s1 * a) % m:
        return None
    return Q(r1, s1) if s1 > 0 else Q(-r1, -s1)


def crt(res, mods):
    x, m = 0, 1
    for a, p in zip(res, mods):
        t = ((a - x) * pow(m, -1, p)) % p
        x, m = x + m * t, m * p
    return x % m, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    data = {}
    for f in a.logs:
        for ln in open(f):
            if ln.startswith('VAL'):
                t = ln.split()
                data.setdefault(t[1], {}).setdefault(int(t[3]), {})[int(t[2])] = list(map(int, t[4:]))
    structs = S.m2m2_structures()
    nohess = [k for k, m in enumerate(structs) if not any(c in 'AB' for at in m for c in S.atom_letters(at))]
    assert len(nohess) == 15
    out = {}
    for cls in ('g160', 'g080'):
        cols = list(range(len(structs))) if cls == 'g160' else nohess
        primes = sorted(data[cls], reverse=True)
        pts = sorted(set.intersection(*[set(data[cls][p]) for p in primes]))
        exact = {}
        for pt in pts:
            u, v, A, B = jets(pt)
            J = {'u': u, 'v': v, 'A': A, 'B': B}
            cache = {}
            exact[pt] = [S.eval_mono(structs[k], J, cache) for k in cols]
        nmono = len(data[cls][primes[0]][pts[0]])
        res = {}
        for p in primes:
            rows = [[x.numerator * pow(x.denominator, p - 2, p) % p for x in exact[pt]] for pt in pts]
            rhs = [[data[cls][p][pt][j] for pt in pts] for j in range(nmono)]
            rk, sols = solve_mod(rows, rhs, p)
            bad = sum(s is None for s in sols)
            print(f'{cls} p={p}: {len(pts)} points, {len(cols)} structures, rank {rk}, inconsistent monomials {bad}')
            assert rk == len(cols) and bad == 0
            res[p] = sols
        rec_primes, chk = primes[:3], primes[3]
        nfail = 0
        mat = []
        for j in range(nmono):
            row = [Q(0)] * len(structs)
            for i, k in enumerate(cols):
                x, m = crt([res[p][j][i] for p in rec_primes], rec_primes)
                q = ratrec(x, m)
                if q is None or (q.numerator - q.denominator * res[chk][j][i]) % chk:
                    nfail += 1
                    q = None
                row[k] = q
            mat.append(row)
        print(f'{cls}: rational reconstruction from {rec_primes}, checked at {chk}: failures {nfail}')
        assert nfail == 0
        # control: a perturbed residue (on zero and on nonzero entries) must fail the check
        ctrl = True
        for j in range(nmono):
            for i in range(len(cols)):
                if j % 7 or i % 3:
                    continue
                x, m = crt([(res[p][j][i] + (1 if p == rec_primes[0] else 0)) for p in rec_primes], rec_primes)
                q = ratrec(x, m)
                if q is not None and (q.numerator - q.denominator * res[chk][j][i]) % chk == 0:
                    ctrl = False
        print(f'{cls}: control (one residue changed) fails the check: {ctrl}')
        out[cls] = mat
    if a.out:
        lines = ['# coupling -> structure matrix on smeared M2 _|_ M2 (scripts/noforce/fit.py); columns: structures51.txt',
                 '# class index c_1 ... c_51']
        for cls in ('g160', 'g080'):
            for j, row in enumerate(out[cls]):
                lines.append(' '.join([cls, str(j + 1)] + [str(x) for x in row]))
        out_path = _ai().output_path('R8', Path(a.out).name)
        out_path.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
