"""integrated.py -- rank of the integrated no-force conditions on smeared M2 _|_ M2 against the pointwise quotient.

Inputs: INT lines of integrate.jl (integrals over R^6 of the 51 structures, 50 digits, per configuration),
data/R8/coupling_structures.txt (fit.py), the divergences K_div (quotient.py, recomputed exactly mod two primes
and reconstructed as rationals).

Interaction functional of a configuration c:  l_c = I(c) - sum over its centres of I(single centre, same charge).
The weak condition (energy independent of positions at fixed charges) is l_c(rho) = 0 for all c (the separated limit
is the sum of self-energies); the strong one (E = Z) adds the single-centre rows I(single).

Reports, with singular values at 50 digits (rank from the gap, both sides printed):
  - controls: l_c . k for every k in K_div and the hand divergence D_i(H1^-8 H2^-1 u_i (u.u)^3) (must vanish);
  - rank of {l_c} on S_V (image of the 319 couplings), on the image of G^8 alone, on all 51 structures;
  - failing control: a coupling vector in the pointwise kernel has vanishing l_c; one G^8 monomial changed does not.
Run: python3 -E -s -B scripts/noforce/integrated.py [LOGS...]   (default: data/R8/integrals.txt, checksum verified;
     --merge writes its output file under runs/R8/)
"""
import argparse, functools, sys
from fractions import Fraction as Q
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import structures as S                                   # noqa: E402
import quotient                                          # noqa: E402
from fit import ratrec                                   # noqa: E402
from pointwise import load_matrix, _ai                   # noqa: E402

mp.mp.dps = 50
PRIMES = (2147483647, 2147483629)


@functools.lru_cache(maxsize=None)
def kdiv_rational(npts=400):
    """K_div in reduced row echelon form, rational, identical at two primes and seeds."""
    rr = []
    for p, seed in zip(PRIMES, (7, 13)):
        S.P = quotient.P = p
        K = quotient.kdiv(S.m2m2_structures(), S.vectors(7, 'uv', 'AB'), npts, seed)['kdiv']
        rr.append([[ratrec(x, p) for x in row] for row in K])
    S.P = quotient.P = PRIMES[0]
    assert rr[0] == rr[1] and all(x is not None for row in rr[0] for x in row), 'K_div not reproduced'
    return rr[0]


def read_ints(paths):
    """INT lines (integrate.jl logs or the merged file) and CONFIG lines (merged file)."""
    I, conf, acc = {}, {}, {}
    for f in paths:
        if Path(f).resolve() == DATA.resolve():
            _ai().frozen(DATA, DATA_SHA256)
        for ln in open(f):
            t = ln.split()
            if ln.startswith('INT'):
                I[t[1]] = [mp.mpf(x) for x in t[2:]]
            elif ln.startswith('CONFIG'):
                conf[t[1]] = t[2:]
            elif ln.startswith('CONF '):
                acc[t[1]] = float(t[3].split('=')[1])
    return I, conf, acc


def merge(logs, confs, out):
    """Write the merged data product: CONFIG, ACC (h vs h/2 difference) and INT lines."""
    I, _, acc = read_ints(logs)
    conf = {}
    for f in confs:
        for ln in open(f):
            t = ln.split()
            if t:
                conf[t[0]] = t[1:]
    lines = ['# integrals over R^6 of the 51 structures (structures51.txt) on axial multi-centre configurations',
             '# (scripts/noforce/integrate.jl, BigFloat 192 bit, step h/2 = 1/32; ACC = max rel. change from h = 1/16)',
             '# CONFIG label f:z:q ... ;  ACC label value ;  INT label I_1 ... I_51']
    for lab in sorted(I):
        lines.append('CONFIG ' + lab + ' ' + ' '.join(conf[lab]))
        lines.append(f'ACC {lab} {acc.get(lab, float("nan")):.3e}')
        lines.append('INT ' + lab + ' ' + ' '.join(mp.nstr(x, 50, min_fixed=1, max_fixed=0) for x in I[lab]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text('\n'.join(lines) + '\n')


def centres_of(label, conf_lines):
    return conf_lines[label]


def row_reduce_rational(rows):
    """Independent subset (as rationals) spanning the rows."""
    basis, piv = [], []
    for r in rows:
        v = list(r)
        for b, pc in zip(basis, piv):
            if v[pc]:
                f = v[pc]
                v = [x - f * y for x, y in zip(v, b)]
        nz = next((k for k, x in enumerate(v) if x), None)
        if nz is None:
            continue
        f = v[nz]
        v = [x / f for x in v]
        for i, b in enumerate(basis):
            if b[nz]:
                g = b[nz]
                basis[i] = [x - g * y for x, y in zip(b, v)]
        basis.append(v)
        piv.append(nz)
    return basis


def svals(rows, cols):
    """Singular values of rows . cols^T, rows and columns normalized to unit length
    (rows: mp vectors over the 51 structures; cols: rational vectors over the 51 structures)."""
    A = mp.matrix(len(rows), len(cols))
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            A[i, j] = mp.fsum(r[k] * mp.mpf(c[k].numerator) / c[k].denominator for k in range(51) if c[k])
    for j in range(A.cols):
        n = mp.sqrt(mp.fsum(A[i, j] ** 2 for i in range(A.rows)))
        for i in range(A.rows):
            A[i, j] = A[i, j] / n if n else mp.mpf(0)
    for i in range(A.rows):
        n = mp.sqrt(mp.fsum(A[i, j] ** 2 for j in range(A.cols)))
        for j in range(A.cols):
            A[i, j] = A[i, j] / n if n else mp.mpf(0)
    s = mp.svd_r(A, compute_uv=False)
    return sorted([s[i] for i in range(min(A.rows, A.cols))], reverse=True)


NOISE = mp.mpf(10) ** -25        # quadrature errors are below 1e-27 (ACC lines); exact divergences give ~1e-28


def report(name, s, expect=None):
    """Rank at the largest gap of the singular values, accepted only if the dropped side is below NOISE."""
    rank = len(s)
    if len(s) > 1:
        i = max(range(len(s) - 1), key=lambda k: s[k] / s[k + 1] if s[k + 1] > 0 else mp.inf)
        if s[i + 1] < NOISE:
            rank = i + 1
    kept = s[rank - 1]
    dropped = s[rank] if rank < len(s) else mp.mpf(0)
    print(f'{name}: rank {rank} of {len(s)}; smallest kept {mp.nstr(kept, 5)}, largest dropped {mp.nstr(dropped, 5)}'
          + (f'  (expected {expect})' if expect is not None else ''))
    return rank


DATA = HERE.parents[1] / 'data/R8/integrals.txt'
DATA_SHA256 = 'ef2880e5a0366dc9187e26353f79d547afe7d678c21a90906e1fac56517ec2eb'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='*', default=[str(DATA)])
    ap.add_argument('--merge', nargs=2, metavar=('CONFGLOB', 'OUT'), default=None,
                    help='merge integrate.jl logs (files) with their config files into OUT')
    a = ap.parse_args()
    if a.merge:
        import glob
        merge(a.files, sorted(glob.glob(a.merge[0])), _ai().output_path('R8', Path(a.merge[1]).name))
        return
    res = analyse(a.files)
    return res


def analyse(files):
    I, conf, acc = read_ints(files)
    if acc:
        print(f'quadrature: worst change between h = 1/16 and 1/32 over the configurations {max(acc.values()):.2e}')
    single = {}
    for lab, cs in conf.items():
        if len(cs) == 1 and lab in I:
            f, z, q = cs[0].split(':')
            single[(f, q)] = I[lab]
    inter = {}
    for lab, cs in conf.items():
        if len(cs) < 2 or lab not in I:
            continue
        v = list(I[lab])
        for c in cs:
            f, z, q = c.split(':')
            sv = single[(f, q)]
            v = [x - y for x, y in zip(v, sv)]
        inter[lab] = v
    print(f'{len(I)} configurations, {len(single)} single centres, {len(inter)} interaction rows')
    K = kdiv_rational()
    print(f'K_div: {len(K)} rational divergences, identical at primes {PRIMES}')
    st = S.m2m2_structures()
    names = [S.name(m) for m in st]
    hand = [Q(0)] * 51
    hand[names.index('uu.uu.uu.uu')] = Q(-8)
    hand[names.index('uu.uu.uAu')] = Q(6)
    hand[names.index('uu.uu.uu.uv')] = Q(-1)
    allrows = list(inter.values()) + list(single.values())

    def rel(row, k):
        num = mp.fsum(row[j] * mp.mpf(k[j].numerator) / k[j].denominator for j in range(51) if k[j])
        den = mp.fsum(abs(row[j] * mp.mpf(k[j].numerator) / k[j].denominator) for j in range(51) if k[j])
        return abs(num) / den if den else mp.mpf(0)
    worst = max(rel(r, k) for r in allrows for k in K + [hand])
    print(f'control, divergences integrate to zero: max |l.k|/sum|l_j k_j| = {mp.nstr(worst, 3)} '
          f'over {len(allrows)} rows and {len(K) + 1} divergences')
    perturbed = list(hand)
    perturbed[names.index('uu.uu.uAu')] = Q(7)
    worst_c = max(rel(r, perturbed) for r in allrows[:len(inter)])
    print(f'failing control, hand divergence with 6 -> 7: max over interaction rows {mp.nstr(worst_c, 3)}')

    M = load_matrix()
    BV = row_reduce_rational(M['g160'] + M['g080'])
    B8 = row_reduce_rational(M['g080'])
    B6 = row_reduce_rational(M['g160'])
    full = [[Q(int(i == j)) for j in range(51)] for i in range(51)]
    print(f'dimensions: S_V {len(BV)}, G^8 image {len(B8)}, G^6R image {len(B6)}')
    irows = list(inter.values())
    srows = list(single.values())
    res = dict(n_inter=len(irows), n_single=len(srows), ctrl_div=worst, ctrl_fail=worst_c,
               dims=(len(BV), len(B8), len(B6)))
    sv = svals(irows, BV)
    res['rank_SV'] = report('interaction rows on S_V (both classes)', sv, expect='pointwise rank 15')
    res['gap_SV'] = (sv[res['rank_SV'] - 1], sv[res['rank_SV']] if res['rank_SV'] < len(sv) else mp.mpf(0))
    res['rank_SV_all'] = report('interaction + single-centre rows on S_V', svals(irows + srows, BV), expect=15)
    res['rank_G8'] = report('interaction rows on the G^8 image', svals(irows, B8), expect=6)
    res['rank_single_G8'] = report('single-centre rows on the G^8 image', svals(srows, B8), expect=1)
    res['rank_G6R'] = report('interaction rows on the G^6R image', svals(irows, B6), expect=15)
    res['rank_full'] = report('interaction + single rows on all 51 structures', svals(irows + srows, full),
                              expect='51 - dim K_div = 31')

    # the five-dimensional G^8 test: G^8 directions whose single-brane coefficient vanishes
    i8 = names.index('uu.uu.uu.uu')
    W5 = row_reduce_rational([r for r in B8])
    piv = next(k for k, r in enumerate(W5) if r[i8])
    W5 = [[x - r[i8] / W5[piv][i8] * y for x, y in zip(r, W5[piv])] for k, r in enumerate(W5) if k != piv]
    assert len(W5) == 5 and all(r[i8] == 0 for r in W5)
    res['rank_W5'] = report('interaction rows on the five G^8 directions with zero single-brane coefficient',
                            svals(irows, W5), expect=5)
    par = [inter[l] for l in inter if l.startswith('B')]
    if par:
        res['rank_par'] = report('parallel two-centre rows (B) on the G^8 image', svals(par, B8), expect=1)

    # failing control on couplings: a nonzero density of the couplings that is a total derivative (S_V cap K_div)
    # integrates to zero on every configuration; adding one visible G^8 monomial does not
    rel_rows = []
    for k in range(51):
        rel_rows.append([v[k] for v in BV] + [-x[k] for x in K])
    nv = len(BV)
    null = nullspace_rational(rel_rows, nv + len(K))
    dens = [sum((n[i] * BV[i][k] for i in range(nv)), Q(0)) for n in null for k in range(51)]
    dens = [dens[j * 51:(j + 1) * 51] for j in range(len(null))]
    print(f'S_V cap K_div: dimension {len(dens)}')

    def relE(d, r):
        num = mp.fsum(r[k] * mp.mpf(d[k].numerator) / d[k].denominator for k in range(51) if d[k])
        den = mp.fsum(abs(r[k] * mp.mpf(d[k].numerator) / d[k].denominator) for k in range(51) if d[k])
        return abs(num) / den if den else mp.mpf(0)
    res['ctrl_cdiv'] = mp.mpf(0)
    for j, d in enumerate(dens):
        e = max(relE(d, r) for r in irows)
        res['ctrl_cdiv'] = max(res['ctrl_cdiv'], e)
        print(f'  coupling divergence {j + 1}: max relative interaction energy {mp.nstr(e, 3)}')
    res['dim_cap'] = len(dens)
    vis = next(i for i in range(len(M['g080'])) if any(x for k, x in enumerate(M['g080'][i]) if k != i8))
    d2 = [x + y for x, y in zip(dens[0], M['g080'][vis])]
    E2 = [relE(d2, r) for r in irows]
    print(f'failing control, G^8 monomial {vis + 1} added: relative interaction energy min {mp.nstr(min(E2), 3)}, '
          f'max {mp.nstr(max(E2), 3)}')
    res['ctrl_cfail'] = max(E2)
    return res


def nullspace_rational(rows, n):
    """Basis of {x in Q^n : rows . x = 0}."""
    R = [list(r) for r in rows]
    piv = []
    r = 0
    for c in range(n):
        pr = next((i for i in range(r, len(R)) if R[i][c]), None)
        if pr is None:
            continue
        R[r], R[pr] = R[pr], R[r]
        f = R[r][c]
        R[r] = [x / f for x in R[r]]
        for i in range(len(R)):
            if i != r and R[i][c]:
                g = R[i][c]
                R[i] = [x - g * y for x, y in zip(R[i], R[r])]
        piv.append(c)
        r += 1
    out = []
    for fcol in [c for c in range(n) if c not in piv]:
        x = [Q(0)] * n
        x[fcol] = Q(1)
        for i, pc in enumerate(piv):
            x[pc] = -R[i][fcol]
        out.append(x)
    return out


if __name__ == '__main__':
    main()
