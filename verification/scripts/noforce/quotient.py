"""quotient.py -- which combinations of the 51 M2 _|_ M2 structures are total derivatives on harmonic jets.

K_div = { c in Q^51 : sum_s c_s s = D_i V^i on all harmonic jets of H1, H2 on R^6 } for currents V^i built from
u, v, A, B (structures.vectors, every current of derivative order 7 with jets of order <= 2), with the implicit
prefactors H_k^(-1-n_k).  Every density and divergence is evaluated at N random harmonic jet points modulo
P = 2^31 - 1 (jets to third order; third-order jets enter through D_i A_jk); the left kernel of the stacked
evaluation matrix [structures; divergences], projected on the structure coordinates, is K_div.  N must exceed the
rank of the stacked matrix, which is checked.  Returns a basis of K_div (mod P) and the rank data.

Run: python3 -E -s -B scripts/noforce/quotient.py [--npts 320] [--seed 7]
"""
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import structures as S                                   # noqa: E402

P = S.P


def evaluate_all(structs, vecs, npts, seed, n=6, m=2):
    rows_s = [[0] * npts for _ in structs]
    rows_d = [[0] * npts for _ in vecs]
    letters = []
    for (word, x, mono) in vecs:
        ls = word + x + ''.join(S.atom_letters(a) for a in mono)
        letters.append([sum(S.FUN[c] == k for c in ls) for k in range(m)])
    for k in range(npts):
        pt = S.Point(n, m, seed=seed * 100003 + k)
        cache = {}
        for j, st in enumerate(structs):
            rows_s[j][k] = S.eval_mono(st, pt.J, cache) % P
        tot = [0] * len(vecs)
        for i in range(n):
            J, H = pt.dual(i)
            ac, vc = {}, {}
            for j, (word, x, mono) in enumerate(vecs):
                if (word, x) not in vc:
                    vc[(word, x)] = S.eval_vec(word, x, J)[i]
                val = vc[(word, x)] * S.eval_mono(mono, J, ac)
                for f in range(m):
                    val = val * S.powdual(H[f], -1 - letters[j][f])
                tot[j] = (tot[j] + val.b) % P
        for j in range(len(vecs)):
            rows_d[j][k] = tot[j]
    return rows_s, rows_d


def kdiv(structs, vecs, npts, seed):
    rs, rd = evaluate_all(structs, vecs, npts, seed)
    r_all, _ = S.rank_mod(rs + rd)
    r_s, _ = S.rank_mod(rs)
    r_d, _ = S.rank_mod(rd)
    # left kernel: x . [rs; rd] = 0  <=>  [rs; rd]^T x = 0
    ns = len(structs)
    cols = list(map(list, zip(*(rs + rd))))            # npts x (ns + nd)
    ker = S.nullspace_mod(cols)
    proj = [x[:ns] for x in ker]
    r_k, K = S.rank_mod(proj) if proj else (0, [])
    return dict(rank_all=r_all, rank_s=r_s, rank_d=r_d, npts=npts, dim_kdiv=r_k,
                kdiv=[list(map(int, row)) for row in K])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npts', type=int, default=320)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--max-mats', type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    structs = S.m2m2_structures()
    vecs = S.vectors(7, 'uv', 'AB', max_mats=a.max_mats)
    out = kdiv(structs, vecs, a.npts, a.seed)
    print('structures', len(structs), 'currents', len(vecs), 'points', a.npts)
    print('rank structures', out['rank_s'], 'rank divergences', out['rank_d'], 'rank stacked', out['rank_all'])
    print('dim K_div', out['dim_kdiv'], 'time %.1f s' % (time.time() - t0))
    for row in out['kdiv']:
        print('KDIV', ' '.join(map(str, row)))


if __name__ == '__main__':
    main()
