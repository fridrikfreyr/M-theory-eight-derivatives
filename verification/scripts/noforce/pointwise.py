"""pointwise.py -- the pointwise no-force condition on smeared M2 _|_ M2 for L_(1,6,0) + L_(0,8,0), exactly mod p.

Inputs: data/R8/coupling_structures.txt (fit.py; checksum verified) and the divergences K_div (quotient.py, recomputed here).
Reports: the image S_V of the 319 couplings in the 51 structures, its symmetry under H1 <-> H2, its intersection
with K_div, and the pointwise rank  rank_pt = dim (S_V + K_div) - dim K_div,  for g160, g080 and both.
Run: python3 -E -s -B scripts/noforce/pointwise.py [--prime P] [--npts 400]
"""
import argparse, importlib.util, sys
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                                   # the verification directory
sys.path.insert(0, str(HERE))
import structures as S                                   # noqa: E402


COUPLINGS = ROOT / 'data/R8/coupling_structures.txt'
COUPLINGS_SHA256 = '53b2ab6a8cdd36856b704d6382a79c30b75da8e82a1b1bfcf6c954ff3b93bcb3'


def _ai():
    """scripts/action_input.py, loaded by path (checksums of supplied inputs, the place for output)."""
    name = 'verification_action_input'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / 'action_input.py')
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def load_matrix(path=None):
    if path is None:
        path = _ai().frozen(COUPLINGS, COUPLINGS_SHA256)
    rows = {'g160': [], 'g080': []}
    for ln in open(path):
        if ln.startswith('#'):
            continue
        t = ln.split()
        rows[t[0]].append([Q(x) for x in t[2:]])
    return rows


def swap_perm():
    """Index permutation of the 51 structures under u <-> v, A <-> B."""
    st = S.m2m2_structures()
    tr = str.maketrans('uvAB', 'vuBA')
    idx = {m: k for k, m in enumerate(st)}
    perm = []
    for m in st:
        new = []
        for a in m:
            x, w, y = a[1].translate(tr), a[2].translate(tr), a[3].translate(tr)
            new.append(S.canon_chain(x, w, y))
        perm.append(idx[tuple(sorted(new, key=lambda a: (S.atom_order(a), a)))])
    return perm


def modp(rows, p):
    return [[x.numerator * pow(x.denominator, p - 2, p) % p for x in r] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prime', type=int, default=S.P)
    ap.add_argument('--npts', type=int, default=400)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    S.P = a.prime
    import quotient
    quotient.P = a.prime
    p = a.prime
    M = load_matrix()
    perm = swap_perm()
    asym = sum(1 for cls in M for r in M[cls] for k in range(51) if r[k] != r[perm[k]])
    print('H1 <-> H2 symmetry of every monomial: asymmetric entries', asym)
    qd = quotient.kdiv(S.m2m2_structures(), S.vectors(7, 'uv', 'AB'), a.npts, a.seed)
    K = qd['kdiv']
    print(f'prime {p}: divergences in the 51 structures: dim K_div = {len(K)} (stacked rank {qd["rank_all"]} < {a.npts} points)')
    kd = len(K)
    sym = [[1 if j == k else 0 for j in range(51)] for k in range(51)]
    symrows = [[(1 if j == k else 0) + (1 if j == perm[k] else 0) for j in range(51)] for k in range(51)]
    r_sym, _ = S.rank_mod(symrows, p)
    r_symK, _ = S.rank_mod(symrows + K, p)
    print(f'symmetric structures {r_sym}; symmetric quotient dim {r_symK - kd}; full quotient dim {51 - kd}')
    for name, rows in (('g160', M['g160']), ('g080', M['g080']), ('both', M['g160'] + M['g080'])):
        Rm = modp(rows, p)
        rV, _ = S.rank_mod(Rm, p)
        rVK, _ = S.rank_mod(Rm + K, p)
        print(f'{name}: couplings {len(rows)}, image in structures {rV}, divergences inside the image {rV + kd - rVK}, '
              f'pointwise rank {rVK - kd}')
    # control: a G^8 monomial with one structure coefficient changed raises the image rank or leaves it, never lowers
    return


if __name__ == '__main__':
    main()
