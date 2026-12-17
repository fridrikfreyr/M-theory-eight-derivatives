"""test_rankacct.py -- regression for rankacct.py and the rank bounds for the eight-point torus rules (sec:W4-torus).

    python3 -E -s -B scripts/torus/test_rankacct.py          (from the verification directory)

Exact arithmetic throughout. Every claim prints PASS or FAIL; controls are claims that a deliberately wrong input
gives a different answer. Synthetic rows are controls of the accounting only: they are not the rows of the independent
computation quoted in sec:W4-torus and say nothing about its count.
"""
import random
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rankacct import (G, rank_Q, rank_C, rank_R, realify, increment, overlap, projected, projected_increment,
                      witnesses, col_transform, window, charge, matching_orbits, perfect_matchings)

results = []


def claim(name, ok):
    results.append(ok); print(("PASS  " if ok else "FAIL  ") + name)


rng = random.Random(30)
ri = lambda: rng.randint(-9, 9)
NC = 30                                                   # real unknowns in the synthetic examples


def realrow(): return [F(ri()) for _ in range(NC)]
def cplxrow(): return [G(ri(), ri()) for _ in range(NC)]
def phased(row, ph): return [ph * x for x in row]         # common phase times a real row


# ------------------------------------------------------------ 1. the charge window at n = 8
seeds = [("s31", {"tau": 7, "taubar": 1}, False)] + \
        [(f"s{s}", {"dbl": 6, "tau": 2}, False) for s in range(801, 813)] + \
        [("s851", {"dbl": 4, "dblbar": 2, "tau": 2}, True)]
ok = True
for name, content, allowed in seeds:
    n = sum(content.values()); q = charge(content); cong, bound = window(n, q)
    ok &= (n == 8) and cong and (bound == allowed)
claim("window: s31 q=24 and s801-812 q=20 forbidden by |q|<=16 (not by the congruence); s851 q=12 allowed", ok)
claim("window: 13 forbidden seeds, one allowed", sum(1 for s in seeds if not s[2]) == 13)
claim("control: at n=9 the bound is 20, so dbl^6 tau^2 plus a neutral leg would be allowed", window(9, 20) == (True, True))
claim("control: a charge-22 content fails the congruence, a different clause of the rule", window(8, 22)[0] is False)

# ------------------------------------------------------------ 2. bounds: 13 complex rows on real unknowns
A13 = [cplxrow() for _ in range(13)]
claim("13 generic complex rows: rank over Q(i) 13, real rank 26 = 2 x 13", rank_C(A13) == 13 and rank_R(A13) == 26)
P13 = [phased(realrow(), G(rng.randint(1, 5), rng.randint(-5, 5))) for _ in range(13)]
claim("13 rows with a common phase each: real rank 13 (<= 13)", rank_R(P13) == 13)
# rank 19 from 13 rows: 6 generic complex rows (2 each) + 7 common-phase rows (1 each)
A19 = [cplxrow() for _ in range(6)] + [phased(realrow(), G(1, 2)) for _ in range(7)]
claim("13 rows, 6 generic + 7 common-phase: real rank 19, rank over Q(i) 13", rank_R(A19) == 19 and rank_C(A19) == 13)
A18 = [cplxrow() for _ in range(5)] + [phased(realrow(), G(1, 2)) for _ in range(8)]
claim("control: 5 generic + 8 common-phase rows give 18, not 19 (rank 19 needs >= 6 two-component rows)",
      rank_R(A18) == 18)
A19b = [list(r) for r in A19]; A19b[12] = cplxrow()
claim("control: making one common-phase row generic raises 19 to 20", rank_R(A19b) == 20)
# one row confined to a single real direction whatever its phase (the tau^7 taubar G^8 row)
ell = realrow()
tau_rows = [phased(ell, G(ri(), ri()) or G(1, 0)) for _ in range(5)]
claim("rows P(k) x ell (one real direction, complex P at five points) have real rank 1", rank_R(tau_rows) == 1)

# ------------------------------------------------------------ 3. conjugation, duplication, rephasing
conjA = [[x.conj() for x in r] for r in A19]
claim("conjugation: rank over Q(i) of [A; conj A] equals the real rank of A (19)", rank_C(A19 + conjA) == rank_R(A19) == 19)
claim("conjugation: adding conj A adds no real condition", rank_R(A19 + conjA) == 19)
claim("duplicated rows: no change", rank_R(A19 + A19[:4]) == 19 and rank_C(A19 + A19[:4]) == 13)
ph = G(F(3, 5), F(4, 5))
claim("rephasing every row by (3+4i)/5: real rank and rank over Q(i) unchanged",
      rank_R([phased(r, ph) for r in A19]) == 19 and rank_C([phased(r, ph) for r in A19]) == 13)
claim("control: replacing Im by Re (dropping the imaginary parts) loses conditions",
      rank_Q([[x.re for x in r] for r in A19]) < 19)

# ------------------------------------------------------------ 4. baselines, overlaps, increments, witnesses
R19 = realify(A19)
# baseline B1 shares exactly 5 directions with the row space of A: 5 combinations of A's real rows + 20 others
comb = lambda rows, w: [sum((c * r[j] for c, r in zip(w, rows)), F(0)) for j in range(NC)]
shared = [comb(R19, [F(ri()) for _ in R19]) for _ in range(5)]
B1 = shared + [realrow() for _ in range(6)]
claim("baseline B1 (rank 11) overlaps A in 5: increment 19 - 5 = 14",
      rank_Q(B1) == 11 and overlap(B1, R19) == 5 and increment(B1, R19) == 14)
B2 = shared[:2] + [realrow() for _ in range(9)]
claim("baseline B2 of the same rank 11 overlaps in 2: increment 17 (the two baselines must not be assumed equal)",
      rank_Q(B2) == 11 and overlap(B2, R19) == 2 and increment(B2, R19) == 17)
# a 5-dim subspace S of B1 (like the five G^8 directions of the no-force test, sec:W4-branes) need not be the overlap even though both have dimension 5
S = [comb(B1, [F(ri()) for _ in B1]) for _ in range(5)]
claim("a 5-dim subspace S of B1 meets A in fewer than 5 dims: equal counts do not identify subspaces",
      rank_Q(S) == 5 and overlap(S, R19) < 5)
w = witnesses(B1, R19)
claim("pivot witnesses: 14 real rows of A raise the rank of B1", len(w) == 14 and rank_Q(B1 + [R19[j] for j in w]) == 25)
claim("control: rank(A) - rank(B) is not the increment (19 - 11 = 8, against 14)", rank_Q(R19) - rank_Q(B1) != increment(B1, R19))

# ------------------------------------------------------------ 5. change of basis of the couplings
T = [[F(ri()) for _ in range(NC)] for _ in range(NC)]
while rank_Q(T) < NC: T = [[F(ri()) for _ in range(NC)] for _ in range(NC)]
claim("basis change on both A and B1: ranks, overlap and increment unchanged",
      rank_Q(col_transform(R19, T)) == 19 and overlap(col_transform(B1, T), col_transform(R19, T)) == 5
      and increment(col_transform(B1, T), col_transform(R19, T)) == 14)
claim("control: basis change on A only destroys the overlap (rows must share one basis)",
      overlap(B1, col_transform(R19, T)) != 5)

# ------------------------------------------------------------ 6. mixed rows and nuisance columns
# columns 0..19 target (G^8), 20..29 nuisance (lower classes or G^6R)
NUIS = list(range(20, 30))
def tgt(): return [F(ri()) for _ in range(20)] + [F(0)] * 10
def nus(): return [F(0)] * 20 + [F(ri()) for _ in range(10)]
def mix(): return [F(ri()) for _ in range(NC)]
Am = [mix() for _ in range(4)]
claim("4 mixed rows with 10 free nuisance columns constrain no target combination (projected rank 0)",
      projected(Am, NUIS) == 0)
Bn = [nus() for _ in range(10)]
claim("the same rows constrain 4 target combinations once the baseline fixes the nuisance (projected increment 4)",
      projected_increment(Bn, Am, NUIS) == 4)
Bpart = [nus() for _ in range(7)]
claim("a baseline fixing 7 of the 10 nuisance directions: projected increment 1 (= 4 - 3)",
      projected_increment(Bpart, Am, NUIS) == 1)
Apure = [tgt() for _ in range(4)]
claim("control: pure target rows give 4 whatever the nuisance baseline",
      projected(Apure, NUIS) == 4 and projected_increment(Bpart, Apure, NUIS) == 4)

# ------------------------------------------------------------ 7. the matching bound (orbits of perfect matchings)
claim("105 perfect matchings of eight legs", sum(1 for _ in perfect_matchings(list(range(8)))) == 105)
claim("orbits: tau^8 1, tau^7 taubar 1, dbl^6 tau^2 2, dbl^4 dblbar^2 tau^2 6, four pairs 17, all distinct 105",
      [matching_orbits(m) for m in [(8,), (7, 1), (6, 2), (4, 2, 2), (2, 2, 2, 2), (1,) * 8]] == [1, 1, 2, 6, 17, 105])
claim("bound for the 13 forbidden states under the stated assumptions (M1)-(M3): complex rank <= 1 + 2 = 3, real rank <= 6 < 19",
      matching_orbits((7, 1)) + matching_orbits((6, 2)) == 3 and 2 * 3 < 19)
claim("control: with six different charge-2 species the bound is no longer below 19 (dbl content not fixed by the label)",
      matching_orbits((1, 1, 1, 1, 1, 1, 2)) >= 19)

print(f"\n{sum(results)}/{len(results)} PASS")
sys.exit(0 if all(results) else 1)
