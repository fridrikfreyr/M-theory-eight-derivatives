# code/susy — the supersymmetry side: super-Yang–Mills amplitudes and their double copy

`SYM.jl` computes colour-ordered tree amplitudes of ten-dimensional super-Yang–Mills theory with gluons and gluinos, at
any multiplicity, by a Berends–Giele recursion on the field equations. `doublecopy.jl` compares the double copy
$`s_{12}\,A(1,2,3,4)\,\tilde A(1,2,4,3)`$, with opposite chiralities on the two sides (type IIA), with the four-point
amplitudes of eleven-dimensional supergravity from `../sugra/Sugra.jl` at momenta in a ten-dimensional hyperplane.
Everything is exact, in the prime field of `../contact/Contact.jl` on rational kinematics.

Julia standard library only. Needs `../sugra/Sugra.jl` and `../contact/Contact.jl`.

## Method

Real Majorana representation, $`32\times32`$, built as Kronecker products of $`2\times2`$ matrices and stored as signed
permutations; $`C=\Gamma^0`$. A gluino polarization is $`u=P_\pm\Gamma\cdot k\,\xi`$. Gluino wave functions are commuting spinors
and an amplitude is the coefficient of the Grassmann parameters in ascending order of the leg labels; the only sign is
then the one of the leg taken off.

A leg of the double copy is a product state. An NS leg $`(\epsilon,\tilde\epsilon)`$ with $`\epsilon\cdot\tilde\epsilon=0`$
is a graviton plus $`C_{mn\,11}`$; an RR leg $`(u,\tilde u)`$ is $`h_{m\,11}`$ plus $`C_{mnp}`$, with field strengths
$`\tilde u^TC\Gamma_{mn}u`$ and $`\tilde u^TC\Gamma_{mnpq}u`$. The relative normalizations $`c_B,c_2,c_4`$ of these fields and
the overall constant $`K`$ are not assumed. For each monomial $`c_B^ac_2^bc_4^c`$ the supergravity amplitudes are summed into
one column; the double copy must lie in the span of the columns, and the coefficients must factorize.

## Storage and cost

Per amplitude: spinors of 32 numbers, vectors of 10, and the $`11^3`$ polarization arrays that `Sugra.jl` takes as input.
The four-form field strength is never stored; the three-form potential is built from its 120 ordered components. The
regression script takes 69 s and 0.6 GB (peak resident set, mostly the Julia runtime) on one core here.

## Files

| file | what it is |
|---|---|
| `SYM.jl` | gamma matrices, Berends–Giele recursion with gluinos, `amp(ks, legs, ord; beta)` |
| `doublecopy.jl` | driver: `julia doublecopy.jl [--five] [--points N] [--seed S] [--cscoef c]` |
| `Invariants.jl` | the space of supersymmetric invariants of $`n`$ multiplets (one copy): `build_engine(rng, ks, chir)`, `evaluate(E, states)`; method in the header of the file |
| `closed.jl` | the closed-string space: rotation-invariant products of left and right bosonic invariants, and the membership of the supergravity amplitudes: `julia closed.jl [n] [--seed S]` |
| `closed6.jl` | the same space built to scale to six points: exact BLAS evaluation (`evaluate_fast`), the little-group algebra from commutators of two evaluated generators (a third as check), weights of a Witt basis, invariance imposed root by root on the weight-zero pairs; equal to `closed.jl` at four and five points; `evaluate_closed_fast` evaluates the space with `evaluate_fast` (equal values). `julia closed6.jl [n] [--seed S] [--compare]`. Six points: 1.5 s per state per copy; one side of the space 74 min locally (multithreaded BLAS), 2.8 GB. `share = m` (keyword of `closed_space6`, default 0 = unchanged): the invariants are evaluated on states sharing m configurations of legs 3..n, so m tables instead of one per state (six points, momenta in three dimensions: 3 min instead of 2.5 h) |
| `closed7.jl` | the closed space through the irreducible representations of the little group: reaches seven points with momenta in three dimensions (dimension 640); `closed_space7(rng, ks)`, `evaluate_closed_fast(S, lefts, rights)` (same meaning as for `ClosedSpace`), `side_coords`, `pair_rows`, `pair_bilinear`, `save_space7`, `load_space7`; `julia closed7.jl n [--dk 3] [--seed S] [--out FILE]`. See *Seven points* below |
| `Characters.jl` | the dimension of the closed space and the irreps of each copy from characters of the little group (no kinematic point): `Characters.closed_dim(Characters.so(d), n)` |
| `test_susy.jl` | regression claims (25, 13–15 min) |
| `test_closed7.jl` | regression claims of `closed7.jl` at six and seven points, momenta in three dimensions (see below): 20 claims (10 with their controls), 21 min, 4.1 GB on one core |

## Checks (`test_susy.jl`)

- S1: Clifford algebra, symmetry of $`C\Gamma^m`$, $`\Gamma_{11}^2=1`$.
- S2, S3: gauge invariance, independence of the leg taken off (gluon or gluino), decoupling identity; four to six points.
- S4: the supersymmetry Ward identity, $`\delta A_m=\bar\eta\Gamma_m\chi`$, $`\delta\chi=\Gamma\cdot k\,\Gamma\cdot\epsilon\,\eta`$, four
  to six points. Control K1: it fails when the gluino current in the Yang–Mills equation is doubled.
- S5: the double copy lies in the span in all six sectors (NS⁴, NS²RR² in four placements, RR⁴), with
  $`K=-\tfrac1{32}`$, $`c_B=-1`$, $`c_2c_4=c_2^2=c_4^2=\tfrac1{64}`$. Control K2: with the Chern–Simons coefficient set to 0
  or 2 it is outside the span. With $`-1`$ it is inside, with $`c_B\to-c_B`$ and $`c_2c_4\to-c_2c_4`$ (orientation reversal).
- S6: five points, $`K_5\,[s_{12}s_{34}A(12345)\tilde A(21435)+s_{13}s_{24}A(13245)\tilde A(31425)]`$: in the span for
  NS⁵, NS³RR², NS RR⁴ with the same $`c_B,c_2,c_4`$ and $`K_5=\tfrac1{128}`$ (21 coefficients). Control K3: outside the
  span with the Chern–Simons coefficient 2 or 0.
- I1–I4: the supercharge algebra on a leg; the number of invariants (1 at four points; 8 bosonic and 8 fermionic at
  five); exact invariance of every constructed functional; the Yang–Mills trees lie in the span. Control K4: a
  non-supersymmetric functional of the gluons is outside.
- J1, J2: the space of supersymmetric closed amplitudes has dimension 1 at four points and 5 at five; the two-derivative
  amplitudes of `../sugra` lie in it on NS and Ramond–Ramond product states, sector by sector and jointly. Control K5:
  not with the Chern–Simons coefficient 2.

## Seven points (`closed7.jl`)

At seven points with momenta in three dimensions the little group is SO(7), each copy has 2048 bosonic invariants, and
the bilinears of `closed6.jl` have 132 004 unknowns on the weight-zero pairs: a dense elimination is out of reach.
`closed7.jl` builds the same space from the decomposition of each copy into irreducible representations.

**Method.** (1) One copy with the first three legs on the Fock side (`EngineA`; at two legs it is `Invariants.jl`): one
table per state of legs 4..n (256 sparse products on $`16^{n-3}`$ components and one exact BLAS product), then one product
with the inverse Fock matrix per state. (2) In a Witt basis of the space orthogonal to the momenta every leg has a basis
of weight vectors; the invariants are evaluated on weight states (all states of legs 1..3, a few of legs 4..n), 2048
independent ones are selected, and the dual basis consists of weight vectors. (3) One generic generator $`J`$ of so(7) is
evaluated on these states; in the weight basis the entries of its matrix at weight difference $`\alpha`$ are
$`c_\alpha\rho(X_\alpha)`$, so a single evaluation gives every root vector. (4) Highest-weight vectors (common kernel of
the simple raising operators on each weight space); each generates an irreducible module, spanned by words in the
lowering operators chosen greedily on the first copy. The greedy choices depend only on the isomorphism class, so every
copy of an irrep, left or right, has the same words and the same matrices. (5) The space is spanned by
$`c=T_L(e_{ij}\otimes P_\nu)T_R^T`$, $`P_\nu`$ the invariant pairing of irrep $`\nu`$ with itself: basis $`(\nu,i,j)`$, dimension
$`\sum_\nu m^L_\nu m^R_\nu`$. A state costs the values of the invariants of each copy, one product with $`W=GT`$ (2048²),
and $`\sum_\nu m^Lm^R d_\nu`$ operations for the pairings.

**Use in the bootstrap.** `ClosedSpace7` has a field `C` (the basis labels), so `length(S.C)` and
`evaluate_closed_fast(S, lefts, rights)` work as for `ClosedSpace`: `sys_rows_n` of `../eight/system6.jl` runs unchanged
on it. The Ramond–Ramond rows (`sys_rows_R`, `sys_rows_Q`) contract `FL' K FR` with the matrices `C`; with a
`ClosedSpace7` take `XL = side_coords(S, :L, states)` (and `XR`) in place of `evaluate_fast(...)[:, S.colL]` and
`pair_bilinear(S, XL' K XR)` in place of `sum(M .* Cc)`. A stored space (`save_space7`, 66 MB at seven points) is
reloaded by `load_space7(file, rng, ks)` with the seed of the build; the engines are rebuilt (96 s at seven points).

**Cost (one core, here, 2026-12-06).** Seven points, three-dimensional momenta: the space in 6–10 min per point (348 s
at one seed: engines 89 s, left copy 92 s, right copy 159 s, decomposition 4 s; 577 s at the seed of the test, where each
copy needed 16 states of legs 4..7 to select 2048 weight states instead of 4 and 8), peak 3.6–3.8 GB (resident set
3.9–4.1 GB); the stored space reloaded in 96 s, 2.8 GB. Evaluation: a
state with its own legs 4..7 3.8 s (two tables of about 1.9 s); states sharing legs 4..7 0.03 s each; an NS row with
$`B`$-fields on all seven legs (128 orderings, 16 tables per copy) 66 s, 3.5 GB. Memory of a process that evaluates: two
engines (inverse Fock matrix 4096² and the functionals 65 536 × 256 per copy, 0.27 GB, plus the eight sparse
supercharges, 0.26 GB), $`W_L,W_R`$ (2 × 32 MB), and a table of 0.5 MB per state of legs 4..7 kept in the cache of a call;
transients of 0.6 GB per table.

**Checks** (`test_closed7.jl`; each with a control that fails):
- C1: six points, three-dimensional momenta: dimension 24, the irreps of both copies equal to the characters (control:
  with one simple raising operator left out the multiplicities give 238).
- C2: the same span as `closed6.jl` (with `share = 3`) on 64 product states with NS and Ramond–Ramond legs: ranks 24, 24,
  jointly 24 (control: a bilinear of `closed6.jl` plus a random rank-one matrix is outside). C2b: the six-point
  two-derivative amplitude of `../sugra` lies in the space on the same states (controls: doubled on one state; $`B`$-field
  weight $`-2`$).
- C3: every basis element is invariant under a fresh generic rotation, by direct evaluation on rotated states (control:
  a randomized pairing of one irrep). C3b: stored, reloaded with the engines rebuilt from the seed, identical values
  (control: engines of another seed).
- C4: seven points: every functional of both engines is supersymmetric; the bosonic selection vanishes on odd states
  (control: a leg's term left out of the variation).
- C5: dimension 640, the irreps of both copies equal to the characters, invertible $`T`$, equal models left and right
  (control: one simple raising operator left out).
- C6: all 640 basis elements invariant under a fresh generic rotation (control: randomized pairing).
- C7: the product of seven-point SYM amplitudes $`A(1234567)\tilde A(1357246)`$ (a supersymmetric, rotation-invariant
  bilinear) lies in the space on 800 product states with NS and Ramond–Ramond legs (controls: doubled on one state; the
  gluino current of the left amplitude doubled).
- C8: the seven-point two-derivative amplitude vanishes on momenta in three dimensions (NS and Ramond–Ramond states;
  control: not at four dimensions). So at seven points the supergravity amplitude is no test of the space at dk = 3;
  C7 is.
