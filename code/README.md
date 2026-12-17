# The code of the derivation

This directory contains the code with which the eight-derivative action was derived. It is written in Julia (version 1.12 or later) and uses the standard library only (`LinearAlgebra`, `SparseArrays`, `Random`, `Printf`, `Serialization`); nothing needs to be installed. All amplitudes are computed exactly: in rational arithmetic, or modulo a prime $`p`$ on rational kinematic points, with $`p=2^{31}-1`$ by default and other primes selected by the environment variable `CONTACT_PRIME`. Coefficients found modulo several primes are reconstructed as rationals and verified at a further prime.

## Conventions

The code works in the conventions of the derivation, which differ from those of the paper and of the files in `../action/` in three points, described in `../README.md` (section *The conventions of the derivation and the translator*):

1. A factor `E:abcdefghijk` in a monomial is the numerical symbol $`\tilde\varepsilon^{a_1\cdots a_{11}}`$ with $`\tilde\varepsilon^{01\cdots10}=+1`$, and the monomial is a density, which enters the action without $`\sqrt{-g}`$. Every parity-odd coefficient therefore has the opposite sign to the paper's, and the two Chern–Simons monomials have weights $`-4`$ and $`1`$ instead of $`4`$ and $`-1`$.
2. The files of $`\mathcal L_{(2,2,2)}`$ and $`\mathcal L_{(0,4,4)}`$ (`B32`, `B33`) keep the normalization of the structures of Peeters, Plefka and Stern, with weights $`16`$ and $`\tfrac83`$.
3. Plane waves are real, so derivatives become momenta without a factor $`i`$, and the four-graviton amplitude of $`t_8t_8R^4`$ is

```math
\langle t_8t_8R^4\rangle=-192\,stu\,M_\text{tree}
```

instead of $`+192\,stu\,M_\text{tree}`$. This affects amplitudes only, not the action.

The three-form potential is written $`C`$ (the paper's $`A_3`$). The signature is mostly plus, $`G=\mathrm dC`$, the two-derivative action is $`\frac1{2\kappa^2}\int\big[R\star1-\tfrac12G\wedge\star G-\tfrac16C\wedge G\wedge G\big]`$, and all momenta are incoming. An action file of the derivation is brought to the conventions of the paper with `python3 ../tools/convention.py to-paper DIR OUT`, and a file of `../action/` to those of the code with `to-derivation`.

## Directories

| directory | what it computes |
|---|---|
| `sugra/` | tree amplitudes of gravitons and three-form quanta of the two-derivative theory at any multiplicity, by a perturbiner (the classical field equations solved order by order on a sum of plane waves) |
| `contact/` | the contractions of each eight-derivative class, grouped into orbits of the Bose group, and their on-shell contact amplitudes modulo $`p`$; the ranks of these amplitudes and the independent orbits (pivots); the four-point terms of Peeters, Plefka and Stern |
| `susy/` | tree amplitudes of ten-dimensional super-Yang–Mills theory with gluons and gluinos, their double copy, and the spaces of supersymmetric closed-string amplitudes at four to seven points (at eight points by weight sectors, in `eight/`) |
| `eight/` | the amplitude of an eight-derivative operator evaluated on the classical solution of the two-derivative theory, which contains the exchange diagrams and the covariant completion of terms with fewer fields; the linear systems that fix each class against the supersymmetric space; the covariant form of each class; the action files |

Each directory has a README with the interface, the method, the storage and the cost of each file, and the checks of its regression scripts. `contact/` needs `sugra/`; `susy/` needs `sugra/` and `contact/`; `eight/` needs all three, side by side as here.

A class of terms is labelled $`(n_R,n_G,n_\nabla)`$, the numbers of Riemann tensors, of four-forms $`G`$ and of derivatives acting on them, with $`2n_R+n_G+n_\nabla=8`$; it first contributes to the amplitude with $`n_R+n_G`$ external legs. A set of legs is written as a string of `h` (graviton) and `C` (three-form), e.g. `hhCCC`, and the operator files of the higher classes as `g<n_R><n_G><n_nabla>`, e.g. `g231`.

## The derivation, class by class

At every multiplicity $`n`$ the amplitude of the action already fixed (all classes with fewer fields, on the classical solution) plus the contact amplitudes of the new classes with unknown coefficients must lie in the space of supersymmetric amplitudes, at several kinematic points and on many states. Only the independent contact amplitudes (pivot orbits) enter, so the solution is unique when the system has full rank. The solution is then rewritten as a covariant operator.

For each class the steps are, in this order:

1. **ranks**: `contact/ranks.jl` evaluates the orbit sums of the class at many kinematic points, in blocks;
2. **pivots**: `ranks.jl --merge --save-pivots` reports the rank and, when it is saturated, writes the independent orbits (the pivot columns) and the number of orbits to `output/pivots/<class>.txt`;
3. **system**: the script of the class evaluates, per block of states, the known action and the pivot orbits against the supersymmetric space;
4. **merge**: its `--merge` solves the system from all blocks (modulo a prime; `crt6.jl` reconstructs rationals from several primes);
5. **covariant**: the solution is rewritten as a covariant operator, `eight/basis_<class>*.txt`;
6. **action files**: `eight/exchange.jl --action DIR` writes every operator through six fields and the weights; the seven- and eight-field operators are the files of step 5.

Each later step reads what the earlier ones wrote: the pivot files (through `eight/inputs.jl`, which reads `output/pivots/<class>.txt`), the five-field solutions (the report `output/<class>/solution.txt` of `system5.jl --merge --save`) and the operator files of the lower classes.

| fields | class | file | how it is fixed |
|---|---|---|---|
| 3, 4 | none, $`(3,1,1)`$ | | `contact/lowpoint.jl`: no eight-derivative three-point amplitude; no four-point contact amplitude of `hhhC` |
| 4 | $`(4,0,0)`$, $`(2,2,2)`$, $`(1,3,3)`$, $`(0,4,4)`$ | `t8t8R4`, `B32`, `Lodd`, `B33` | `contact/fourpoint.jl`: the ranks of the four-point contact amplitudes and $`stu\,M_\text{tree}`$ in their span; `contact/pps.jl`: the brackets of Peeters, Plefka and Stern give $`-12`$ and $`-72`$ times $`stu\,M_\text{tree}`$, hence the weights $`16`$ and $`\tfrac83`$; `eight/t12.jl`: the parity-odd term as a covariant monomial |
| 4, 5 | $`(4,0,0)`$, Chern–Simons | `E`, `C_trR4`, `C_trR2sq` | `eight/fivegravitons.jl` (in `eight/test_eight.jl`): at five points, where no five-field term contributes to these sectors, supersymmetry fixes the relative weights of $`t_8t_8R^4`$, $`E`$ and the two Chern–Simons monomials: states on the ten-dimensional slice leave two supersymmetric combinations, and states with a graviton polarized along the eleventh direction select one; `eight/gen_euler.jl` writes $`E`$ |
| 5 | $`(3,2,0)`$ | `G2R3` | `eight/g2r3.jl` (blocks, `--merge`), then `eight/covariant.jl --lovelock`: the solution on the 30 covariant monomials of `g2r3_basis.txt`, written to `g2r3_cov_lovelock.txt` |
| 5 | $`(2,3,1)`$, $`(1,4,2)`$, $`(0,5,3)`$ | `g231`, `g142`, `g053` | ranks and pivots (42, 147, 72); `eight/g231.jl` with `convert_g231.jl`, and `eight/system5.jl g142`, `system5.jl g053` (blocks, `--merge --save output/<class>/solution.txt`); `eight/covariant5.jl` writes the covariant operators (`basis_g231.txt`, `basis_g142.txt`), and `eight/basis053.jl` gives the rational basis `basis_g053.txt` |
| 6 | (test) | | `eight/six_r4.jl`: builds and stores the closed space at six points (dimension 322) and tests the four- and five-field terms at six points without unknowns |
| 6 | $`(2,4,0)`$, $`(0,6,2)`$, $`(1,5,1)`$ | `g240`, `g062`, `g151` | ranks (blocks in `output/ranks6/<legs>/`) and pivots (120, 348, 237); `eight/system6.jl <class>` on the stored spaces (`--rows`, `--amp`, then `--merge --save` at two primes); `eight/crt6.jl` reconstructs the rationals; `eight/covariant6.jl` writes `basis_g240.txt`, `eight/covrat6.jl` writes `basis_g062_rat.txt`, `basis_g151_rat.txt` and checks them at further primes (`--check-only`) |
| 7 | $`(1,6,0)`$, $`(0,7,1)`$ | `g160`, `g071` | ranks with `--fast --dk 3` and pivots (172, 260; for $`(0,7,1)`$ on the 260 orbits of `contact/orbits/CCCCCCC_nd1_eps_piv260.txt`, with `--orbits`); `eight/system7.jl g160`, `system7.jl g071` on the closed space of `susy/closed7.jl` at seven points, momenta in three dimensions (dimension 640); `crt6.jl`; `eight/covariant7.jl` writes `basis_g160_rat.txt`, `basis_g071_rat.txt` |
| 8 | $`(0,8,0)`$ | `g080` | ranks with `--fast --stream --dk 3` and pivots (147); `eight/sector8.jl` by weight sectors of the closed space at eight points (`--vis` to fix the rank, then the states, `--merge --save`); `crt6.jl`; `eight/covariant8.jl` writes `basis_g080_rat.txt` |
| all | | all files | `eight/exchange.jl --action DIR` (5 s) writes the operators through six fields and `weights.txt`; the seven- and eight-field files are `basis_g160_rat.txt`, `basis_g071_rat.txt`, `basis_g080_rat.txt`. Up to the terms with coefficient zero, which the published files omit, these are the files of `../action/` in the conventions of the derivation |

Each step needs the operators of the steps before it as input. They are therefore stored in `eight/` in the conventions of the derivation (`g2r3_cov_lovelock.txt` and the files `basis_<class>*.txt`), and are the action itself, not intermediate data. The six-field operators that enter the seven- and eight-field systems are those of the action (`basis_g053.txt`, `basis_g240.txt`, `basis_g062_rat.txt`, `basis_g151_rat.txt`, exact rationals); `system7.jl` reads no other.

Other inputs stored here are: the orbit representatives in `contact/orbits/`, whose order and choice fix the columns of the systems (the seven- and eight-field files, apart from the list of the 260 independent orbits of $`(0,7,1)`$, `CCCCCCC_nd1_eps_piv260.txt`, are reproduced line by line by `ranks.jl <legs> <nd> [eps] --save-orbits --stream` in under a minute each; the six-field files were written by full enumeration, which for `hCCCCC` takes 5.9 GB); the Euler density `eight/euler_data.jl`, `euler_full_data.jl` (written by `gen_euler.jl`); the structures of Peeters, Plefka and Stern, `contact/pps_data.jl`, taken from the arXiv source of hep-th/0507178; and the tuned join orders `eight/orders_n6.txt`, `orders_n7.txt` (speed only; `tune_pk.jl`).

Results of earlier steps that later steps read are expected in `output/` next to this README: the pivot files `output/pivots/<class>.txt`, the five-field solutions `output/<class>/solution.txt`, the six-field rank runs in `output/ranks6/<legs>/` and the six-point systems in `output/sys6_<class>/`. The directory of the pivot files can be changed with the environment variable `PIVOT_DIR`, that of the solutions with `SOLUTION_DIR`, and every other path on the command line.

## Regression scripts

Every regression script prints one line `PASS` or `FAIL` per claim and a final count, and exits with a non-zero status if a claim fails. The claims are checked exactly, in rational arithmetic or modulo a prime at random kinematic points, except a few claims on the two-derivative amplitudes in eleven dimensions, which are checked at 256-bit precision; every group of claims has a control that must fail, e.g. a coefficient changed by one. Run them one process per script, single-threaded, from the directory of the script:

```sh
cd sugra
OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 julia test_sugra.jl > test_sugra.log 2>&1
```

`eight/test_system6.jl`, `test_system7.jl` and `test_sector8.jl` read the pivot files of the classes they test, and `test_system6.jl` the solutions of $`(2,3,1)`$ and $`(0,5,3)`$, from `output/`: run the ranks and the five-field merges first (see below). The other scripts need nothing but the code.

| script | covers | claims | wall time, one core | peak memory |
|---|---|---|---|---|
| `contact/test_contact.jl` | field arithmetic, contractions against dense sums, four gravitons (rank 6), the brackets of Peeters, Plefka and Stern | 11 | 40 s | 2.2 GB |
| `contact/lowpoint.jl` | no three-point amplitude, no `hhhC` contact amplitude | 16 | 27 s | 0.64 GB |
| `sugra/test_sugra.jl` | two-derivative amplitudes: gauge invariance, Bose symmetry, field equations, four gravitons $`\propto t_8t_8R^4/(stu)`$ | 21 | 10 min | 3.9 GB |
| `contact/test_fast.jl` | streamed orbits, the fast evaluator against the reference one, ranks with the fast path, the pivot files of `--merge --save-pivots` | 21 | 11 min | 1.2 GB |
| `susy/test_susy.jl` | super-Yang–Mills with gluinos, the supersymmetry Ward identity, the double copy at four and five points, the supersymmetric spaces | 25 | 10 min | 1.1 GB |
| `susy/test_closed7.jl` | the closed space by irreducible representations at six and seven points | 20 | 21 min | 4.7 GB |
| `eight/test_eight.jl` | the four-field terms and $`C\wedge X_8`$ on the classical solution at four and five points, supersymmetry of the five-point sectors, $`G^2R^3`$, the parity-odd term, the evaluators at any multiplicity | 45 | 18 min | 2.4 GB |
| `eight/test_packed.jl` | the packed evaluator against sums over index values, against the graded Leibniz determinant and against the graded evaluator at six points | 7 | 24 min | 8.9 GB |
| `eight/test_system6.jl` | the system of a class at any multiplicity, run at five points against the solution of `system5.jl`; pruning; rational reconstruction | 18 | 36 min | 5.1 GB |
| `eight/test_system7.jl` | the seven-point system of $`(1,6,0)`$ and $`(0,7,1)`$: closed space, rows, orbit columns, merge; the six-field operators it reads are those of the action | 20 | 38 min | 6.5 GB |
| `eight/test_sector8.jl` | the weight sectors at eight points, the restricted closed space, the seven-point end-to-end test, the solve | 7 | about 1.5 h | 5.7 GB |

The times were measured on one core of a workstation with other jobs running; a core of a shared cluster node has taken up to twice as long. Julia sizes its heap from the memory of the machine, so on a large node give it a hint (`julia --heap-size-hint=2G`).

## What needs a cluster

The regression scripts and everything at four and five points that is not a production system run on a workstation. The production steps are block-parallel: each script below is run once per block index `B` (on a cluster, one single-core task per block, e.g. an array job), and the blocks are then combined on one core by the `--merge` command of the same script. Every command is run from the directory of the script, with `OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1` (except where threads are said to help), and `CONTACT_PRIME=p` selects another prime.

Ranks and pivots (`contact/`; one block of points per task, seeds 1000 + `B`):

```sh
julia ranks.jl hhCCC 1 eps --block B --points 10 --out blocks_hhCCC        # B = 0..11
julia ranks.jl hCCCC 2 --block B --points 8 --out blocks_hCCCC             # B = 0..39
julia ranks.jl CCCCC 3 eps --block B --points 4 --out blocks_CCCCC         # B = 0..39
julia ranks.jl hhCCCC 0 --block B --points 10 --out ../output/ranks6/hhCCCC   # B = 0..39
julia ranks.jl CCCCCC 2 --block B --points 8 --out ../output/ranks6/CCCCCC    # B = 0..99
julia ranks.jl hCCCCC 1 eps --block B --points 2 --out ../output/ranks6/hCCCCC   # B = 0..259
julia ranks.jl hCCCCCC 0 --fast --dk 3 --block B --points 10 --out blocks_hCCCCCC   # B = 0..39
julia ranks.jl CCCCCCC 1 eps --fast --dk 3 --orbits orbits/CCCCCCC_nd1_eps_piv260.txt --block B --points 10 --out blocks_CCCCCCC   # B = 0..59
julia ranks.jl CCCCCCCC 0 --fast --stream --dk 3 --block B --points 5 --out blocks_CCCCCCCC   # B = 0..60
# then, per class, with the options of its blocks (--dk 3, --orbits FILE):
julia ranks.jl hhCCC 1 eps --merge --out blocks_hhCCC --save-pivots       # writes ../output/pivots/hhCCC_nd1_eps.txt
```

The five-field classes run without `--fast`, so that their orbits are those of the enumeration, which `eight/` uses.

Systems, merges and covariant operators (`eight/`):

```sh
julia g2r3.jl --block B --states 40 --out blocks_g2r3                     # B = 0..11; and with --rr (Ramond-Ramond states)
julia g2r3.jl --merge --out blocks_g2r3;  julia covariant.jl --lovelock
julia g231.jl --block B --states 40 --out blocks_g231                     # B = 0..11
julia convert_g231.jl blocks_g231 blocks_g231_piv
julia system5.jl g231 --block B --rr --gravitons 4 --states 40 --out blocks_g231_piv   # B = 0..11
julia system5.jl g231 --merge --out blocks_g231_piv --save ../output/g231/solution.txt
julia system5.jl g053 --block B --states 30 --out blocks_g053             # B = 0..7; g142 the same
julia system5.jl g053 --block B --rr --gravitons 2 --states 20 --out blocks_g053   # B = 0..11
julia system5.jl g053 --merge --out blocks_g053 --save ../output/g053/solution.txt
julia covariant5.jl g231 --block B --candidates 600 --out cov_g231        # B = 0..61; then --merge --out cov_g231
julia basis053.jl cov_g053 cov_g053_p2 --bound 32768 --write             # candidate runs of covariant5.jl at two primes
julia six_r4.jl --space P --g 400 --b 200 --c 100 --out six_r4            # P = 1, 2; threaded BLAS helps
julia six_r4.jl --amp P --kind g --block B --out six_r4;  julia six_r4.jl --merge P --out six_r4
EVAL8=packed julia system6.jl g062 --rows P --kind n --from A --to Z --out six_r4
EVAL8=packed julia system6.jl g062 --amp P --kind R --from G --to G --targets 16 --tfrom T --out six_r4
julia system6.jl g062 --merge --out six_r4 --save sol_g062_p1.txt         # at two primes, then:
julia crt6.jl sol_g062_p1.txt sol_g062_p2.txt --out rat_g062.txt;  julia covrat6.jl g062 --sol rat_g062.txt
julia system7.jl --space P --out sys7
EVAL8=packed julia system7.jl g160 --vis P --kind n --from A --to Z --out sys7      # rank of the orbits first
EVAL8=packed julia system7.jl g160 --amp P --kind n|R|Q --from A --to Z --targets 8 --out sys7
julia system7.jl g160 --merge --out sys7 --save sol_g160_p1.txt;  julia covariant7.jl g160 --sol rat_g160.txt
julia sector8.jl --mu 8,0,0 --point P --state I --to J --nrr 2,4 --maxconf 64 --vis --out sec8vis
julia sector8.jl --mu 8,0,0 --point P --state I --nrr 2,4 --maxconf 64 --out sec8      # I = 1..170, P = 1, 2
julia sector8.jl --merge sec8 --save g080_p2147483647.txt;  julia covariant8.jl rat_g080.txt basis_g080_rat.txt
julia exchange.jl --action DIR
```

The cost of one unit, measured on one workstation core:

| step | unit | time | memory |
|---|---|---|---|
| ranks, five fields (`ranks.jl`) | one kinematic point | `hCCCC` 0.3 s, `hhCCC` with $`\varepsilon`$ 3 s, `CCCCC` with $`\varepsilon`$ 107 s | 0.6 GB |
| ranks, six fields | one point | `hhCCCC` 0.24 s, `CCCCCC` 237 s, `hCCCCC` with $`\varepsilon`$ 640 s (400–800 points per class) | 0.6 GB |
| ranks, seven and eight fields (`--dk 3`) | one point | `hCCCCCC` 6 s, `CCCCCCCC` 151 s | up to 1.1 GB |
| $`G^2R^3`$, $`(2,3,1)`$ (`g2r3.jl`, `g231.jl`) | one point, 40 states | 13–15 min | 1.0–1.2 GB |
| $`(1,4,2)`$, $`(0,5,3)`$ (`system5.jl`) | NS state; Ramond–Ramond configuration | 19 s; 230 s + 27 s per target | 2.1 GB |
| covariant five-field bases (`covariant5.jl`) | candidate and point | 0.06 s ($`(2,3,1)`$) to 6 s ($`(0,5,3)`$) | 2.3 GB |
| closed space at six points (`six_r4.jl --space`) | one point | 2.5 h on 8–10 threads | 2.8 GB |
| six-field systems (`system6.jl`) | NS amplitude; Ramond–Ramond target | 3–10 min; 5–16 min, or about 2.5 min with `EVAL8=packed` | 5–7.4 GB; 8–9.4 GB, or 2–2.3 GB with `EVAL8=packed` |
| closed space at seven points (`system7.jl --space`) | one point | 6–10 min | 3.8 GB |
| seven-field systems (`system7.jl`, `EVAL8=packed`) | NS state; Ramond–Ramond target | 2–5 min; 7–10 min | 3–3.5 GB (40–100 min and 11–13 GB with the default evaluator) |
| $`G^8`$ (`sector8.jl`) | one state (170 per point, two points) | 65–77 min | 6–7 GB |

The number of states a system needs is set by its rank: the merge reports the rank of the pivot orbits in the conditions and whether the system is consistent, and more states are added until the rank is full and further states only check. Each class is solved modulo two or three primes, and its rational coefficients are verified at a further prime.

## Licence

As the rest of this repository: CC BY 4.0 (`../LICENSE`).
