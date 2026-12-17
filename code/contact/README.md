# code/contact — on-shell contact amplitudes of the eight-derivative classes, exactly, modulo a prime

`Contact.jl` enumerates the contractions of a class and evaluates them on plane waves with product polarizations, in the
prime field $`\mathbb F_p`$, $`p=2^{31}-1`$, on rational kinematics. `fourpoint.jl` computes, for each four-field class, the
rank of the Bose-symmetrized contact amplitudes and tests whether $`stu\times`$ the two-derivative amplitude (from
`../sugra/Sugra.jl`, run with the same number type) lies in their span.

Julia standard library only. Needs `../sugra/Sugra.jl`.

## Method

With $`e=\epsilon\otimes\bar\epsilon+\bar\epsilon\otimes\epsilon`$ and $`c=u_1\wedge u_2\wedge u_3`$ every field strength is a
decomposable form: a graviton is two 2-form nodes $`F=k\wedge\epsilon`$, $`\bar F=k\wedge\bar\epsilon`$, a three-form quantum one
4-form node $`k\wedge u_1\wedge u_2\wedge u_3`$, and $`\epsilon_{11}`$ an 11-form node on the coordinate basis. A contraction
("pattern") is then fixed by multiplicities: index pairs between form nodes, momenta $`k_j`$ inserted into nodes, and a
monomial in the Mandelstam invariants. Its value is a signed sum of products of minors of the Gram matrix of all vectors.
Patterns are enumerated exhaustively (no contraction inside a leg, no momentum into its own leg), grouped into orbits of
the Bose group (permutations of identical legs, $`F\leftrightarrow\bar F`$ for each graviton), and each orbit representative
is summed over the group by permuting the data.

The sum over the ways of distributing the vectors of each node among its contractions is organized as a sum over
states, not over paths: the contribution of the remaining steps depends on the earlier choices only through the set of
vectors still unused on each node, and is memoized on that set (one dictionary per step and per evaluation, a few
thousand entries at most). This gave a factor 20 for $`G^2R^3`$ and 67 for $`(1,4,2)`$ at five points.

The $`11\times11`$ determinants of the $`\epsilon`$ node and the minors of the Gram matrix are cached per kinematic point
(dictionaries keyed by the vectors involved; of order $`10^5`$–$`10^6`$ entries of 16 bytes for the largest class, freed with
the point).

## Storage and cost

Nothing with more than two indices is formed. Per kinematic point: one Gram matrix (at most $`36\times36`$ numbers) and one
number per orbit. The result matrix is (orbits + 1) × (points) `Int64`, at most 3870 × 60 here (2 MB); it is dense by
nature, since every pattern is non-zero at a generic point, so no sparse format applies at this size. The table of signed
subsets is cached (a few thousand small entries). Measured on a cluster node: at most 0.61 GB per process.

Time is in the signed sums. Measured here (one core, 2026-12-03/04): `hhhh` 1 s per point (23 orbits, group of order 384),
`hhCC` 15 s per point (642 orbits), `CCCC` 15 s per point after caching (358 orbits), `hCCC` about 30 s per point. Points are
independent; if a class needs the cluster, one process per block of points.

## The fast path (`Stream.jl`, `FastVal.jl`; `ranks.jl --fast`)

**Orbits without the labelled patterns** (`Stream.jl`). `enumerate_patterns` + `orbit_representatives` cost about
1.5 kB per labelled pattern (5.9 GB for hCCCCC with ε, more than 100 GB for CCCCCCC with ε). `stream_orbits` generates the
labelled patterns one at a time, in the order of `enumerate_patterns`, and keeps a pattern iff its word (pair
multiplicities, then insertions and Mandelstam factors sorted decreasingly) is lexicographically largest in its orbit;
the number of group elements fixing it is the stabilizer order, and the orbit sizes must add up to the labelled count (an
error otherwise). Memory: one pattern per orbit. Any `nd`, with or without ε. Measured (one core, 2026-12-06): hCCCCC nd 1 ε
4 078 700 patterns, 21 017 orbits, 3 s; CCCCCCC nd 1 ε 79 480 408 patterns, 20 250 orbits, 45–52 s, peak 0.7 GB (the Julia
runtime).

**Fast evaluator** (`FastVal.jl`). The same sum over states as `Contact.value`, carried forward over a hash table of
states, with the non-ε steps in a greedy order chosen once per pattern, the minors of every pair of nodes tabulated per
point and the 11 × 11 determinants of the ε node in a dense table indexed by the colex rank of the column set. The
reordering of the steps changes every term by one sign, (−1)^(Σ m_i m_j) over the pairs of steps exchanged at each node,
which the plan computes: `fast_value` **equals** `Contact.value`. An orbit sum is |Stab| × (one image per coset of the
stabilizer), or zero when the stabilizer acts with a sign (V(gs) = χ(s) V(g), χ read once at a point where V(1) ≠ 0 and
kept): `fast_orbit_sum` **equals** `Contact.orbit_sum` for the same representative. Two different representatives of an
orbit give orbit sums that differ by a sign, so `ranks.jl` block files written with `--fast`, `--stream` or `--orbits`
carry a checksum of the representatives and `--merge` refuses to mix checksums.

Memory per process, besides the Julia runtime (0.45–0.6 GB with `Sugra.jl` loaded): per point, the minors (nodes² × 256
`Int64`, at most 0.5 MB) and, for ε classes, the determinant table of binomial(vectors, 11) `UInt32` (hCCCCC 1.35 M
entries, 5 MB; CCCCCCC 21.5 M entries, 86 MB; reused between points); per orbit, the coset representatives
(|G|/|Stab| `UInt16`, in all as many as labelled patterns: 79.5 million, 159 MB, for CCCCCCC with ε; built in 52 s). Measured for CCCCCCC with ε: 1.1 GB peak per process with plans, cosets and determinant table. The two hash tables of states hold at most a few 10⁵
entries.

Cost per point, one core, here (2026-12-06; `Contact` in brackets): hhhCC 0.01 s (0.5 s), hCCCC nd 2 0.3 s (12 s),
hhCCC nd 1 ε 3.1 s (~2 min), CCCCC nd 3 ε 107 s (~11 min), hhCCCC 0.24 s (13 s), hCCCCC nd 1 ε 640 s, hCCCCCC 6.0 s
(93 s), CCCCCCCC 151 s. CCCCCCC nd 1 ε: about 37 h per point (extrapolated from 40 orbits with the
prototype of this evaluator, 2026-12-05): a cluster job of many blocks, or fewer kinematic dimensions.

Usage: `julia ranks.jl <legs> <nd> [eps] --fast [--orbits FILE] [--points N | --block B ...]`. With `--fast` (or
`--stream`) the representatives come from `--orbits FILE`, else from `orbits/<class>.txt`, else from the stream; without
these options `ranks.jl` behaves as before. `julia ranks.jl <legs> <nd> [eps] --save-orbits --stream` writes
`orbits/<class>.txt` by streaming.

## Files

| file | what it is |
|---|---|
| `Contact.jl` | `Fp`, pattern enumeration, Bose group and orbits, pattern values, rank mod $`p`$ |
| `fourpoint.jl` | driver: `julia fourpoint.jl [hhhh hhCC CCCC hCCC] [--points N] [--seed S]`; prints the ranks and, as `COEF` lines, the rational coefficients of $`stu\,M_\text{tree}`$ in the basis of the first independent orbits. Another prime: `CONTACT_PRIME=2147483587 julia fourpoint.jl ...` (the project's second prime; it must be 3 mod 4 wherever a closed space is built) |
| `ranks.jl` | rank of the contact amplitudes of any class: `julia ranks.jl <legs> <nd> [eps] [--points N] [--seed S]`, e.g. `julia ranks.jl hhhCC 0 --points 80`; options `--fast`, `--stream`, `--orbits FILE` (the fast path, above); `--dk K` (block mode and `--merge`): momenta in a K-dimensional subspace, files tagged `_dkK`; `--merge --save-pivots [--pivots DIR]`: when the rank is saturated, writes the independent orbits (pivot columns of the orbit sums, the first orbits independent of those before them) and the orbit count to `DIR/<class>.txt` (default `../output/pivots/`), the pivot file that `../eight/inputs.jl` reads; with `--orbits FILE` the blocks were computed on the orbits of FILE (e.g. a list of independent orbits) and are mapped to the order of the class (`orbits/<class>.txt`, else the enumeration) |
| `Stream.jl` | orbit representatives by streaming enumeration (memory per orbit): `stream_orbits`, `stream_patterns`, `canonical_word` |
| `FastVal.jl` | the fast evaluator: `fast_tables` (per point), `fast_plan`, `fast_value` (= `Contact.value`), `orbit_plan`, `fast_orbit_sum` (= `Contact.orbit_sum`) |
| `pps.jl`, `pps_data.jl` | the four-point terms of Peeters–Plefka–Stern (hep-th/0507178), bases (A.2), (A.5) and brackets (3.2), (3.3) parsed from the arXiv source, evaluated on the linearized fields and compared with $`stu\,M_\text{tree}`$: `julia pps.jl [--points N] [--seed S]` |
| `lowpoint.jl` | claims of the counting arguments (PASS/FAIL lines): (3,1,1) `hhhC` nd 1 has no four-point contact amplitude (no contraction without ε; with ε every Bose-symmetrized orbit sum is zero), controls (unsymmetrized values non-zero, non-zero rank without F↔F̄, (1,3,3) rank 5); no eight-derivative three-point contact amplitude, on three-point kinematics built in $`\mathbb F_p`$ (controls: `hhh` nd 0 and `hCC` nd 0 rank 1): `julia lowpoint.jl [--points N] [--control-points M] [--skip-control]` (2026-12-14) |
| `orbits/` | stored orbit representatives (`ranks.jl --save-orbits`) of the six-field classes hhCCCC (402), CCCCCC nd 2 (1427), hCCCCC nd 1 with ε (21 017; its 4.1 million labelled patterns take 5.9 GB to enumerate, so tasks read this file). Per point, one core, 0.56 GB: hhCCCC 13 s, CCCCCC 237 s. Written by streaming (`--save-orbits --stream`, 2026-12-06): hCCCCCC (426 orbits of 365 133 patterns), CCCCCCCC (240 of 3 535 448), CCCCCCC nd 1 with ε (20 250 of 79 480 408). `CCCCCCC_nd1_eps_piv260.txt`: the 260 independent orbits of (0,7,1), the lines of the stored file selected by the pivot file of the class lists their indices in `CCCCCCC_nd1_eps.txt` (`ranks.jl --merge --save-pivots --orbits` on blocks of these orbits writes it) |
| `test_contact.jl` | regression claims (11, 38 s) |
| `test_fast.jl` | regression claims of the fast path and of the pivot files (21, about 11 min, 1.2 GB peak) |

## Checks (`test_contact.jl`)

- C1, C2: field arithmetic and determinants mod $`p`$ against exact rationals.
- C3, C3b: a ring of four 2-forms and a ring of four 4-forms (two index pairs per link) against dense contractions at
  random rational vectors in $`D=11`$: equal up to the predicted factor ($`\pm1`$, $`2!^4`$), the same at every point.
- C4: $`\epsilon_{11}`$ contracted with two 4-forms, a 2-form and a momentum is the $`11\times11`$ determinant.
- C5: four gravitons: 2019 patterns, 23 orbits, rank 6; $`stu\,M_\text{tree}`$ in the span; control $`s^2tu\,M_\text{tree}`$
  outside.
- C6: the brackets of Peeters–Plefka–Stern (3.2) and (3.3) equal $`-12`$ and $`-72`$ times $`stu\,M_\text{tree}`$ for $`hhCC`$ and
  $`CCCC`$; control: one coefficient changed, the ratio is no longer constant.

## Checks (`test_fast.jl`)

All comparisons exact (mod $`p`$); each group has a control that must fail.

- S1: for hhhh, hhCC nd 2, CCCC nd 4, hCCC nd 3 ε, hhhCC, hhCCC nd 1 ε, hhCCCC the stream is `enumerate_patterns`
  pattern by pattern, its orbits are those of `orbit_representatives` (as sets of canonical words), and the orbit sizes add
  up to the labelled count. S2: hhCCCC against `orbits/hhCCCC_nd0.txt`; control S2c: with the subgroup without
  $`F\leftrightarrow\bar F`$ the orbits differ. S3: hCCCCC nd 1 ε (4 078 700 / 21 017) against the stored file written by
  enumeration. S4: the seven- and eight-field orbit files are reproduced line by line.
- F1: `fast_value == Contact.value` on samples of CCCC nd 4, hCCC ε, hhCCCC, hCCCCC ε, hCCCCCC and CCCCCCC ε, at random
  Bose images and two points; controls: without the reordering sign (F1a), with one polarization vector perturbed
  (F1b), with two legs exchanged in the data (F1c), they disagree.
- O1: `fast_orbit_sum == Contact.orbit_sum` on all orbits of hhhCC (two points, the character kept from the first), hCCC ε,
  hhCCCC and on samples of hCCCCC ε and hCCCCCC, including orbits whose stabilizer acts with a sign; control O1c: the coset
  sum without the character is wrong on those.
- R1: the columns of `ranks.jl` with and without `--fast` are identical. R2–R5: ranks with `--fast`, saturated (the same on
  the first half of the points): hhhCC 30, hCCCC nd 2 147, hhCCC nd 1 ε 42, hhCCCC 120; control R2c: on too few points the
  saturation test fails. R6: two `--fast` block files merge to the rank; a block of the original driver (other
  representatives) is refused. R7: with momenta in three dimensions (`--dk 3`) hhhCC has rank 29 (one contact term
  lost), and the general-kinematics blocks in the same directory, kept apart by the file tag `_dk3`, still give 30. R8: `--merge --save-pivots` writes the orbit count and 30 orbits of rank 30, each the first independent of those before it (control: the last replaced by an earlier orbit, rank 29); R8b: blocks on the orbits of a file with only those 30 (`--orbits`) give the same pivot file (control: merged with another orbit file they are refused).
