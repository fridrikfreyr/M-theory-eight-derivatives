# D.6 No force between intersecting M2-branes: pointwise and integrated conditions

Anchor: `sec:W4-branes` (Appendix D.6), the paragraphs on intersecting M2-branes, and the row "intersecting M2-branes" of `tab:W4-71` (Table 8, Appendix D.1). The numbers in parentheses are those of the present build of the paper and may change with pagination. The TeX labels are stable.

**Claim.** Take two orthogonal stacks of M2-branes, each smeared over the two spatial directions of the other, with harmonic functions $`H_i=1+\sum_aq_{ia}/\lvert y-y_{ia}\rvert ^4`$ on the common transverse $`\mathbb R^6`$. With the couplings with fewer fields fixed, the $`G^6R`$ and $`G^8`$ terms span seventeen densities on this family, two independent combinations of which are total derivatives. The interaction energies of 43 configurations with collinear centres have rank fifteen. After the rows and columns are normalized, the last retained singular value is $`3.0\times10^{-10}`$ and the next is $`4\times10^{-29}`$. The pointwise condition therefore has rank fifteen as well, and the integrated and pointwise conditions constrain the same combinations on this family. On $`G^8`$ alone the rank is six, and parallel pairs probe a single combination.

**Coverage.**
- *Full:* every statement of the claim above, from the operator files of the action (check 3), the supplied coupling matrix and the supplied integrals.
- *Not covered:* that the action satisfies these conditions, the M2- and M5-brane, dissolved-brane and Calabi–Yau statements of D.6, and the independence of the five $`G^8`$ combinations from the other rows of `tab:W4-71`. See *Limits*.

## Commands

Run from `verification/`, after the setup of `../../../README.md` (`python3 setup_action.py`). You need Python 3.9 or later with NumPy and mpmath (tested: CPython 3.9.6, NumPy 2.0.2, mpmath 1.3.0). Drop `-s` if the packages are installed in the user site. The time and peak memory were measured on one core under `nice -n 19`, with other jobs running on the machine.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/noforce/check_noforce.py          # 17 checks, 57 s, 0.43 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/noforce/check_noforce.py --fast   # without check 3, about 0.1 GB
```

The first run of the original record took 95 s on a more heavily loaded machine. Each check prints one `PASS` or `FAIL` line with its residual or ranks in brackets, and the program ends with `17/17 PASS, <time> s`. It exits with status 1 if a check fails. The program reads `input/action/g160.txt` and `g080.txt` (check 3 only, after checking `input/action/`) and the two files of `../../../data/R8/` (after checking their SHA-256). It writes nothing.

The parts can also be run alone: `scripts/noforce/pointwise.py` (the pointwise quotient modulo one prime) and `scripts/noforce/integrated.py` (the ranks of the integrated rows, with all singular values printed).

## What is computed, step by step

The first inputs are the background (the metric and $`C`$ of the smeared intersection, in `branes.py`), the operator files of $`\mathcal L_{(1,6,0)}`$ and $`\mathcal L_{(0,8,0)}`$, the supplied coupling matrix (319 rows over the 51 invariants) and the supplied integrals (43 configurations). The last independently computed quantities are $`\dim K_\text{div}=20`$, the pointwise rank 15 and the singular values of the integrated rows.

On this background every eight-derivative density is $`\sum_sc_s\,H_1^{-1-n_1(s)}H_2^{-1-n_2(s)}\,s(u,v,A,B)`$, with $`u=\partial H_1`$, $`v=\partial H_2`$, $`A=\partial\partial H_1`$, $`B=\partial\partial H_2`$ and $`n_k(s)`$ the number of factors of $`s`$ built from $`H_k`$. This follows from the scaling of the solution. $`\mathcal L_{(1,6,0)}`$ and $`\mathcal L_{(0,8,0)}`$ contain at most one curvature and no $`\nabla G_4`$, so $`s`$ runs over 51 invariants with at most one second derivative (`structures51.txt`). The parity-odd classes and $`A_3\wedge X_8`$ vanish on the background by its reflection symmetries (an argument, not a computation here). The lower classes, with fixed coefficients, only add an inhomogeneous term, which does not enter the ranks.

| step | class | check (in printed order) | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| 1. The background | formula | checks 1–2 | `branes.py`: smeared $`\mathrm{M2}\perp\mathrm{M2}`$, isolated M2 and M5 at a point, exact jets | the eleven-dimensional field equations (`scripts/fourd/geometry.py`) | vanish | exact (rational) | a second derivative with a trace violates them on all three |
| 2. A divergence by hand | formula | checks 3–4 | $`D_i\big(H_1^{-8}H_2^{-1}u_i(u\!\cdot\!u)^3\big)`$ | $`-8(u\!\cdot\!u)^4+6(uAu)(u\!\cdot\!u)^2-(u\!\cdot\!u)^3(u\!\cdot\!v)`$ at 5 points | — | exact mod $`2^{31}-1`$ | 7 in place of 6 |
| 3. The coupling matrix | action, then replay | checks 5–6 | `input/action/g160.txt`, `g080.txt` (319 monomials), evaluated by `scripts/fourd/evaluate.py` at a jet point and a prime (699733) not used in the fit | each monomial equals its row of `data/R8/coupling_structures.txt` on the 51 invariants | — | exact mod $`p`$ | one entry changed by 1, in each class |
| 4. Pointwise quotient | formula, on the supplied matrix | checks 7–8 | the 202 currents of derivative order 7 built from $`u,v,A,B`$; 400 harmonic jet points at two primes, rational reconstruction | $`\dim K_\text{div}=20`$; image of the couplings $`S_V`$ of dimension 17, 2 of it in $`K_\text{div}`$; pointwise rank 15; $`G^6R`$ alone 15, $`G^8`$ alone 6 | D.6: seventeen densities, two total derivatives, at most fifteen conditions | exact | the hand divergence with 7 is not in $`K_\text{div}`$ |
| 5. Integrals of divergences | replay of supplied integrals | checks 9–10 | `data/R8/integrals.txt`; step 4 | every element of $`K_\text{div}`$ and the hand divergence integrates to zero on every configuration: largest relative value $`5.9\times10^{-29}`$ | — | $`10^{-25}`$ | the hand divergence with 7: $`0.077`$ |
| 6. Ranks of the interaction rows | replay of supplied integrals | checks 11–12 | interaction rows $`\ell_c=I(c)-\sum_aI(\text{centre }a)`$, 36 rows; 50-digit SVD after normalizing rows and columns; rank at the largest gap, accepted only if the dropped side is below $`10^{-25}`$ | rank 15 on $`S_V`$ (last kept $`2.99\times10^{-10}`$, next $`4.06\times10^{-29}`$); 15 on the $`G^6R`$ image; 6 on the $`G^8`$ image; 5 on the five $`G^8`$ directions with zero coefficient of $`(u\!\cdot\!u)^4`$ | D.6: rank fifteen, $`3.0\times10^{-10}`$ and $`4\times10^{-29}`$; six on $`G^8`$ | gap of $`10^{10}`$ | — |
| 7. Total-derivative couplings | replay | checks 13–14 | $`S_V\cap K_\text{div}`$ (dimension 2, exact rationals) | zero interaction energy, relative $`4.4\times10^{-29}`$ | — | $`10^{-25}`$ | adding one $`G^8`$ monomial gives relative energy of order one |
| 8. Parallel pairs | replay | check 15 | the three configurations with two centres of the same stack | rank 1 on the $`G^8`$ image | D.6: parallel pairs probe a single combination | as step 6 | — |
| 9. Quadrature | formula and replay | checks 16–17 | the single-centre integrals in `data/R8/integrals.txt` | $`\int H^{-9}(u\!\cdot\!u)^4=\pi^3\,4^7B(\tfrac{17}2,\tfrac12)\,q^{-1/2}`$ for three charges, to $`5\times10^{-43}`$ | closed form | $`10^{-30}`$ | the exponent $`-\tfrac14`$ misses by 0.2 |

**Integrated against pointwise.** Steps 1–4 are pointwise: they hold at each point of the harmonic jets, modulo total derivatives, and do not use the integrals. Steps 5–9 use the supplied integrals. The interaction energy at fixed charges is $`E_1=-\int\sqrt{-g}\,L_8`$ on the uncorrected solution, so the integrated condition is that every interaction row vanishes on the couplings. If the pointwise condition holds and the surface terms vanish, every interaction row vanishes, so the integrated rank is at most the pointwise rank, 15. The integrals of step 6 reach 15. Hence the two conditions constrain the same fifteen combinations on this family. In particular the integrated condition fixes all five $`G^8`$ directions with zero single-brane coefficient: the rank on them is 5 (step 6), with smallest singular value $`1.6\times10^{-5}`$ and nothing dropped. The single-brane direction itself is reached by the parallel pairs (step 8). Adding the single-centre rows, the condition that the energy equals the uncorrected central charge, leaves the rank on $`S_V`$ at 15.

## Regenerating the supplied data (optional, not run in the default path)

The two files of `../../../data/R8/` can be regenerated with the programs in `scripts/noforce/`. Both outputs go to `runs/R8/` and can then be compared with the supplied files.

```sh
# operator values: one line per point and prime; about one core-hour in total
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B -u scripts/noforce/points.py --class g160 --points 1-64 --primes P1,P2,P3,P4 > runs/R8/g160.log
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B -u scripts/noforce/points.py --class g080 --points 1-24 --primes P1,P2,P3,P4 > runs/R8/g080.log
.venv/bin/python -E -s -B scripts/noforce/fit.py runs/R8/g160.log runs/R8/g080.log --out coupling_structures.txt   # writes runs/R8/coupling_structures.txt
# integrals: one configuration per line, "label f:z:q f:z:q ...", as in the CONFIG lines of data/R8/integrals.txt
julia --project=scripts/noforce scripts/noforce/integrate.jl runs/R8/conf.txt 1/16 > runs/R8/int.log           # 1-3 min per configuration, 0.3 GB
.venv/bin/python -E -s -B scripts/noforce/integrated.py runs/R8/int.log --merge "runs/R8/conf*.txt" integrals.txt  # writes runs/R8/integrals.txt
julia --project=scripts/noforce scripts/noforce/integrate.jl --selftest                                         # single centre against the closed form, 22 s
```

`P1,...,P4` are four primes $`p\equiv1\bmod4`$ below 700000 (the evaluator's range), different from 699733, which check 3 uses as a fresh prime. `mkdir -p runs/R8` first. `integrate.jl` needs Julia 1.12 with `Printf` (`scripts/noforce/Project.toml`). The self-test prints the relative error of the single-centre integral at $`h=1/4,\dots,1/32`$, ending with $`4.963\times10^{-43}`$, the value check 16 finds in the supplied file.

## Limits

- **Hypotheses.** The statement holds on the smeared family, under the assumptions stated in D.6: the smeared solutions admit first-order perturbation theory at fixed charges, and the surface terms vanish at infinity and down the singular throats. Only the integrated rank on the 43 sampled configurations is computed. The upper bound by the pointwise rank uses those assumptions.
- **Not checked here.** No program here evaluates the complete action, with the lower classes, on these backgrounds, so the statement that the action satisfies the no-force conditions is not checked. Nor are the M2- and M5-brane conditions, the M2-branes dissolved in M5-branes (three combinations with $`\mathcal L_{(0,7,1)}`$), the two further configurations, or the Calabi–Yau fourfold condition. Check 15 shows rank 1 for the parallel pairs on the $`G^8`$ image. It does not show that this combination is the one tested on $`T^3`$; that identification rests on the single-brane scaling and on D.5 (`../D.5-torus/README.md`). The count 5 of `tab:W4-71` is an increment over the rows above it in the table. Here only the rank on the five directions is computed, not their independence from the Calabi–Yau rows.
- **The quotient $`K_\text{div}`$** uses currents built from first and second derivatives of $`H_k`$. A larger space of currents could only lower the pointwise rank. The integrated rank 15 shows that it does not on $`S_V`$.
- **The `ACC` lines** of `integrals.txt` are not read by `integrated.py`, which reads the step comparison only from raw `integrate.jl` logs. The convergence of the supplied values rests on the record in `../../../data/R8/README.md` and on check 16.
- **Validation.** `check_noforce.py` was rerun in full in a clean public copy (17/17, 57 s, 0.43 GB). Both data files are refused when one byte is changed. `structures51.txt` equals the export of `structures.py`, and the Julia self-test was rerun. The regeneration of the data was not rerun, because it exceeds the test budget.
