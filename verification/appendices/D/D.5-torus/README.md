# D.5 Selection rules on tori: the charge window and rank accounting

Anchors: `sec:W4-torus` (Appendix D.5), `eq:W4-window4d` (D.1), `eq:W4-window` (D.2), `tab:W4-71` (Table 8, Appendix D.1). The numbers in parentheses are those of the present build of the paper and may change with pagination. The TeX labels are stable.

**Claim.** On $`T^3`$ the eight-dimensional R-symmetry charge of an $`n`$-point eight-derivative amplitude lies in the window `eq:W4-window`, $`\lvert q\rvert \le4(n-4)`$ with $`q\equiv0\bmod4`$. At eight points on $`T^7`$ the independent computation tests thirteen amplitudes outside the window, one with $`q=24`$ and twelve with $`q=20`$, and one allowed amplitude with $`q=12`$. At seven and eight points, on states of the scalars of $`T^3`$, the contact amplitudes of $`\mathcal L_{(1,6,0)}`$ and of $`\mathcal L_{(0,8,0)}`$ each have rank one and are proportional to the values of these couplings on Freund–Rubin backgrounds. Counting the additional constraints that the thirteen cancellations impose requires the rank of their contact amplitudes together with the rows of `tab:W4-71`.

**Coverage.**
- *Full:* the charge bookkeeping of the eight-point states, and the rank accounting needed to count constraints (`test_rankacct.py`).
- *Partial:* for $`\mathcal L_{(0,8,0)}`$ on three-form states with internal polarizations, the bound on the rank by orbits of perfect matchings and the proportionality of the $`\tau`$ row to the Freund–Rubin values (`test_tau_sector.jl`). Only a short run of it was repeated in the public copy.
- *Not covered:* the residuals of the thirteen eight-point amplitudes and their rank (no rows are supplied), the seven-point statements of D.5, and the counts 47, 20, 27 and 16 on $`T^7`$. See *Limits*.

## Commands

Run the commands from `verification/`. `test_rankacct.py` uses the Python standard library only (Python 3.9 or later) and does not read the action, so it needs no setup. `test_tau_sector.jl` needs Julia 1.12 (standard library only) and the contact-amplitude code of the public repository in `../code/contact/` and `../code/sugra/`, next to this directory. It does not read the action either. Times and peak memory were measured on one core under `nice -n 19`, with other jobs running on the machine.

**First result (3 s, 16 MB).** The exact rank accounting:

```sh
.venv/bin/python -E -s -B scripts/torus/test_rankacct.py           # 30 claims, 3 s, 16 MB
```

**Slow and optional (about 22 min, 0.62 GB).** The matching bound and the Freund–Rubin proportionality for $`G^8`$:

```sh
OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 julia scripts/torus/test_tau_sector.jl     # 8 claims
```

One scenario can be run on its own, for example the $`\tau^8`$ content with the Freund–Rubin column:

```sh
OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 julia scripts/torus/tau_sector.jl same --points 6 --dk 4 --fr
```

The scenarios are listed in the header of `tau_sector.jl`. All arithmetic is exact: rationals and Gaussian rationals in `rankacct.py`, integers modulo $`p=2^{31}-1`$ in `tau_sector.jl`. Each claim prints one `PASS` or `FAIL` line. Both programs end with `<passed>/<total> PASS` and exit with status 1 if a claim fails. Neither writes a file.

## What is computed, step by step

The first input of `test_rankacct.py` is the charge assignment of the paper ($`\tau,\bar\tau`$: $`\pm4`$; vectors and self-dual three-forms: $`\pm2`$; graviton: 0). The charge 2 of the states written `dbl` follows from the totals: $`6q+8=20`$. The test uses synthetic rows with small random integer entries. Its last independent output is the statement that rank, increment and overlap are different numbers, and which of them counts new constraints. The first input of `tau_sector.jl` is the list of 240 orbit sums of eight three-forms with no derivative of the four-form, the class $`(0,8,0)`$ (rank 147 at generic kinematics), from `../code/contact/`. Its last independent output is the rank of these sums on chosen polarizations and momenta. Neither program evaluates the action, so their results hold for any coefficients of the class.

| step | class | program, claims | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| 1. Charge window at $`n=8`$ | formula | `test_rankacct.py`, section 1 (4 claims) | charges of $`\tau^7\bar\tau`$, $`\mathrm{dbl}^6\tau^2`$, $`\mathrm{dbl}^4\overline{\mathrm{dbl}}{}^2\tau^2`$ | $`q=24`$, $`20`$ forbidden by $`\lvert q\rvert\le16`$ (the congruence holds); $`q=12`$ allowed; 13 forbidden states | `eq:W4-window`, D.5 | exact | at $`n=9`$ the bound is 20; $`q=22`$ fails the congruence instead |
| 2. Complex rows on real couplings | formula | section 2 (6 claims) | synthetic rows over $`\mathbb Q(i)`$ | 13 complex rows give at most 26 real conditions, and 13 if every row has a common phase; rows that are a complex function times one real vector carry one condition; 19 real conditions need at least six rows with two independent real components | — | exact | 5 generic and 8 common-phase rows give 18; one more generic row gives 20 |
| 3. Invariances | formula | section 3 (5 claims) | the same rows | complex conjugation, duplication and rephasing add no condition | — | exact | dropping the imaginary parts loses conditions |
| 4. Baselines | formula | section 4 (5 claims) | synthetic baselines of rank 11 | the increment over a baseline depends on the overlap (14 or 17 for two baselines of the same rank); two subspaces of equal dimension need not coincide; pivot witnesses | — | exact | $`\operatorname{rank}A-\operatorname{rank}B`$ is not the increment |
| 5. Change of basis | formula | section 5 (2 claims) | a random invertible $`30\times30`$ matrix | ranks, overlap and increment are basis independent when rows and baseline share one basis | — | exact | changing the basis of one of them destroys the overlap |
| 6. Nuisance columns | formula | section 6 (4 claims) | rows with target and nuisance columns ($`G^8`$ and $`G^6R`$, say) | the number of target combinations fixed by mixed rows depends on how much of the nuisance the baseline fixes (0, 1 or 4 for the same four rows) | — | exact | pure target rows give 4 whatever the baseline |
| 7. Orbits of perfect matchings | formula | section 7 (4 claims) | multiplicities of identical species among eight legs | 105 matchings; orbits 1, 1, 2, 6, 17, 105 for $`\tau^8`$, $`\tau^7\bar\tau`$, $`\mathrm{dbl}^6\tau^2`$, $`\mathrm{dbl}^4\overline{\mathrm{dbl}}{}^2\tau^2`$, four pairs, eight distinct legs; under (M1)–(M3) the 13 states give at most $`1+2=3`$ complex, 6 real conditions on $`G^8`$ | — | exact | six distinct charge-2 species: 60 orbits |
| 8. $`G^8`$ on internal polarizations | formula (orbit sums of the class) | `test_tau_sector.jl` (8 claims) | the 240 orbit sums of $`(0,8,0)`$ from `../code/contact/` | rank 1 for $`\tau^8`$ with momenta in 4 and in 8 dimensions, and for contents 7+1; rank 2 for 6+2; rank 5 for four pairs | step 7 (the bound) | exact mod $`p`$ | an external polarization index gives rank above 2 |
| 9. The $`\tau`$ row and Freund–Rubin | formula | `test_tau_sector.jl`, claim 2; `tau_sector.jl --fr` | step 8, plus the orbit sums at the formal point where every momentum is the same unit timelike vector | the rank stays 1 when the Freund–Rubin column is added, and the supports agree | D.5: proportional to the Freund–Rubin values | exact mod $`p`$ | `--frcontrol`: the Freund–Rubin column of another content raises the rank to 2 |

The assumptions of the matching bound (step 7) are: (M1) every leg's three-form polarization has only indices along the torus and the momenta are orthogonal to it; (M2) the states of one content share their polarizations and differ only in the momenta; (M3) the rows are the $`G^8`$ contact amplitudes alone, not rows over $`G^8`$ and $`G^6R`$ together. Under (M1) each $`G_i=\mathrm i\,k_i\wedge c_i`$ carries one external index, so in a contraction without $`\epsilon`$ the momenta pair into a perfect matching and the amplitude is $`\sum_m\ell_m\prod_{(ij)\in m}k_i\!\cdot\!k_j`$ with $`\ell_m`$ independent of the momenta. Exchanging legs with the same polarization permutes the matchings, so the rows of one content span at most as many directions as there are orbits. The value 19 in steps 2 and 7 is used only to illustrate the accounting: it is not a number of the paper.

## Expected output

`test_rankacct.py` prints 30 `PASS` lines and ends with

```
PASS  bound for the 13 forbidden states under the stated assumptions (M1)-(M3): complex rank <= 1 + 2 = 3, real rank <= 6 < 19
PASS  control: with six different charge-2 species the bound is no longer below 19 (dbl content not fixed by the label)

30/30 PASS
```

`test_tau_sector.jl` prints, for each scenario, the number of orbits (240), the non-zero orbit sums per point and a line `RESULT scenario ... rank r on N points, rank r' on the first N/2`. With `--fr` it adds `FR: ... rank with the FR column 1 (without 1)` and `support of point 1 equals support of FR: true`. It ends with `8/8 PASS`. The run of `same --points 6 --dk 4 --fr` alone prints `rank 1 on 6 points, rank 1 on the first 3`.

## Limits

- **No rows of the independent computation are supplied.** The residuals quoted in D.5 ($`9.5\times10^{-13}`$ to $`1.8\times10^{-8}`$, the response to a one per cent change of $`\mathcal L_{(0,8,0)}`$, $`2.4\times10^{-5}`$ for the allowed amplitude) are those of the independent computation and are not reproduced here. `test_rankacct.py` checks the bookkeeping that such rows would go through, on synthetic rows. It does not reconstruct the rows and says nothing about their rank. This is why the paper does not add the eight-point tests on $`T^7`$ to `tab:W4-71`.
- **The matching bound needs (M1)–(M3).** It fails for polarizations with an index along the momenta (the control of step 8), and it is not informative if the six charge-2 legs are different states (60 orbits). It concerns $`\mathcal L_{(0,8,0)}`$ alone. The seven-point statement for $`\mathcal L_{(1,6,0)}`$, the vanishing seven-point amplitude of seven scalars $`\tau`$, the counts 47, 20, 27 and 16 of the seven-point rules on $`T^7`$, and the six-point test on $`T^8`$ are not covered by any program here.
- **Proportionality to the Freund–Rubin values** is shown for $`\tau^8`$ on one coordinate three-cycle (the three-form part of $`\tau=A_{89y}+\mathrm i\,\mathrm{Vol}`$). It identifies the direction of the couplings that the $`\tau`$ amplitudes test with the combination that enters $`a_0`$ of `sec:holo-FR`. The value of that combination for the action is checked in Section 4.1 (`../../../04-holography/4.1-freund-rubin/README.md`, `scripts/flux/fr_split.py`).
- **Validation.** `test_rankacct.py` was rerun in full in a clean public copy (30/30, 3.3 s, 16 MB), and a copy with the bound of the window changed from $`4(n-4)`$ to $`4(n-3)`$ fails the first claim. `test_tau_sector.jl` (8/8 in 1301 s, 0.62 GB) has only its original record. In the public copy, `tau_sector.jl` loaded the contact code from `../code/contact/` in 1.2 s and two short runs in one process (60 s, 0.69 GB) gave claims 1, 2 and 4 at reduced size: `same --points 2 --dk 4 --fr` has rank 1 on 2 points, rank 1 with the Freund–Rubin column, and the same support (169 of 240 orbit sums non-zero); the control `same --points 1 --dk 4 --fr --frcontrol` raises the rank to 2. The full test uses 6 points for claims 1 and 2.
