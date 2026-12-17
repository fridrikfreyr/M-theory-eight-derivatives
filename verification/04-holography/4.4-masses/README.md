# 4.4 Deformations of ABJM theory: real masses and the uplift

Paper: Section 4.4 (`sec:holo-def`), equations (4.17) `eq:W2-BDelta` and (4.18) `eq:W2-Bmass` and the two unnumbered displays after them ($`\delta F_{S^3}/\sqrt{N/2}=-\pi J\mathcal B`$ and $`J\mathcal B`$ on the line $`(c,c,0)`$), and Appendix E.6 (`app:W2-tests`), paragraph *Supersymmetric saddles and real masses*, from "For the one-scalar solution" to the end. Appendix E.5 (`app:W2-transgression`) is not covered; see *Not covered*. Printed equation numbers are those of the present build and may move with pagination. The TeX labels are stable.

**What this guide covers.** The free energy on the sphere at first order in the real masses, on two lines in the parameters $`(c_1,c_2,c_3)`$ of the Euclidean solutions of Freedman and Pufu [1302.7310]:

- the predicted series, which follows from the conjectured Airy constants [2210.09318];
- the two eleven-dimensional uplifts on which the eight-derivative action is evaluated: the one-scalar line $`(c,0,0)`$ [hep-th/9910252, 2304.12340] and the line $`(c,c,0)`$ [1606.06954];
- the comparison of the integrated gravity record on $`(c,0,0)`$ with the prediction;
- the arithmetic of the printed numbers.

The integral of the action over the one-scalar uplift is supplied as a record. No program in this release recomputes it from the action. See *What is supplied and what is computed*.

Coverage: **partial**. See *Not covered* at the end.

## Setup

Work in `verification/`, the parent of this directory's parent. The programs need SymPy, mpmath and NumPy (see `../../README.md`, *Requirements*). Only `check_record.py` and part A of `check_aggp.py` read `input/action/`. For those two, run `python3 setup_action.py` once first. No program writes anything, except `series.py --write`, which writes `runs/R6/prediction_cc0.json`. Each program runs in its own process:

```sh
OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/masses/<program>.py
```

Drop `-s` if the packages are installed in the user site rather than in a virtual environment.

**Supplied inputs** (`data/R6/`, read only after their SHA-256 is checked, by `scripts/masses/r6data.py`):

| file | content | SHA-256 |
|---|---|---|
| `prediction_cc0.json` | the predicted coefficients of $`c^{2j}`$, $`j\le6`$, of $`\delta F/n`$ with $`n=\sqrt{N/2}`$: exact values of $`J\mathcal B`$ on $`(c,c,0)`$, floats of $`-\pi J\mathcal B`$ on both lines, and the two alternatives of part D of `series.py`. Written by `series.py --write`, which reproduces it byte for byte (see below) | `2b4b1c99afcb8f0730e5d14edb90f0e2b0337d52c10728e080c6bf7880353131` |
| `c00_gravity.json` | the integrated gravity record along $`(c,0,0)`$. Contents: $`[c^n]\,\delta F/n`$ for $`n=4,6,8`$, uncertainty, the difference between the two quadrature rules, odd orders, and per-class integrals for both rules, $`n=0,\dots,8`$, with the 17 weights. Units, precision and the uncertainty rule are stated in the file | `0f44ba7904be9906721440e91165bd9e2cb679462f81df8d09ba68233ef09e2b` |

## The checks

| step | class | entry point | first input | last independent output | reference value (used after the calculation) | tolerance | control |
|---|---|---|---|---|---|---|---|
| predicted series | formula | `scripts/masses/series.py` (26 claims) | FP map $`c_a\to\Delta_a`$ (their eqs. RGeneral, deltaalpha with $`n=\frac12`$, JFinal); $`\mathcal C`$, $`\mathcal B`$, $`\mathfrak b_1`$ of `eq:W2-BDelta` at $`b=1`$, $`k=1`$ | $`16\prod\Delta_a=J^2`$; R-charges on both lines; $`(1-c^2)\mathcal B`$ of `eq:W2-Bmass`; $`J\mathcal B=\frac{c^4-2c^2-23}{24}+\frac{4}{3(1-c^2)}`$; coefficients $`\frac23`$ ($`c^{\ge4}`$, line $`(c,0,0)`$) and $`\frac43`$ ($`c^{\ge6}`$, line $`(c,c,0)`$) | — | exact (SymPy) | $`n=\frac13`$ in deltaalpha; $`\frac15\sum\Delta^2`$ in $`\mathfrak b_1`$; $`e_3`$ dropped (gives $`-45.03`$ at $`c^6`$) |
| the frozen prediction | formula | `series.py --write` | as above | `runs/R6/prediction_cc0.json` | `data/R6/prediction_cc0.json` | byte-identical (`cmp`) | — |
| $`(c,0,0)`$ uplift | geometry (formula) | `scripts/masses/cc0/so4_point.py` (subset, 13 claims); `check_so4.py` (22 claims) | metric and $`A_3`$ of 2304.12340 App. C, in the frame of `so4.py` | field equations at finite $`c`$ to $`10^{-30}`$ (40 digits); $`\mathrm{tr}R^2=\mathrm{tr}R^4=X_8=0`$ pointwise; dictionary with Cvetič–Lü–Pope and the FP parameter: $`(z,\tilde z)=(0,-c_Gu)`$, so $`\lvert c_1\rvert=\lvert c_G\rvert`$ and $`\Delta_1-\frac12=c/2`$ | the round $`\mathrm{AdS}_4\times S^7`$ values | $`10^{-35}`$ (round limit), $`10^{-30}`$ (finite $`c`$); exact (dictionary) | opposite orientation fails Maxwell; real axion; $`\chi=0`$; in `check_so4.py` also $`\kappa=1`$ and a random curvature tensor |
| $`(c,c,0)`$ uplift | geometry (formula) | `scripts/masses/cc0/aggp_point.py` (subset, 6 claims); `check_aggp.py` (19 claims) | the $`\mathrm{U}(1)^4`$ uplift of STU supergravity, 1606.06954v1 eqs. d11metricans … Gdef, **with one printed term corrected**: in $`A_{\alpha67}`$ the last $`\mathrm d\alpha_3`$ is $`\mathrm d\alpha_2`$ | FP's $`(c,c,0)`$ solution ($`\tilde z_1=\tilde z_2=cu`$, $`z_3=-c^2u`$) solves the field equations to $`10^{-11}`$; Killing-spinor integrability kernel 4 (32 on $`\mathrm{AdS}_4\times S^7`$) | — | $`10^{-11}`$ (jets by finite differences at 50 digits, tensors in complex128); kernel: singular values below $`10^{-9}`$, gap above $`3\times10^{-2}`$ | $`A_{\alpha67}`$ as printed fails ($`2\times10^{-2}`$); $`z_3=+c^2u`$ has kernel 0 (it solves the field equations, B3 of `check_aggp.py`); opposite $`s_R`$ gives 0 |
| one-scalar limit through the action | action (one point) | `check_aggp.py` part A | `input/action/`, all 15 local classes; the two constructions of the $`(c,0,0)`$ geometry at $`c=0.3`$ | the 15 class densities at one point agree between the two constructions | — | $`10^{-10}`$ relative | $`c\to1.01c`$ changes $`g_{080}`$ by $`>10^{-3}`$ |
| replay of the quadrature | replay | `scripts/masses/cc0/check_record.py` | 85 node records (see *Not runnable from this release*); `input/action/weights.txt` | per-class sums at 60 digits for both rules, $`n=4,6,8`$; moments of the node rules | `data/R6/c00_gravity.json` | the record's uncertainty | doubling the $`G^8`$ weight moves the total outside the tolerance (asserted at every order) |
| gravity against prediction | comparison | `scripts/masses/cc0/compare_c00.py` | `data/R6/c00_gravity.json` | — | $`-2\pi/3`$ at $`n=4,6,8`$ from `data/R6/prediction_cc0.json` | the pre-registered rule below | `--control`: prediction × 1.0005 gives "tension" at every order |
| printed numbers | comparison | `scripts/masses/printed.py` (11 claims) | the numbers printed in `app:W2-tests` and Section 4.4 | — | the prediction, and for $`(c,0,0)`$ the record | half a unit of the last printed digit; the printed uncertainty; 2% and 0.57% as printed | transcription error of $`10^{-4}`$; the $`e_3`$-dropped alternative; the opposite sign of the Chern–Simons part |
| extraction tests | formula (synthetic) | `scripts/masses/check_extract.py` (29 claims) | synthetic grids built from the closed form of $`J\mathcal B`$ or from chosen polynomials | DFT extraction of Taylor coefficients, aliasing, loss of digits under cancellation, incomplete grids, and the decision rule | — | $`10^{-30}`$ etc., as stated per claim | one per claim |

**The decision rule** was fixed before any gravity value was compared with the prediction. Let $`\sigma=\max(\lvert G_6-G_7\rvert,\ 10^{-12}\sum_k\lvert\text{class}_k\rvert)`$. The verdict is *agreement* if $`\lvert\text{deviation}\rvert\le2\sigma`$ and $`\sigma\le5\%`$ of the target, *tension* if $`\lvert\text{deviation}\rvert>3\sigma`$, and *insufficient convergence* otherwise. At $`n=4,6,8`$ the rounding term is the larger: $`\sigma=1.25\times10^{-4}`$, $`2.84\times10^{-5}`$, $`1.48\times10^{-5}`$, against rule differences $`1.6\times10^{-5}`$, $`4.2\times10^{-6}`$, $`1.2\times10^{-6}`$. These are the uncertainties printed in `app:W2-tests`.

## Commands and expected output

```sh
OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/masses/series.py
```
Ends with `26 PASS, 0 FAIL`; exit status 0. 3.9 s, 70 MB. With `--write` it also prints `wrote …/runs/R6/prediction_cc0.json`. Then `cmp runs/R6/prediction_cc0.json data/R6/prediction_cc0.json` prints nothing (identical).

```sh
OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/masses/check_extract.py
```
Ends with `29 PASS, 0 FAIL`; exit status 0. 0.5 s, 25 MB.

```sh
python3 -E -s -B scripts/masses/printed.py
```
Ends with `11 PASS, 0 FAIL`; exit status 0. 0.2 s, 24 MB.

```sh
python3 -E -s -B scripts/masses/cc0/compare_c00.py
python3 -E -s -B scripts/masses/cc0/compare_c00.py --control
```
The first prints, for $`n=4,6,8`$, the gravity values $`-2.094406589866`$, $`-2.094396777451`$, $`-2.094395353459`$ against $`-2.094395102393`$. The deviations are $`-1.15\times10^{-5}`$, $`-1.68\times10^{-6}`$ and $`-2.51\times10^{-7}`$, at most $`0.1\sigma`$, and each verdict is `agreement`. The output ends with `3 of 3 orders in agreement`, exit status 0. The control prints `tension` at every order ($`8.3\sigma`$, $`36.8\sigma`$, $`70.7\sigma`$) and `0 of 3 orders in agreement`, exit status 1. Each run takes 0.1 s and 18 MB.

```sh
OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/masses/cc0/aggp_point.py
```
Ends with `6 PASS, 0 FAIL`; exit status 0. About 18 s. The residuals are $`2.0\times10^{-15}`$ and $`8.9\times10^{-16}`$. The printed $`A_{\alpha67}`$ gives $`9.2\times10^{-4}`$ and $`2.0\times10^{-2}`$. The kernel of FP's $`(c,c,0)`$ is 4 ($`s_4=1.2\times10^{-15}`$, $`s_5=8.8\times10^{-2}`$).

```sh
OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/masses/cc0/so4_point.py E     # 2 s, 65 MB
OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/masses/cc0/so4_point.py A B C # under 2.5 min, 0.4 GB
```
Part E ends with `7 PASS, 0 FAIL`. Parts A, B and C give 6 claims. The residuals are about $`10^{-40}`$, and the orientation control gives $`2.34`$. Run without arguments, the program runs all four parts.

Optional, longer (all claims of the two uplifts):

```sh
OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/masses/cc0/check_so4.py      # 22 claims, about 2-4 min, 0.5 GB
OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/masses/cc0/check_aggp.py     # 19 claims, about 4 min, < 1 GB; needs setup_action.py
```

Each prints `22 PASS, 0 FAIL` and `19 PASS, 0 FAIL` respectively. Part D of `check_aggp.py` records a tension, which is not a check of the solution. The gravitino masses from the $`A_1`$ tensor on the 56-bein of 1606.06954 give $`W=1-z_1z_2z_3`$. The eleven-dimensional Killing-spinor test, which bears on the solution used, selects $`W=1+z_1z_2z_3`$ in the same variables. The sign sits either in the transcription of the $`T`$-tensor or in that reference's scalars relative to its uplift.

## What is supplied and what is computed

- **The prediction** is derived in full by `series.py` from the published field-theory formulas. The supplied file is only a frozen copy of its output, reproduced byte for byte.
- **The uplifts** are checked here: they solve the two-derivative field equations, and on $`(c,c,0)`$ the Killing-spinor test selects the solution. $`X_8`$ vanishes pointwise on the one-scalar line. For that line the paper gives a symmetry argument: reflections of the three spheres, and no four- or eight-form on the base. `so4_point.py` checks the conclusion at a point. `check_so4.py` shows that it holds off-shell within the ansatz.
- **The integral of the action** over the one-scalar uplift enters as the record `data/R6/c00_gravity.json`. It was obtained as follows. At each of 85 nodes $`(u,x)`$, with $`u=1-r^2`$ and $`x=\cos^2\theta`$, the eight-derivative density was evaluated as a series through $`c^8`$. The $`\sqrt g`$ factor was computed at 40 digits and the 15 class contractions in double precision. The nodes form two Gauss–Legendre rules, $`6\times6`$ and $`7\times7`$, and the sum was taken in double precision. Below $`n=4`$ the integral diverges at the boundary. For $`n\ge4`$ scans along lines indicated integrands polynomial of degree at most 9 in $`u`$ and $`n+2`$ in $`x`$, which both rules integrate exactly. The two rules agree to about $`10^{-13}`$ of the sum of the absolute class contributions. This agreement supports the polynomial degrees. It is also of the size expected from double-precision rounding, and below the bound $`10^{-12}`$ used for the uncertainty. The paper's uncertainties are the rounding bound. No program in this release evaluates the action at the nodes.
- **Precision.** The class contributions cancel by 6.8 to 7.8 orders of magnitude (`printed.py` A4), so the results keep 8 to 9 of the 16 digits of the contractions. Re-summing the node records at 60 digits, as `check_record.py` does, checks the assembly. It cannot make the double-precision contractions more accurate.
- The convergence of the bulk integrals for $`n\ge4`$ does not exclude finite boundary contributions, as the paper states.

## Not runnable from this release

- **The replay of the quadrature** (`check_record.py`) needs the 85 node records: `nodes.txt` (13 kB) and `out_0.jsonl`…`out_7.jsonl` (306 kB in all). They are not part of this release. Their checksums are listed in `scripts/masses/r6data.py`. If they are placed in `data/R6/quad/`, the program checks them and runs in under a second (22 MB). It checks the node moments to $`10^{-32}`$, re-sums both rules at 60 digits and compares each class with the record within the record's uncertainty. It ends with `replay passed: both rules, orders 4, 6, 8`. Without them it prints `node records not supplied …` and exits with status 2. The replay uses only part of each record. For every node it needs the label, $`u`$, $`x`$ and the two weights, the nine coefficients of the $`\sqrt g`$ factor, and nine coefficients for each of the 15 classes. These are 85 × 149 numbers.
- **The node evaluations themselves** (85 nodes × about 145 s at 1.7 GB, plus a 45 s compilation) and the integration that produced the record are not included.

## Not covered

- **The line $`(c,c,0)`$ in gravity.** The printed sixth-order values $`-4.256`$ and $`-4.157`$ and the eighth-order local and Chern–Simons parts, $`-4.17893`$ and $`+0.01388`$, come from quadratures that are not part of this release. `printed.py` checks only their arithmetic: they bracket the prediction, agree with it at the 2% level, and their sum differs from it by 0.57%. The uplift is checked here (`aggp_point.py`, `check_aggp.py`). Its integral is a four-dimensional quadrature of order $`10^3`$ nodes, and the sign of $`C\wedge X_8`$ at eighth order is not resolved. No program here evaluates either.
- **CPW and GMPS** (Section 4.4, from "We now turn to the infrared fixed points", and `app:W2-transgression`). There is no program for the local terms on these vacua, nor for the transgression terms $`\delta\mathcal B_{X_8}`$ of `eq:W2-To` and `eq:W2-To3`. The field-theory constants $`\mathcal B=\frac{17}{24}`$, $`\mathfrak b_1=\frac32`$ (mABJM) and $`\mathcal B=\frac{157}{384}`$, $`\mathfrak b_1=\frac{135}{128}`$ (GMPS) are derived by parts G and H of `scripts/fourd/mu_conversions.py`; see the guide `04-holography/4.3-ensembles`.
- **The Kaluza–Klein mass shifts** of `app:W2-tests` (the 70 scalars and the spin-two modes). No program here.
- **The squashing dependence of `eq:W2-BDelta`** is taken from [2210.09318] as stated in the paper. It is not derived here.
