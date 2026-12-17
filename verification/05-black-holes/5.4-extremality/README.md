# 5.4 Phase structure and extremality

Anchors: `sec:W3-phases` (Section 5.4): `eq:W3-THP` (5.10), `eq:W3-Sext` (5.11), `eq:W3-dMext-em` (5.12). In Appendix F.3 (`app:W3-ext`): `eq:W3-Mext-def` (F.6), `eq:W3-dMext` (F.7), `eq:W3-cos` (F.8). Used from Appendix E: `eq:W2-LD` (E.13), `eq:W2-Ndisp` (E.11), `eq:W2-Phi` (E.12), `app:W2-tests` (E.6). The numbers in parentheses are those of the present build and may change with pagination; the TeX labels are stable.

**Coverage.**

- **The $`(2,0)`$ row of `eq:W3-THP`: full**, given the reduced action. This includes the split of both shifts into the Weyl-squared, cubic and quartic terms.
- **`eq:W3-Sext`: full on the horizon.** The complete eleven-dimensional action on the near horizon $`\mathrm{AdS}_2\times\Sigma`$ equals BCHR plus the $`D`$-term for all charges (`--slow`), and the resulting extremal entropy agrees with the one obtained from `eq:W3-GqRN` by thermodynamics. The fixed-charge prescription for $`A_3\wedge X_8`$ is derived independently.
- **`eq:W3-dMext-em` and `eq:W3-dMext`: formula only.** They are checked to be $`\delta\mathcal G_D`$ of `eq:W3-GqRN` on the extremal solution. `eq:W3-GqRN` itself, which needs the whole exterior, has no released program.
- **The ABJM row of `eq:W3-THP`: not covered** (see `../5.2-ads4/`).

## Commands

From `verification/`, after `python3 setup_action.py` (see `../../README.md`). Python 3.9 or later with NumPy and SymPy (tested: CPython 3.9.6, NumPy 2.0.2, SymPy 1.14.0). Drop `-s` if they are in the user site. Each program prints one `PASS`/`FAIL` line per check, ends with `<n> passed, 0 failed`, exits with status 1 on a failure and writes nothing. Times and memory are for one core of an Apple M1 Max under `nice -n 19`.

```sh
# reader path (about 2 min)
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/check_phases.py                       # 12 checks, 2 s, 80 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/extremal_rn.py --configs E1           # 15 checks, 26 s, 0.13 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/fixed_charge_entropy.py               # 42 checks, 88 s, 0.12 GB

# optional, longer
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/extremal_rn.py                        # 23 checks, about 2 min, 0.16 GB (all five near horizons)
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/extremal_rn.py --slow                 # 46 checks, about 8 min, 1.9 GB (reads the action)
```

`--configs` selects among the near horizons E1, E2, M1, D1, M2 (comma-separated). `--primes n` sets the number of primes in `--slow` (default 4; with 6 every local density is also reconstructed as a rational, about 9 min).

## What is computed

### `check_phases.py` part (b): the (2,0) temperatures

| step | class | check | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| $`T_\text{HP}`$ | formula | `T_HP = 5/(2 pi)[1 - 127/(96 N^2)] ...` | $`\delta\mathcal G`$ split by term (`../5.3-ads57/`); $`\delta T_\text{HP}=-\delta\mathcal G/\mathcal G_0'`$ at $`x=1`$, with $`\mathcal G_0'=-S_0`$ checked | $`N^2\delta T_\text{HP}/T_\text{HP}`$: $`0`$ ($`\xi_0`$), $`+\tfrac{15}{32}`$, $`-\tfrac{33}{32}`$, $`-\tfrac{73}{96}`$; total $`-\tfrac{127}{96}`$ | `eq:W3-THP` and the split in the text after it | exact | — |
| $`T_\text{min}`$ | formula | `T_min = sqrt6/pi at x = 2/3`, `T_min shift ...` | the same; $`\delta T_\text{min}/T_\text{min}=\delta\mathcal G'/E_0'`$ at $`x=\tfrac23`$ (Appendix F.1) | $`0`$, $`+\tfrac{225}{512}`$, $`-\tfrac{825}{1024}`$, $`-\tfrac{9125}{24576}`$; total $`-\tfrac{18125}{24576}`$ | `eq:W3-THP` | exact | — |

Both checks use the same inputs as `eq:W3-G7`, so the control `doubling xi_3 spoils eq:W3-G7` also protects them. Scaling $`\xi_4`$ by 2 in a copy of the program makes the $`\delta\mathcal G`$, $`T_\text{HP}`$ and $`T_\text{min}`$ checks fail (quartic parts $`-\tfrac{73}{48}`$ and $`-\tfrac{9125}{12288}`$), and only those three.

### `extremal_rn.py`: extremal dyonic Reissner–Nordström–AdS₄

Units: AdS radius 1, $`f=1-2m/r+(q^2+p^2)/4r^2+r^2`$, $`\mathsf n=N^{1/2}/\sqrt{2k}`$, so that $`\tfrac1k(L/\ell_p)^3=\pi\mathsf n`$.

| step | class | checks | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| A1–A2b. Solution | formula | A1, A2, A2b | the two-derivative solution | first law; extremality $`q^2+p^2=4r_+^2(1+3r_+^2)`$, $`m=r_+(1+2r_+^2)`$; near horizon $`\mathrm{AdS}_2`$ (squared radius $`r_+^2/(1+6r_+^2)`$) $`\times S^2`$ | — | exact | A1c |
| A3–A5. Reduced action on the horizon | formula | A3, A4, A5 | BCHR and the $`D`$-term `eq:W2-LD` (terms without derivatives, Lorentzian) | BCHR $`=-2160(24+F^2)+3456E`$ pointwise; $`D`$-term zero on the universal twist, equal to its Euclidean value on a magnetic horizon; Gauss–Bonnet gives $`\delta S=2\pi\mathsf n`$ | — | exact | A3c (off shell) |
| A6. Extremal entropy | formula | A6a, A6 | as above; `eq:W3-GqRN`, **supplied** | Sen's function gives $`\delta S_D=4\pi\mathsf n\,[p^2-(1+4r_+^2)^2]/(1+6r_+^2)`$, equal to the entropy at fixed $`(Q,P)`$ that thermodynamics gives from `eq:W3-GqRN` at $`T=0`$ | `eq:W3-Sext` (after $`p^2=(q^2+p^2)\sin^2\theta`$, with the Gauss–Bonnet term $`2\pi\mathsf n`$) | exact | A6c: 1536 → 1537 in `eq:W2-LD` |
| A7. Extremal mass | formula | A7 | `eq:W3-GqRN`, **supplied**; `eq:W3-Mext-def` | $`\delta\mathcal G_D`$ at $`T=0`$ equals `eq:W3-dMext` and both cases of `eq:W3-dMext-em` | printed formulas | exact | — |
| B. Uplift and $`A_3\wedge X_8`$ | formula | B1, B1c, B2 per near horizon | `scripts/fourd/geometry.py`, `cs.py` | each near horizon uplifts to an exact solution in 11d; the potential $`\varphi`$ of the Chern–Simons term, with quartic part $`(F^2)^2/107520-\mathrm{tr}F^4/26880`$ | — | exact | B1c: reversed sign $`s_A`$ |
| C. Complete action (`--slow`) | action | C1–C3 | `input/action/` (17 operator files, weights) | local + $`A_3\wedge X_8`$ = BCHR + $`D`$-term modulo each prime at E1, E2, M1, D1, M2, and at random points of the whole family $`\mathrm{AdS}_2\times\Sigma`$ modulo two primes (the failure probability is at most $`11/p`$) | — | exact mod $`p`$ | C1c: no $`D`$-term, `g240` weight + 1, or no $`A_3\wedge X_8`$: no agreement at any prime; C3c |

Near horizons: E1 ($`r_+=1`$, $`q=4`$), E2 ($`r_+=\tfrac8{13}`$), M1 ($`r_+=1`$, $`p=4`$), D1 ($`r_+=1`$, $`(q,p)=(\tfrac{16}5,\tfrac{12}5)`$), M2 ($`r_+=\tfrac{16}{61}<r_*`$, magnetic). The extremal entropies $`\delta S_\text{ext}/\pi\mathsf n`$ printed by `--slow` are $`-\tfrac{86}7`$ for E1, $`-\tfrac{22}7`$ for M1 and $`-\tfrac{1574}{175}`$ for D1. These were recorded when the program was written and were not rerun for this package.

### `fixed_charge_entropy.py`: A₃ ∧ X₈ at fixed M2 charge

This program does not use the constants or the Chern–Simons module of the two programs above. The only exception is check B1, which compares two implementations of $`X_8`$.

| step | class | checks | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| A. Conventions | formula | A1–A3 | the paper's action, $`X_8`$ and orientation (`app:conventions`) | $`2\kappa^2T_{M2}=(2\pi\ell_p)^6`$; $`N_\text{Max}=N`$ on the vacuum; $`\mathrm{d}{\star G}+\tfrac12G\wedge G=0`$ at a generic dyonic point | — | exact | A3c: the opposite sign |
| B. Radial conservation | formula | B1–B5 | an independent $`X_8`$ evaluator | $`k\Phi_h=[(F^2)^2+(F\cdot\tilde F)^2]/12288`$ on four near horizons (universal twist, D1, E1, M1); $`k\Phi_h=\tfrac1{192}`$ for the universal twist | `eq:W2-Phi`, `eq:W2-Ndisp` | exact | B1c: weight $`1/768\to1/767`$; B5c |
| C. Entropy function with a top form | formula | C1–C4b | an exact two-dimensional model | the density at fixed Page charge equals the shift of the horizon flux, counted once; the constant of $`\Phi`$ drops out; shifting every Maxwell charge is wrong when $`E\ne0`$ (ratios 1, $`\tfrac{89}{25}`$, 5) | the paragraph of `app:W2-tests` on the dyonic horizon ($`1+4E^2/(E^2+B^2)`$) | exact | C2c: omitted, counted twice |
| D. Comparison | comparison | D1–D7 | parts B, C | the density route and the charge route agree ($`\Lambda=\tfrac1{128}`$); D5 for D1, E1, M1 | `app:W2-tests` (E.6): $`-\tfrac1{192k}`$ | exact | D4: omitted, twice, reversed sign |

## Limits

- **The extremal mass needs the exterior.** `eq:W3-dMext-em`, `eq:W3-dMext`, `eq:W3-cos` and $`r_*`$ follow from `eq:W3-GqRN` by algebra (A7). `eq:W3-GqRN` is the $`D`$-term free energy of non-extremal dyonic Reissner–Nordström–$`\mathrm{AdS}_4`$ integrated over the whole exterior, where $`\nabla F\ne0`$. No released program computes that integral. The released checks constrain it only through its zero-temperature entropy (A6), which depends on the horizon alone. `eq:W3-cos` and $`r_*^2=(\sqrt{197}-9)/58`$ are not asserted by any program.
- **Rescalings by the effective Newton constant are absorbed.** The statement that at fixed $`N`$ and $`k`$ the electric limit becomes $`(3k^2-176)/96`$ is not checked.
- **Inputs used as comparisons in `fixed_charge_entropy.py`.**
  - D4 combines $`\Lambda_\text{local}=-\tfrac{65}{32}`$ and $`-\tfrac5{128}`$, typed in from `universal_twist.py`, with the field-theory value $`-\tfrac{33}{16}`$. Only the term $`\tfrac32k\Phi_h`$ is computed in this program. The local value is computed by `universal_twist.py --slow` or `twist_action_point.py` (`../5.2-ads4/`).
  - D6 and D7 are arithmetic. D7 compares the computed $`1/12288`$ with an earlier coefficient $`2^{-15}`$ that does not appear in the paper. `eq:W2-Phi` carries $`1/12288`$, which check B4 computes.
- **Precision.** All checks are exact (rationals, SymPy, or integers modulo primes).
