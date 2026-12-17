# 5.2 Black holes in AdS₄

Anchors: `sec:W3-ads4` (Section 5.2): `eq:W3-IBH` (5.2), `eq:W3-dS4` (5.3), `eq:W3-fT` (5.4), `eq:W3-c1c2` (5.5), `eq:W3-GqRN` (5.6). In Appendix F: `app:W3-ads4` (F.2) with `eq:W3-G4terms` (F.4) and `eq:W3-fmu` (F.5), and `app:W3-vacua` (F.4) with `eq:W3-CTG2` (F.9). The numbers in parentheses are those of the present build and may change with pagination; the TeX labels are stable.

**Coverage: partial.** This package covers four groups of statements, listed below. No released program covers the thermal free energies, entropies and phase shifts of Schwarzschild-, Kerr- and Kerr–Newman–$`\mathrm{AdS}_4`$ (see *Not covered*).

1. **The $`D`$-term on near horizons.** It vanishes pointwise on the near horizon of the universal twist. On the near horizons of extremal Reissner–Nordström–$`\mathrm{AdS}_4`$ it takes the printed form, and there it determines the extremal entropy that follows from `eq:W3-GqRN`.
2. **The complete action on near horizons** (`--slow`). It equals BCHR plus the $`D`$-term on the near horizons of extremal dyonic Reissner–Nordström–$`\mathrm{AdS}_4`$ and on the near horizon of the universal twist.
3. **The stress-tensor comparison.** For ABJM theory, $`C_T/F_{S^3}=(64/\pi^2)(1+4\xi_2)`$ with $`F_{S^3}`$ including its $`N^{1/2}`$ term, and the arithmetic of the $`G_2`$ coefficient in `eq:W3-CTG2`.
4. **The STU black hole with unequal fluxes.** Its value $`N\delta S/S_0=-2.398429\pm0.000002`$ has its own guide, `../5.2-unequal-flux/`.

## Commands

From `verification/`, after `python3 setup_action.py` (see `../../README.md`). Python 3.9 or later with NumPy and SymPy (tested: CPython 3.9.6, NumPy 2.0.2, SymPy 1.14.0). Each program prints one `PASS`/`FAIL` line per check, ends with `<n> passed, 0 failed`, exits with status 1 on any failure and writes nothing. The default modes do not read the action, while `--slow` and `twist_action_point.py` read `input/action/` after checking it. Times and memory are for one core of an Apple M1 Max under `nice -n 19`.

```sh
# reader path (about 1.5 min)
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/check_phases.py                    # 12 checks, 2 s, 80 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/universal_twist.py                 # 22 checks, 46 s, 0.12 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/twist_action_point.py              # 3 checks, 29 s, 1.7 GB

# optional, longer
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/universal_twist.py --slow          # 27 checks, about 2 min, 1.7 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/extremal_rn.py --slow              # 46 checks, about 8 min, 1.9 GB
```

`extremal_rn.py` belongs mainly to Section 5.4 (`../5.4-extremality/`). Its default mode and `--configs` option are described there.

## What is computed

### `universal_twist.py`: the static BPS black hole of the universal twist

| step | class | checks | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| A. Field theory | formula, then comparison | A1–A5 | the all-order twisted index of Bobev, Hong and Reys [arXiv:2210.09318] (4.44), (4.36) at the universal twist (4.29)–(4.30) | $`\Lambda_\text{FT}=-\tfrac{33}{16}`$, independent of $`k`$ and $`\mathfrak g`$ ($`\Lambda=kN\delta S/S_0+\tfrac32(k^2-1)/24`$) | their (5.6); $`\mathcal B=k/24+4/(3k)`$ of the RN row of `eq:W2-BCsaddles` (4.15) | exact | A3: $`c_a\to\tfrac23c_a`$ gives $`-\tfrac{17}{16}`$ |
| B. Near horizon | formula | B1–B5 | the attractor equations of $`R+6-F^2/4`$; the uplift of `scripts/fourd/geometry.py` | $`\mathrm{AdS}_2\times H_2`$ with squared radii $`\tfrac14,\tfrac12`$, $`\lvert F_{23}\rvert=2`$, an exact solution of the 11d field equations; BCHR density 152064; $`\Lambda=-L/73728`$; $`D`$-term (`eq:W2-LD`, E.13) $`=0`$ pointwise | $`\Lambda_\text{BCHR}=-\tfrac{33}{16}`$ | exact | B1c: reversed sign $`s_A`$ breaks the Maxwell equation; B5: 1536 → 1537 in `eq:W2-LD` gives a nonzero density |
| C. $`A_3\wedge X_8`$ | formula | C1–C6 | `scripts/fourd/cs.py` on the uplift | $`\varphi=-P^2/107520`$ exactly on the magnetic line; densities $`-576`$ (term beyond the Page charge) and $`+2880`$ (exact part), i.e. $`\Lambda`$ shifts $`+\tfrac1{128}`$, $`-\tfrac5{128}`$ | the units of $`\mathcal B`$ in `app:W2-tests` (E.6): $`-\tfrac1{192k}`$, $`+\tfrac5{192k}`$ | exact | C6: the four-field truncation gives 432, not 2304 |
| D. Complete action (`--slow`) | action | D1–D4 | the 17 operator files and weights of `input/action/` | the local density 149760, reconstructed from three primes and checked at a fourth; $`\Lambda_\text{local}=-\tfrac{65}{32}`$; local + $`A_3\wedge X_8`$ = 152064 = BCHR | $`\Lambda_\text{FT}=-\tfrac{33}{16}`$ | exact (mod primes, rational reconstruction) | D4: weight of `g240` raised by 1 moves the total |

`twist_action_point.py` is a short form of part D. It evaluates the whole local action at the same point modulo one prime (699793 by default) and checks the congruence with 149760, with the same `g240` control. One congruence checks the value 149760 but does not reconstruct it: a wrong total would pass with probability about $`1/p`$. In the units of `app:W2-tests` the three contributions are $`\tfrac{65}{48k}`$, $`+\tfrac5{192k}`$ and $`-\tfrac1{192k}`$, and their sum $`\tfrac{11}{8k}`$ is the BCHR value. Part D establishes this exactly, while the paper quotes agreement to $`5\times10^{-11}`$. Section 4.3 (`sec:holo-mu`) uses the same result as a test of the charge prescription, with guide `../../04-holography/4.3-ensembles/`.

The first assumed inputs are the twisted index of arXiv:2210.09318 (field-theory side), the two-derivative near-horizon solution and its uplift, and, in part D only, the published action. The last independently computed quantities are 149760 (part D), $`-576`$ and $`+2880`$ (part C), and $`\Lambda_\text{FT}`$ (part A).

### `check_phases.py` part (a): the stress-tensor two-point function

| step | class | check | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| ABJM ratio | formula | `ABJM: C_T/F_{S^3} = ...` | the Airy form of the squashed-sphere free energy with $`\mathcal B`$ of the $`S^3_b`$ row of `eq:W2-BCsaddles` (AdS–Taub–NUT: $`\mathcal F=(b+b^{-1})^2/4`$, $`\chi=1`$) | $`(\pi^2/64)\,C_T/F_{S^3}=1+\tfrac3{2kN}`$, with $`C_T=(32/\pi^2)\,\partial_b^2F\vert _{b=1}`$ | $`1+4\xi_2`$ with $`kN\xi_2=\tfrac38`$ (Table 5) | exact | with the leading $`F_{S^3}`$ only, the $`1/N`$ term is $`1/k-k/16`$ |
| $`G_2`$ vacuum | comparison (arithmetic) | `G2 vacuum: 4 N xi_2 = ...` | $`N\xi_2^{G_2}=0.4374599778`$ (F.4), **supplied** | $`4N\xi_2=1.7498399`$ | `eq:W3-CTG2` | $`5\times10^{-8}`$ | — |

This is the statement of Section 5.1 that $`\xi_2`$ is fixed by $`C_T`$, together with `eq:W3-CTG2`. The general relation $`C_T/F=(C_T/F)_0(1+3\mathfrak b_1/2N)`$ for any internal space is checked in `scripts/fourd/mu_conversions.py` (guide `../../04-holography/4.3-ensembles/`). **No released program computes the input $`N\xi_2^{G_2}=0.4374599778`$**, so the $`G_2`$ line is arithmetic on a supplied constant.

## Not covered

No released program computes the following. Each is a formula or a numerical result of the paper for which only the inputs are released:

- **Schwarzschild–$`\mathrm{AdS}_4`$:** `eq:W3-IBH`, `eq:W3-G4terms`, `eq:W3-dS4`, the planar limit `eq:W3-fT` ($`-\tfrac{3k^2-50}{48kN}`$ and $`\tfrac1{24kN}`$), the ABJM row of `eq:W3-THP` ($`-\tfrac5{3kN}`$, $`+\tfrac8{3kN}`$, and the split $`-\tfrac3{2kN}`$, $`-\tfrac1{6kN}`$) and `eq:W3-THP4`.
- **Kerr–$`\mathrm{AdS}_4`$:** the thermal effective-action constants `eq:W3-c1c2`, including the quartic term $`\tfrac{31}{3168}`$.
- **Charged black holes:** the free energy `eq:W3-GqRN` of dyonic Reissner–Nordström–$`\mathrm{AdS}_4`$ over the whole exterior. Only its zero-temperature entropy is checked, against the near horizon (`../5.4-extremality/`). The planar result `eq:W3-fmu` and the numerical Kerr–Newman–$`\mathrm{AdS}_4`$ corrections of F.2 have no program either.
- **The eleven-dimensional evaluations of Section 5.2** on Schwarzschild and on electric and magnetic Reissner–Nordström black holes. The near-horizon evaluations above are the only ones packaged with Section 5. The four-dimensional action that these checks rely on (`eq:4daction`) is the subject of `../../04-holography/4.2-minimal/`.
- **Other $`\mathrm{AdS}_4`$ vacua (F.4):** for class $`\mathcal R`$, $`\delta T_\text{HP}/T_\text{HP}=+0.2345968/N^2`$ and $`\delta f_T/f_T=-0.99615/N^2`$; for the $`G_2`$ vacuum, $`N\xi_2^{G_2}`$.
