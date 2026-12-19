# Verification: calculations of the paper from the published action

This directory contains programs that start from the action in `../action/` and reproduce calculations of the paper. Every program reads the action through one setup step, described below, which turns the published files into the form the programs read. Everything else the programs need is either in this directory or listed with its checksum.

To begin, install the packages and run the setup (the next two sections), then follow *Start here*. The section *Checks by section of the paper* lists, for each section and appendix, the guide that describes its checks, the commands, what they compute and how far they have been tested.

## Requirements

Python 3.9 or later. The setup (`setup_action.py`, `scripts/action_input.py` and the translator `../tools/convention.py`) uses the standard library only. The calculations need NumPy, SymPy and mpmath. They were tested with CPython 3.9.6, NumPy 2.0.2, SymPy 1.14.0 and mpmath 1.3.0, as listed in `requirements.txt`. These are tested versions, not minimum versions. A virtual environment keeps the installation separate:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The commands below are run from this directory. Each program runs in its own process and on one thread:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/<directory>/<program>.py
```

The flag `-E` ignores `PYTHONPATH` and similar variables, `-s` ignores packages installed in the user's home directory (drop it if NumPy, SymPy and mpmath are installed there rather than in the environment), and `-B` writes no bytecode. The programs import modules from their own directory, so they must be started by their path as above. They cannot be run with `-I`, which removes that directory from the import path, or with `-m`. Several directories contain modules with the same name, so two programs are never run in one process.

The guides write the interpreter as `.venv/bin/python` or as `python3`; use the one that has NumPy, SymPy and mpmath. Two optional checks need other programs. The rank test of Appendix D.5 and the regeneration of the integrals of Appendix D.6 need Julia 1.12 with its standard library only, and the first of them also needs the directory `../code/` of this repository next to this directory. One optional check of Section 4.3 is a Mathematica script, run with `wolframscript`. Neither is needed for anything else.

The times and peak memory quoted here and in the guides were measured on one core of an Apple M1 Max under `nice -n 19`, usually with other jobs running on the machine.

## Setup: the action in the conventions of the derivation

The programs evaluate the action in the conventions in which it was derived. These differ from those of `../action/` in the sign of every monomial with $`\epsilon`$ and in the normalization of two four-field terms (see `../README.md`, section *The conventions of the derivation and the translator*). The setup writes these files once:

```sh
python3 setup_action.py
```

It translates `../action/` with `../tools/convention.py to-derivation` into `input/action/`, makes the files read-only and records the checksums of the published files, the translator and the written files in `input/action.json`. It prints

```
input/action/ written from ../action/ (derivation conventions) and checked
weights of input/action/: E 1/4, B32 16, B33 8/3, C_trR^4 -4, C_(trR^2)^2 1; others 1
```

The weights identify the conventions. In `../action/` the weights of `B32`, `B33` and of the two Chern–Simons monomials are 1, 1, 4, −1, and in `input/action/` they are 16, 8/3, −4, 1. A conversion applied twice, in the wrong direction or in place is refused, and nothing is written. Running the setup again writes nothing: it checks `input/action/` and reports that it is present. The options are

| command | effect |
|---|---|
| `python3 setup_action.py --check` | checks `input/action/` and writes nothing: complete, in the conventions of the derivation, unchanged since it was written, and made from the present `../action/` and translator |
| `python3 setup_action.py --rebuild` | writes `input/action/` again, after `../action/` or the translator has changed |
| `python3 setup_action.py --selftest` | exercises the translator's refusals in a temporary directory and writes nothing here; prints `9 of 9 passed` |

On one core the setup takes 0.17 s with a peak of 21 MB, and the self-test 0.18 s with 21 MB.

Every program checks `input/action/` in the same way before it reads the first coefficient, and stops with a message if the directory is missing or has changed. The programs never read `../action/` directly, apart from the table of the shifted-curvature form, `../action/shifted_bilinears.txt`. That table contains no $`\epsilon`$ and no weights, so it is the same in both conventions and is read as published.

The checks of the setup concern conventions: which convention a set of files is in, and that a translation and its inverse return the published files. They do not compare the coefficients with the paper.

## The published files and their checksums

`SHA256SUMS` lists the SHA-256 checksum of every published file of the action in `../action/`, among them the table of the shifted-curvature form, of the translator `../tools/convention.py`, and of every file of this directory. From this directory,

```sh
shasum -a 256 -c SHA256SUMS        # or: sha256sum -c SHA256SUMS
```

prints `OK` for each file. Run it before the setup, and again after the checks to confirm that nothing was changed. `INVENTORY.md` describes every file of this directory and every supplied input, with its source.

## Start here

After the setup, one program gives a first result in under 20 seconds:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/fr_split.py       # 18 checks, 17 s, 35 MB
```

It evaluates every class of the action on products of Einstein spaces with Freund–Rubin flux, by two independent methods, and ends with the line `total 31104 3456 -864`: the constant $`a_0`$ and the Weyl-squared coefficients $`a_2`$ of `eq:FRvalues`, whose split by class is `tab:W2-FR` (Section 4.1; [guide](04-holography/4.1-freund-rubin/README.md)).

One calculation leads from the action to a printed number of the paper in about 100 seconds:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/bmn/check_bmn.py       # 16 checks, 98 s, 83 MB
```

It solves the radial equations of the thermal BMN background at 40 digits, evaluates the terms of the action that contribute at order $`\mu^2`$ on its eleven-dimensional uplift, and integrates. It finds $`f_2=0.2098909598426055\ldots`$, which agrees with the stored reference value within the tolerance $`10^{-15}`$ (printed as $`0.209891`$ in `eq:W3-bmn`), and $`b_2=\tfrac{13}5f_2`$ (Section 5.5; [guide](05-black-holes/5.5-bmn/README.md)).

The table of the shifted-curvature form, `../action/shifted_bilinears.txt`, follows from the action in about 90 seconds and 0.35 GB. The three programs run in this order, and the last one compares the regenerated table with the published one, row by row:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/recast/build.py           # writes runs/R1/recast/, 36 s
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/recast/remainder.py       # 50 s
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/recast/compare_shifted.py # 0.1 s
```

## Checks by section of the paper

Each guide states the claim it checks, the first input it assumes and the last quantity it computes independently, the expected output, the tolerances and controls, and its limits. A check is of one of four kinds. An **action** check evaluates the published operators. A **formula** check derives a consequence of stated inputs, without reading the action. A **replay** sums or fits supplied data. A **comparison** compares a computed number with a reported one. The equation labels are the TeX labels of the paper, which do not change with pagination.

The validation status says how far each command has been tested. **Fully tested** means that the command ran to completion in a fresh copy of the published files and passed. **Partially tested** means that a stated part of it ran there. **Previously validated** means that the same program ran to completion and passed before it was packaged, but has not been rerun from the published files.

The commands below run in a few minutes or less. Longer commands follow in the next table.

| paper | guide | commands (`scripts/…`; time, peak memory) | kind | status |
|---|---|---|---|---|
| §2.2, `eq:X8` | [4.1](04-holography/4.1-freund-rubin/README.md), *Related checks* | `flux/x8_sign.py` (7 s, 16 MB) | formula | fully tested |
| §4.1, E.1 | [4.1](04-holography/4.1-freund-rubin/README.md) | `flux/fr_split.py` (17 s); `flux/check_flux.py` (16 s); `flux/weyl96.py` (4 s); `flux/shifted_table.py` (0.1 s) | action | fully tested |
| §4.2, `eq:4daction` from $`F=0`$ | [4.2](04-holography/4.2-minimal/README.md), *The action from $`F=0`$* | `flux/fr_split.py` (17 s); `flux/check_flux.py` (15 s); `flux/weyl96.py` (4 s); `fourd/se7.py` (252 s, 67 MB) | action, formula | fully tested |
| §4.2, E.2–E.4 | [4.2](04-holography/4.2-minimal/README.md) | `fourd/parity/audit_classes.py` (0.2 s); `fourd/check_fourd.py --slow` (39 s, 1.7 GB) | action, formula | fully tested |
| | | `fourd/parity/pointwise4d.py` (58 s, 52 MB): 7 checks pass, check Q3 is not run and the exit status is 3 | formula | partially tested |
| | | `fourd/parity/reflect.py --configs s7:1 --axes 1` (112 s, 1.7 GB) | formula, action | partially tested (one configuration, one reflection) |
| §4.3, E.3–E.6 | [4.3](04-holography/4.3-ensembles/README.md) | `fourd/mu_conversions.py` (2.5 s); `fourd/n010_torsion.py` (0.2 s); `fourd/n010_flux.py --exact-only` (0.1 s) | formula | fully tested |
| §4.4, E.6 | [4.4](04-holography/4.4-masses/README.md) | `masses/series.py` (4 s); `masses/check_extract.py` (0.5 s); `masses/printed.py` (0.2 s); `masses/cc0/compare_c00.py` (0.1 s) | formula, comparison | fully tested |
| | | `masses/cc0/so4_point.py E` (2 s); `masses/cc0/aggp_point.py` (18 s) | formula, action | fully tested (short subsets of `check_so4.py` and `check_aggp.py`) |
| §4.5, E.7 | [4.5](04-holography/4.5-ads7/README.md) | `thermo/ads7_typeb.py --sections D,E,F` (3 s) and `--sections G` (7 s); `thermo/ads7_vacuum_charge.py --upto B` (5 s) | formula, comparison | fully tested (the sections named) |
| §§4.6–4.7, E.8 | [4.5](04-holography/4.5-ads7/README.md), last section | none | | not covered |
| §5.1, F.1 | [5.1](05-black-holes/5.1-method/README.md) | `thermo/check_phases.py` (2 s, 80 MB) | formula | fully tested |
| §5.2, F.2, F.4 | [5.2](05-black-holes/5.2-ads4/README.md) | `thermo/check_phases.py`; `thermo/universal_twist.py` (46 s, 0.12 GB); `thermo/twist_action_point.py` (29 s, 1.7 GB) | formula, action | fully tested |
| §5.2 and E.6, unequal fluxes | [5.2, unequal fluxes](05-black-holes/5.2-unequal-flux/README.md) | `thermo/stu_compare.py` (1.5 s); `thermo/stu_parts.py F` (4 s), `A,E` (18 s), `B` (46 s); `thermo/stu_node.py` (65 s, 1.2 GB) | replay, comparison, action | fully tested |
| §5.3, F.5 | [5.3](05-black-holes/5.3-ads57/README.md) | `thermo/check_phases.py` | formula | fully tested (Schwarzschild–$`\mathrm{AdS}_7`$ only) |
| §5.4, F.3 | [5.4](05-black-holes/5.4-extremality/README.md) | `thermo/check_phases.py`; `thermo/fixed_charge_entropy.py` (88 s, 0.12 GB) | formula | fully tested |
| | | `thermo/extremal_rn.py --configs E1` (26 s, 0.13 GB) | formula | partially tested (one of five near horizons) |
| §5.5, F.6 | [5.5](05-black-holes/5.5-bmn/README.md) | `bmn/check_inputs.py` (6 s); `bmn/check_bmn.py` (98 s, 83 MB) | action | fully tested |
| D.5 | [D.5](appendices/D/D.5-torus/README.md) | `torus/test_rankacct.py` (3 s, 16 MB) | formula | fully tested |
| D.6 | [D.6](appendices/D/D.6-branes/README.md) | `noforce/check_noforce.py` (57 s, 0.43 GB) | action, replay | fully tested |
| G | [G](appendices/G/README.md) | `../tools/convention.py identify` and `check`; `setup_action.py`; `examples/example_io.py` (0.3 s); the count of monomials | conventions | fully tested |
| H | [H](appendices/H/README.md), which refers to [4.1](04-holography/4.1-freund-rubin/README.md) | `flux/shifted_table.py`; `recast/build.py`, `remainder.py`, `compare_shifted.py` (about 90 s, 0.35 GB) | action, comparison | fully tested |
| I | [I](appendices/I/README.md) | `../tools/convention.py`; `setup_action.py --selftest` | conventions | fully tested |

`scripts/thermo/` holds the programs of three of these guides; [its own page](scripts/thermo/README.md) lists them with their modules.

Sections 2 and 3 and Appendices B and C describe how the action was determined. The code that did this is in `../code/`, with its own README and regression scripts. It is written in Julia and is not part of this directory. Appendix A (conventions) contains no calculation.

### Longer and optional commands

| command (`scripts/…`) | guide | time, peak memory | status |
|---|---|---|---|
| `flux/fr_shifted.py` (`--constant`: the first 8 of 13 checks) | 4.1 | about 3 min, 0.12 GB (`--constant` 141 s) | previously validated (`--constant` fully tested) |
| `recast/check.py`, after `recast/build.py` | 4.1 | about 30 s, under 0.3 GB | previously validated |
| `recast/check_parallel.py [2097097]` | 4.1 | about 6 min per prime, 0.16 GB | previously validated |
| `flux/certificate.py` (writes `runs/R1/flux/`) | 4.1 | about 20 s, 84 MB | previously validated |
| `fourd/check_fourd.py` (without `--slow`) | 4.2 | about 35 s, 0.1 GB | a subset of `--slow`, which is fully tested |
| `fourd/se7.py --slow` | 4.2, 4.3 | about 5.6 min, 1.7 GB | previously validated (`fourd/se7.py` without `--slow` is fully tested, see the row for `eq:4daction` above) |
| `fourd/parity/reflect.py --configs s7:1,s7:2,s7:3,se7:1 --full s7:1` | 4.2 | about 20 min, 1.7 GB | previously validated |
| `fourd/n010_flux.py` | 4.3 | about 72 s, 0.53 GB | previously validated (`--exact-only` fully tested) |
| `wolframscript -file scripts/fourd/saddles.wls` (Mathematica) | 4.3 | about 456 s, 0.3 GB | previously validated |
| `masses/cc0/so4_point.py` (all 13 checks, parts A, B, C, E) | 4.4 | under 2.5 min, 0.4 GB | fully tested |
| `masses/cc0/check_so4.py`; `masses/cc0/check_aggp.py` | 4.4 | about 2–4 min, 0.5 GB; about 4 min, under 1 GB | previously validated |
| `thermo/ads7_typeb.py` (all sections) | 4.5 | about 164 s, 0.07 GB | previously validated (sections A and D–G fully tested) |
| `thermo/ads7_vacuum_charge.py` | 4.5 | 140 s, 0.1 GB | fully tested; 7 checks and 2 controls are skipped, and the summary says so |
| `thermo/universal_twist.py --slow` | 5.2 | about 2 min, 1.7 GB | previously validated |
| `thermo/extremal_rn.py`; `thermo/extremal_rn.py --slow` | 5.4 | about 2 min, 0.16 GB; about 8 min, 1.9 GB | previously validated |
| `thermo/stu_parts.py D` | 5.2, unequal fluxes | 92 s, 0.14 GB | fully tested |
| `thermo/stu_unequal.py` (all 43 checks) | 5.2, unequal fluxes | about 4–5 min, 1.5 GB | partially tested (every part except C, in separate runs) |
| `julia scripts/torus/test_tau_sector.jl` (needs `../code/`) | D.5 | about 22 min, 0.62 GB | partially tested (a shorter run of three of its checks) |
| `julia --project=scripts/noforce scripts/noforce/integrate.jl --selftest` | D.6 | 22 s, 0.35 GB | fully tested |
| the regeneration of `data/R8/` (`noforce/points.py`, `fit.py`, `integrate.jl`, `integrated.py`) | D.6 | about one core-hour, plus 1–3 min per configuration | not rerun |

### Exit status

A program exits with status 0 when every check it ran passed, and with status 1 when a check failed or an input was missing or had changed. Two programs report checks that need data this release does not contain:

- `fourd/parity/pointwise4d.py` prints `NOT RUN` for its check Q3 and exits with status 3. This is the expected result of a complete run.
- `thermo/ads7_vacuum_charge.py` prints `SKIP` for 7 checks and 2 controls and exits with status 0. Its summary line counts the skipped checks.

Three commands are expected to end with a nonzero status:

- `masses/cc0/compare_c00.py --control` multiplies the prediction by $`1.0005`$ and must report tension at all three orders, with exit status 1.
- `masses/cc0/check_record.py` replays the integral over the one-scalar uplift from its quadrature nodes. These are not distributed, so it stops with status 2 before computing anything.
- `fourd/check_fourd.py --fit` and `--closure` replay stored evaluations of the action. These are not distributed, so both stop with status 1 before any check.

### Not covered

The guides list, under *Limits* or *Not covered*, the statements of their sections that no program here checks. The largest gaps are these:

- the wrapped M5-branes of Sections 4.6–4.7 and Appendix E.8;
- the transgression terms of Appendix E.5;
- the test of four-dimensional supersymmetry in Section 4.2 and Appendices E.2–E.4 (the fits of the reduced action with $`F\neq0`$), which needs stored evaluations of the action at many points; the four-dimensional action itself follows, assuming supersymmetry, from the checks of the row *`eq:4daction` from $`F=0`$*;
- the integral over the uplift with two equal masses in Section 4.4;
- the thermal free energies of Kerr–$`\mathrm{AdS}_4`$ and Kerr–Newman–$`\mathrm{AdS}_4`$, $`\mathrm{AdS}_5`$, Kerr–$`\mathrm{AdS}_7`$ and the other branes of Appendix F.6;
- the exterior integral behind `eq:W3-GqRN`;
- Appendices D.1–D.4 and D.7.

## Layout

| path | content |
|---|---|
| `scripts/<directory>/` | the programs and their modules, in the directories in which they were written |
| `scripts/action_input.py` | checks `input/action/`, and the places where programs may write |
| `data/<id>/` | supplied inputs, each with its source and checksum |
| `examples/` | short examples |
| `SHA256SUMS`, `INVENTORY.md` | the checksums of the published files and the list of files |
| `input/` | written by the setup; not part of the distribution |
| `runs/<id>/` | output of the programs; disposable |

Programs read `input/action/`, `../action/shifted_bilinears.txt` and files under `data/`, and write only under `runs/`. Nothing in `scripts/`, `data/`, `input/` or `../action/` is written by a check.

Modules shared by several groups of programs are `scripts/fourd/evaluate.py` (every operator of the action at a point, exactly modulo a prime), `geometry.py` (exact curvature and four-form of the eleven-dimensional uplift), `cs.py` (the Chern–Simons term on the uplift), `points.py`, `fit.py` and `fourd.py` (configurations, modular arithmetic and the four-derivative basis in four dimensions), and `scripts/flux/weyl96.py` ($`t_8t_8W^4`$ for four-dimensional Weyl tensors, from the action file and from the trace formula).

## Reading inputs and writing output

`examples/example_io.py` reads the weights and the monomials of every operator through `scripts/fourd/evaluate.py` and writes a table to `runs/example/action_summary.txt`:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B examples/example_io.py
```

It ends with `total       1637` and `written runs/example/action_summary.txt` (0.26 s, 30 MB). A program that opens files of the action itself, or reads a supplied input, uses `scripts/action_input.py`:

```python
import importlib.util, sys
from pathlib import Path
VERIFICATION = Path(__file__).resolve().parents[2]          # for scripts/<directory>/<program>.py
spec = importlib.util.spec_from_file_location('verification_action_input', VERIFICATION / 'scripts' / 'action_input.py')
ai = importlib.util.module_from_spec(spec); sys.modules[spec.name] = ai; spec.loader.exec_module(ai)

ACTION = ai.require_action()                                 # input/action/, checked; stops otherwise
table = ai.PUBLIC_ACTION / 'shifted_bilinears.txt'           # read as published
nodes = ai.frozen(VERIFICATION / 'data' / '<id>' / 'nodes.json', '<sha256>')   # a supplied input, checked
out = ai.output_path('<id>', 'result.txt')                   # runs/<id>/result.txt; other paths are refused
```

The coefficients in `input/action/` are written `p//q` and the weights `p/q`. A program parses a coefficient with `Fraction(c.replace('//', '/'))`.
