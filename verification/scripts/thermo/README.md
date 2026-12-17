# `scripts/thermo/`: black holes, AdS₇ and the STU horizon

This directory holds the programs of three groups of checks. Each program belongs to a section guide, which states what it computes, its inputs, expected output, tolerances and limits. This page lists the files and how they depend on each other. Run every command from `verification/`, one program per process, as described in `../../README.md`.

## Entry points

| program | guide | class | reads | default run | status |
|---|---|---|---|---|---|
| `check_phases.py` | [5.1](../../05-black-holes/5.1-method/README.md), [5.3](../../05-black-holes/5.3-ads57/README.md), [5.4](../../05-black-holes/5.4-extremality/README.md) | formula | nothing (the $`\xi_n`$ of `tab:W3-reduced` are inputs) | 12 checks, 2 s, 80 MB | fully tested |
| `universal_twist.py` | [5.2](../../05-black-holes/5.2-ads4/README.md) | formula; action with `--slow` | `input/action/` with `--slow` only | 22 checks, 46 s, 0.12 GB; `--slow` 27 checks, about 2 min, 1.7 GB | default fully tested; `--slow` previously validated |
| `twist_action_point.py` | [5.2](../../05-black-holes/5.2-ads4/README.md) | action | `input/action/` | 3 checks, 29 s, 1.7 GB | fully tested |
| `extremal_rn.py` | [5.4](../../05-black-holes/5.4-extremality/README.md), [5.2](../../05-black-holes/5.2-ads4/README.md) | formula; action with `--slow` | `input/action/` with `--slow` only | `--configs E1`: 15 checks, 26 s, 0.13 GB; all five near horizons: 23 checks, about 2 min; `--slow` 46 checks, about 8 min, 1.9 GB | `--configs E1` partially tested; the others previously validated |
| `fixed_charge_entropy.py` | [5.4](../../05-black-holes/5.4-extremality/README.md) | formula | nothing | 42 checks, 88 s, 0.12 GB | fully tested |
| `ads7_typeb.py` | [4.5](../../04-holography/4.5-ads7/README.md) | formula, then comparison | nothing | `--sections D,E,F` 24 checks, 3 s; `--sections G` 13 checks, 7 s; all sections 115 checks, about 164 s, 0.07 GB | sections A, D–G fully tested; the whole run previously validated |
| `ads7_vacuum_charge.py` | [4.5](../../04-holography/4.5-ads7/README.md) | formula, then comparison | nothing by default | 27 checks pass, 7 checks and 2 controls skipped; 140 s, 0.1 GB | fully tested (default run) |
| `stu_compare.py` | [5.2, unequal fluxes](../../05-black-holes/5.2-unequal-flux/README.md) | replay, then comparison | `data/R7/` | 4 checks, 1.5 s, 70 MB | fully tested |
| `stu_parts.py` | [5.2, unequal fluxes](../../05-black-holes/5.2-unequal-flux/README.md) | parts A–F of `stu_unequal.py` | `data/R7/` for F; `input/action/` for C | `F` 3.6 s; `A,E` 18 s; `B` 46 s; `D` 92 s | A, B, D, E, F fully tested; C previously validated |
| `stu_node.py` | [5.2, unequal fluxes](../../05-black-holes/5.2-unequal-flux/README.md) | action | `input/action/`, `data/R7/` | 6 checks, 65 s, 1.2 GB | fully tested |
| `stu_unequal.py` | [5.2, unequal fluxes](../../05-black-holes/5.2-unequal-flux/README.md) | all parts A–F | `input/action/`, `data/R7/` | 43 checks, about 4–5 min, 1.5 GB | partially tested (all parts except C, run separately) |

Every program prints one `PASS` or `FAIL` line per check and a final count, and exits with status 1 if a check fails. `ads7_vacuum_charge.py` exits with status 0 when its last part is skipped: the black-hole rows it compares with are not distributed, and the summary line reports the skipped checks. No program in this directory writes a file.

## Modules

| module | used by | content |
|---|---|---|
| `stu_eval.py` | `stu_unequal.py`, `stu_node.py`, the modules below | the BPS branch and the near-horizon data from the fluxes; the frame components of the uplift at an internal point; the local action at that point |
| `stu_cs.py` | `stu_unequal.py`, `stu_nodes.py` | the two pieces of $`A_3\wedge X_8`$ on the STU near horizons |
| `stu_quad.py` | `stu_unequal.py`, `stu_nodes.py`, `stu_cs.py` | quadrature on the internal simplex along the level sets of the warp factor |
| `stu_nodes.py` | same | the BPS horizons A16 and B16, the quadrature nodes and the evaluation of one node. As a program it produced the node table of `data/R7/` (about 6 core-hours); that production run is not part of the checks |
| `stu_bh.py` | part C of `stu_unequal.py` | rational STU configurations and the exact reference value of the rational-point control. It sets the mpmath precision to 90 digits when imported; `stu_parts.py` resets the precision to 60 digits before each part. Its own regression (17 checks, 50 s; `--slow` 21 checks, 366 s, 1.7 GB) is previously validated |

The programs put `../fourd/` on the import path and use its shared modules: `geometry.py` (all programs that build an uplift), `cs.py` (`extremal_rn.py`, `universal_twist.py`, `fixed_charge_entropy.py`), and `evaluate.py` with `fit.py` and `fourd.py` wherever the action is evaluated. `stu_unequal.py` and `ads7_vacuum_charge.py` load `../action_input.py` by path for the checksums of supplied data. Several of these module names also occur in other directories, so two programs are never run in one process.
