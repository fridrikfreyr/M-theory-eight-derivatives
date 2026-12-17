# G The full eight-derivative action: the files, their weights and conventions

Anchors: `app:action` (Appendix G), `eq:W5-S8` (G.1), `eq:W5-L8` (G.2), `eq:W5-J` (G.3), `eq:W5-Edef` (G.4), `eq:W5-CS` (G.5), `eq:W5-t8` (G.6), `eq:W5-E` (G.7), `tab:W5-terms` (Table 15) and the displays `eq:W5-L222` to `eq:W5-L080`. The numbers in parentheses are those of the present build of the paper and may change with pagination. The TeX labels are stable.

**What this appendix states.** The action is the sum `eq:W5-L8` of the classes, with the weights of `tab:W5-terms`: $`\tfrac14`$ for $`E`$, $`4`$ and $`-1`$ for the two Chern–Simons monomials of `eq:W5-CS`, and 1 for every other term. The monomials of each class are those of the published file `../action/<name>.txt`, with the numbers of monomials in the last column of `tab:W5-terms`, 1637 in total. $`\mathcal L_{(2,2,2)}`$ and $`\mathcal L_{(0,4,4)}`$ are 16 and $`\tfrac83`$ times the tensor structures (3.2) and (3.3) of Peeters, Plefka and Stern [hep-th/0507178].

Appendix G contains no calculation of its own. Every program of this directory evaluates the action from these files. The checks below concern the files themselves.

## Commands (Python, standard library; from `verification/`)

```sh
python3 ../tools/convention.py identify ../action        # the weights: conventions of the paper
python3 ../tools/convention.py check ../action           # round trip paper -> derivation -> paper; PASS
python3 setup_action.py                                  # input/action/ in the conventions of the derivation
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B examples/example_io.py      # monomials per class; total 1637
for f in ../action/*.txt; do case $f in *weights.txt|*shifted*) continue;; esac; \
  printf '%-14s %s\n' "$(basename "$f" .txt)" "$(grep -cv -e '^#' -e '^[[:space:]]*$' "$f")"; done
```

Each command takes under a second. The translator and the setup are described in `../../README.md` and `../../../README.md`, which own them. The expected output of the first command is

```
../action: complete, conventions of the paper (weights E 1//4, B32 1, B33 1, C_trR4 4, C_trR2sq -1)
```

The loop prints the last column of `tab:W5-terms`: `t8t8R4` 36, `E` 25, `B32` 11, `B33` 10, `Lodd` 1, `C_trR4` 1, `C_trR2sq` 1, `G2R3` 24, `g231` 41, `g142` 138, `g053` 69, `g240` 118, `g151` 237, `g062` 346, `g160` 172, `g071` 260, `g080` 147. `example_io.py` ends with `total       1637`.

| statement | class | command | what it shows | limit |
|---|---|---|---|---|
| weights of `tab:W5-terms` and `eq:W5-CS` | comparison | `convention.py identify ../action` | the files carry $`\tfrac14`$, 4, $`-1`$ and 1 elsewhere, and are complete | it identifies the convention; it cannot detect a wrong coefficient |
| numbers of monomials of `tab:W5-terms` | comparison | the loop above; `example_io.py` | 36, 25, …, 147; total 1637 | counts only |
| conventions of the derivation, used by every program | setup | `setup_action.py`, `convention.py check` | the translation (sign of every monomial with $`\epsilon`$, the factors 16 and $`\tfrac83`$ of B32 and B33 moved into the weights, the Chern–Simons sign moved into the weights) and its inverse return the published files | a round trip passes for any coefficients |
| `eq:W5-Edef`: $`E=16L_4`$ | action | `scripts/flux/fr_split.py`, check "L4 part from the definition of E" ([Section 4.1 guide](../../04-holography/4.1-freund-rubin/README.md)) | the constant part of `E.txt` with weight $`\tfrac14`$ on the Freund–Rubin vacuum equals $`\tfrac14\cdot2^8\,4!`$ times the sum over 4-matchings of its diagonal curvature operator | one background |
| sign of $`X_8`$ in `eq:W5-CS` | formula | `scripts/flux/x8_sign.py` ([Section 4.1 guide](../../04-holography/4.1-freund-rubin/README.md)) | $`X_8=-\tfrac1{48}(p_2-\tfrac14p_1^2)`$ and its Pontryagin numbers | does not read the Chern–Simons files |

The checks that the files carry the coefficients printed in Appendix G are part of the build of the release, which compares the files with the source of the appendix and with the files of the derivation. These comparisons need the TeX source and are not commands of this directory.

## Further checks in the derivation code (Julia, `../code/`)

These are not part of this directory. They are listed because they test statements of Appendix G that no Python program here tests. Commands and resources are in [`code/README.md`](../../../code/README.md) of the public repository. They were run on the derivation's own files, not in a public copy of this directory.

| statement | program | what it shows | time, memory |
|---|---|---|---|
| the factors 16 and $`\tfrac83`$ of `eq:W5-J` | `code/contact/pps.jl`, in `code/contact/test_contact.jl` (claims C6, C6b of 11); $`t_8t_8R^4`$ itself in `code/eight/test_eight.jl`, claim E1 | the brackets (3.2) and (3.3) of Peeters, Plefka and Stern give $`-12`$ and $`-72`$ times $`stu\,M_\text{tree}`$, against $`-192`$ for $`t_8t_8R^4`$ in the conventions of the derivation | 40 s, 2.2 GB |
| the weights of $`E`$ and of the two Chern–Simons monomials | `code/eight/fivegravitons.jl`, in `code/eight/test_eight.jl` (45 claims) | at five points supersymmetry fixes the relative weights of $`t_8t_8R^4`$, $`E`$ and the two Chern–Simons monomials | 18 min, 2.4 GB |
| the published files are the output of the derivation | `code/eight/exchange.jl --action DIR` and the files `code/eight/basis_*.txt` | the operators through six fields and the weights are written by the code; the seven- and eight-field operators, and the five- and six-field operators used as inputs, are stored in `code/eight/`, and up to terms with coefficient zero they are the files of `input/action/` | 5 s |

The last row has no command that compares the two sets of files in a public copy. A comparison of the ten stored operator files of `code/eight/` with `input/action/`, with terms of coefficient zero dropped, was run once on a disposable copy of the public tree and found them equal, with a control in which one coefficient was changed.
