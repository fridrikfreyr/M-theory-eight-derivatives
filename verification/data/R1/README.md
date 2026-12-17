# Supplied inputs for Section 4.1 and Appendix E.1

| file | SHA-256 | content |
|---|---|---|
| `g160.txt` | `4d490587343b4961b9d7bfddb7b497577812f0ae86666281e2c96818589325e8` | the class $`(1,6,0)`$ of the action rewritten with the commutator $`U_{abijkl}=[\nabla_a,\nabla_b]G_{ijkl}`$: 1 term with explicit curvature, 173 commutator terms, 63 Ricci corrections (237 rows) |
| `g240.txt` | `8d338bf15d0ee2fa2354e8500d4123410061d333ca1cab8732248b9672677b34` | the class $`(2,4,0)`$ rewritten in the same way: 17, 102 and 36 rows (155 rows) |

**Source.** Both files were produced from the operator files of the action, in the conventions of the derivation, by `scripts/flux/certificate.py`, which solves the commutator and cyclic relations exactly with sparse rational elimination in SymPy. They were not edited afterwards. To regenerate them, run `python3 scripts/flux/certificate.py` from `verification/`; it writes to `runs/R1/flux/`.

**Format.** The line format is that of the operator files: an exact rational coefficient followed by factors `R:abcd`, `G:abcd` and `U:abijkl`. Every index letter occurs twice and is summed with the metric, and every row has weight one. The three sections (explicit curvature, commutators, Ricci correction) are added together. The Ricci corrections are the terms that contain a trace of the curvature. On a background with parallel flux, $`U=0`$.

**Use.** `scripts/flux/verify.py` reads both files through `action_input.frozen` with the checksums above. It compares each file with `input/action/g160.txt` or `g240.txt` by polarizing the curvature into symmetric squares, without using any identity. This is the check "g160/g240 symmetric squares" in `scripts/flux/check_flux.py`. The coefficients are exact, so the files carry no uncertainty and no units.
