# H Rewriting the action in a shifted curvature

Anchors: `app:shifted` (Appendix H), `eq:W5-bilinears` (H.1), `eq:W5-shift` (H.2), `eq:W5-shift-traces` (H.3), `eq:W5-recast` (H.4), `eq:W5-T` (H.5), `eq:W5-S8-parallel` (H.6), `eq:W5-A2` (H.7), `eq:W5-L080t` (H.8), `eq:W5-cubic` (H.9), `eq:W5-susy` (H.10). The numbers in parentheses are those of the present build of the paper and may change with pagination. The TeX labels are stable.

**The checks of this appendix are described in the [Section 4.1 guide](../../04-holography/4.1-freund-rubin/README.md)**, which covers §4.1, Appendix E.1 and Appendix H together, because the shifted form is used there on the Freund–Rubin vacua. This page only maps the equations of Appendix H to the steps of that guide. The table of the shifted form is `../action/shifted_bilinears.txt`. It is the same in both conventions and is read as published by `scripts/flux/shifted_table.py`.

| equation | statement | program (step of the Section 4.1 guide) | class |
|---|---|---|---|
| `eq:W5-T`, the counts in the text | 14 contractions quadratic in $`\mathcal R`$, one linear with coefficient $`-\tfrac{464}{45}`$, 59 without $`\mathcal R`$ | `scripts/flux/shifted_table.py` (0.1 s, standard library) | comparison |
| `eq:W5-shift`, `eq:W5-cubic` | the shift is fixed by the terms of class $`(3,2,0)`$: the $`7\times4`$ system has rank 4, and the wrong sign of the $`H_{ab,cd}`$ direction is rejected | `scripts/recast/build.py` (step 8); `scripts/recast/check_parallel.py` (step 10, optional) | action |
| `eq:W5-recast`, `eq:W5-A2`, `eq:W5-L080t` | the published table follows from the action: the algebraic terms in bilinears, the change of basis to the shifted curvature ($`T`$: $`\tfrac{436}{45}\to-\tfrac{464}{45}`$), the remainder linear in $`P_{ab}`$, $`[\nabla,\nabla]G`$ and $`G\wedge G`$ | `scripts/recast/build.py` → `remainder.py` → `compare_shifted.py` (step 8, about 90 s) | action, then comparison |
| `eq:W5-recast` off shell | reverse expansion into the basis of Appendix G | `scripts/recast/check.py` (step 9, optional) | action |
| `eq:W5-S8-parallel` | on the Freund–Rubin vacua: $`J(\mathcal R)=-4346784`$, $`Q(\mathcal R)=-15338160`$, $`\widetilde{\mathcal L}_{(0,8,0)}=19716048`$, sum 31104 | `scripts/flux/fr_shifted.py --constant` (step 7, 141 s) | action |
| `eq:W5-susy` | the two-form part of the commutator of the supercovariant derivative for parallel flux; $`J(\mathcal R^{\rm s})`$ does not give the terms of class $`(3,2,0)`$ | `scripts/recast/check_parallel.py` (step 10, optional) | formula |

Run the commands from `verification/` as described in that guide. `eq:W5-bilinears` and `eq:W5-shift-traces` are definitions and their traces. No program evaluates `eq:W5-shift-traces` separately. The remainder $`\Delta\mathcal L`$ of `eq:W5-recast` is written by `remainder.py` to `runs/R1/recast/shifted_extra.txt` and is not part of the published files.
