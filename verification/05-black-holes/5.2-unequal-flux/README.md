# 5.2 The STU black hole with unequal fluxes, at fixed charge

Anchors:

- `sec:W3-ads4` (Section 5.2): the paragraph "A further test at fixed charge…" with the unnumbered display $`\mathfrak n=-(\tfrac7{20},\tfrac35,\tfrac9{20},\tfrac35)`$, $`N\delta S/S_0=-2.398429\pm0.000002`$, and the exact part "about $`-0.031`$".
- `app:W2-tests` (Appendix E.6): the paragraph "For the unequal fluxes of Section 5.2…", with the branch $`\Delta=\tfrac12(1,1,1,1)+(9,-1,-7,-1)/(2\sqrt{193})`$, the index value $`-\tfrac{63601}{24192}+\tfrac{77495\sqrt{193}}{4669056}`$, the pieces $`-2.37468126`$, $`+0.00675307`$ and $`-0.03050032`$, the residual $`+2.2\times10^{-7}`$ and the uncertainty $`2\times10^{-6}`$.
- The prescription tested: the paragraph on extremal black holes in `app:W2-tests`, `eq:W2-Ndisp` (E.11) and `eq:W2-Phi` (E.12), and the universal-twist paragraph of `sec:holo-mu` (Section 4.3).

The numbers in parentheses are those of the present build and may change with pagination. The TeX labels are stable.

**Coverage: partial, for one horizon.** At the horizon A16 the package checks the following:

- the field-theory value;
- the near-horizon solution and its eleven-dimensional uplift;
- the evaluator and the Chern–Simons pieces on the universal twist;
- the quadrature;
- the sum of the three gravitational pieces against the twisted index.

The integral over $`S^7`$ is **replayed** from a stored table of 752 node values (`../../data/R7/`). It is not recomputed. One node of that table is recomputed from the action, and it agrees exactly. A second horizon, B16, is only set up, not integrated: see *Limits*. The general argument for the prescription, and its exact checks on other horizons, are in `../5.4-extremality/` (`fixed_charge_entropy.py`) and `../5.2-ads4/` (`universal_twist.py`, `twist_action_point.py`).

## Commands

Run from `verification/`, after `python3 setup_action.py` (see `../../README.md`). You need Python 3.9 or later with NumPy, SymPy and mpmath (tested with CPython 3.9.6, NumPy 2.0.2, SymPy 1.14.0 and mpmath 1.3.0). Each program prints one `PASS`/`FAIL` line per check and ends with `<n> passed, <m> failed`. It exits with status 1 on any failure and writes nothing. Every program that reads the action or the supplied data checks it first: `input/action/` by `require_action()`, and `data/R7/` by its SHA-256. Times and memory are for one core of an Apple M1 Max under `nice -n 19`.

```sh
# reader path (about 2.5 min)
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/stu_compare.py        # 4 checks, 1.5 s, 70 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/stu_parts.py F       # 11 checks, 3.6 s, 70 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/stu_parts.py A,E     # 16 checks, 18 s, 75 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/stu_node.py          # 6 checks, 65 s, 1.2 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/stu_parts.py B       # 7 checks, 46 s, 0.14 GB

# optional, longer
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/stu_parts.py D       # 5 checks, 92 s, 0.14 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/stu_unequal.py       # all 43 checks (A-F), about 4-5 min, 1.5 GB
```

`stu_parts.py` runs the named parts of `stu_unequal.py` at the same working precision as the full script. Part C, the float64 evaluator, is only part of the full run.

## What is computed

The units are those of `app:W2-tests`, $`\Lambda=kN\,\delta S/S_0+\tfrac32(k^2-1)/24`$. At $`k=1`$ this is $`\Lambda=N\,\delta S/S_0`$, and on the universal twist $`\Lambda_\text{FT}=-\tfrac{33}{16}`$. The density is integrated over the horizon section, with the internal $`S^7`$ written through the direction cosines $`\mu_a`$ and $`x_a=\mu_a^2`$. The measure of the uplift is $`\sqrt{-g_{11}}=128\,v_1v_2\,\tilde\Delta^{2/3}\mu_1\mu_2\mu_3`$, so the integral is a uniform average over the simplex of $`x`$. The pieces are

```math
\begin{aligned}
\Lambda_\text{loc}&=-\frac{4v_1}{73728}\big\langle\tilde\Delta^{2/3}\mathcal L\big\rangle, \\
\Lambda_\text{ex}&=-\frac{4v_1}{73728}\big\langle\tilde\Delta^{2/3}\mathcal L_\text{ex}\big\rangle, \\
\Lambda_\Phi&=\tfrac32\,k\,\Phi_h,\quad \Phi_h=-\tfrac1{48}\langle T_{7r}\rangle .
\end{aligned}
```

The normalization is that of `universal_twist.py` (`../5.2-ads4/`), where $`\Lambda=-\mathcal L/73728`$ at $`v_1=\tfrac14`$ and the local density 149760 of the universal twist gives $`\Lambda_\text{loc}=-\tfrac{65}{32}`$. $`\mathcal L`$ is the local action with the published weights. $`\mathcal L_\text{ex}`$ is the density of $`-T_{M2}\int A_\text{ex}\wedge X_8`$, and $`\Phi_h`$ is the displacement shift of `eq:W2-Ndisp` at the horizon, counted once.

### `stu_unequal.py`, parts A–F (via `stu_parts.py`)

| part | class | checks | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| A. BPS branch and field theory | formula | A1–A8 | the fluxes $`\mathfrak n`$; the twisted index of arXiv:2210.09318, eqs. (4.44) and (4.36) | the exact critical point in $`\mathbb Q(\sqrt{193})`$ (A16) and $`\Delta=\tfrac1{13}(12,3,4,7)`$ (B16); the real branches, which form one pair $`(\Delta,1-\Delta)`$; $`\Lambda_\text{FT}(\text{A16})=-2.398428730141`$; $`\Lambda_\text{FT}(\text{B16})=-\tfrac{781}{312}`$; near-horizon $`v_1`$, $`v_2`$, $`X_a`$ at 60 digits, with $`S_0/S_0^\text{twist}=2v_2`$ equal to the index ratio | the branch and the index value of `app:W2-tests`; six-digit reference values of $`v_1`$, $`v_2`$, $`X_a`$ from an independent evaluation | exact; $`10^{-55}`$ | A4: the other branch gives $`-2.8596`$ (A16); A5: the twist gives $`-\tfrac{33}{16}`$; A8: rationalizing a 10-digit $`\Delta`$ changes the fluxes |
| B. Uplift | formula | B1–B4 | the $`\mathrm{U}(1)^4`$ uplift of hep-th/9903214 with the data of A | at an internal point of $`S^7`$: the 11d Einstein and Maxwell equations (residual $`<10^{-50}`$); the Wick parity; the measure above | — | $`10^{-50}`$ | B4: the opposite sign of the fibre flux violates the Maxwell equation (4.25) |
| C. Evaluator (full run only) | action | C1–C4 | `input/action/` | float64 contractions against the exact density $`\tilde\Delta^{8/3}\mathcal L`$ of a rational configuration (`stu_bh.py`, configuration A at $`\mu=(\tfrac13,\tfrac25,\tfrac14)`$); the universal twist 149760; equality between U(2)-equivalent points at A16 | the exact rational stored in `stu_bh.py` | $`10^{-9}`$ relative; $`0.2`$ absolute | C2: reversed frame 172800; C4: one $`G^8`$ coefficient times $`1+10^{-6}`$ |
| D. $`A_3\wedge X_8`$ | action ($`X_8`$ only) | D1–D5 | `stu_cs.py`: $`A_\text{ex}`$ and the transgression of $`X_8`$ from the round product | on the twist: $`\mathcal L_\text{ex}=2880`$ ($`\Lambda_\text{ex}=-\tfrac5{128}`$) and $`\Phi_h=\tfrac1{192}`$ ($`\Lambda_\Phi=\tfrac1{128}`$) at two nodes; at A16: $`G-\mathrm dA_\text{ex}`$ has no fibre part and $`G_\text{coh}=v_2`$ is independent of $`\mu`$ | the units of `app:W2-tests`: $`+\tfrac5{192k}`$, $`-\tfrac1{192k}`$ | $`10^{-30}`$ | D3: without $`(\mathrm{tr}R^2)^2`$, $`\Phi_h=\tfrac1{96}`$; D5: $`\mu`$ instead of $`\mu^2`$ in $`A_\text{ex}`$ |
| E. Quadrature | formula | E1–E3 | `stu_quad.py`: Gauss–Legendre rules along the level sets of $`\tilde\Delta`$ | $`\langle\tilde\Delta^{-12}\rangle`$ against its exact Hermite–Genocchi value; the two-dimensional rule of A16 equals the three-simplex rule | Hermite–Genocchi | $`10^{-11}`$; $`10^{-14}`$ | E2: too few nodes miss by $`1.6\times10^{-3}`$ |
| F. Stored A16 table | replay | F1–F7 | `data/R7/A16_nodes.json`, `A16_summary.json` | per rule (8,8), (12,10), (16,12): $`\Lambda_\text{loc}`$, $`\Lambda_\Phi`$, $`\Lambda_\text{ex}`$ and their convergence; float64 roundoff (equivalent points, plain against exact summation); classes adding up to the total with the published weights; the certified node | the certificate (exact at frame data rounded to $`2^{-112}`$, 52 primes) | $`10^{-6}`$; $`10^{-9}`$ relative | — (see `stu_node.py` N5) |

### `stu_compare.py`: the comparison (replay, then comparison)

The program sums the stored table with the formulas of part F and compares the result with $`\Lambda_\text{FT}`$ of part A. On rule (16,12) it prints $`\Lambda_\text{loc}=-2.37468126025`$, $`\Lambda_\Phi=+0.00675306885`$, $`\Lambda_\text{ex}=-0.03050032121`$ and the sum $`-2.39842851261`$. The index gives $`-2.39842873014`$.

| check | statement | tolerance |
|---|---|---|
| P1 | the three pieces to the printed eight decimals; the exact part is about $`-0.031`$ | last printed digit |
| P2 | $`\Lambda_\text{grav}=-2.398429`$; $`\Lambda_\text{grav}-\Lambda_\text{FT}=+2.18\times10^{-7}`$ (printed $`+2.2\times10^{-7}`$), below the uncertainty $`2\times10^{-6}`$ | $`2\times10^{-6}`$ |
| P3 | on rule (12,10): residual $`+1.59\times10^{-7}`$; the two rules differ by $`5.9\times10^{-8}`$ | $`2\times10^{-6}`$ |
| P4 | controls: without the exact part ($`+0.0305`$), without the Page shift ($`-0.00675`$), with the shift counted twice ($`+0.00675`$); the other branch of the index ($`-0.461`$) | fails by more than $`100\times`$ |

The field-theory value was known before the gravity calculation. Nothing was fitted, and the residual is reported unadjusted.

### `stu_node.py`: one node recomputed from the action (action)

The program takes node 85 of rule (12,10), the node of the exact certificate, and checks it in five steps:

1. It regenerates the node and its weight from `stu_quad.rule2` (N0).
2. It recomputes the 11d frame data and all 15 classes with the code that produced the table, using the weights of `input/action/`. It compares them with the stored values (N1: field equations $`2\times10^{-60}`$; every class and the total agree exactly in this environment; tolerance $`10^{-9}`$ relative).
3. It compares the total with the exact certified value (N2: relative $`1.4\times10^{-11}`$).
4. It recomputes the $`A_3\wedge X_8`$ pieces at 60 digits (N3: equal to all 35 stored digits).
5. It runs two controls: a doubled $`G^8`$ coefficient changes the class by a factor 90 (N4), and the stored values of node 86 differ by $`0.43`$ relative (N5).

`--rule` and `--node` select another node. N2 is skipped there, because no certificate exists for that node.

### Inputs and outputs

- **First assumed inputs.** The fluxes $`\mathfrak n`$ and the twisted index of arXiv:2210.09318 (field theory). The STU near horizon and its uplift (hep-th/9903214). The published action in `input/action/` (parts C, D through $`X_8`$, and `stu_node.py`). The stored node table and certificate (parts F and `stu_compare.py`).
- **Last independently computed quantities.** $`\Lambda_\text{FT}`$ in closed form (A2). The 11d field equations and the measure (B). One node of the table, recomputed from the action (`stu_node.py`). The sum $`\Lambda_\text{loc}+\Lambda_\Phi+\Lambda_\text{ex}`$ from the stored nodes (`stu_compare.py`).

## Limits

- **The integral is replayed, not recomputed.** The table holds 752 nodes. Recomputing it takes about 17 s per node for the local action and 10 s for the Chern–Simons pieces on one core, i.e. about 6 core-hours, with 1.3 GB per process. The exact certificate takes 60–110 s per prime for 52 primes. The node driver `stu_nodes.py` is included and runs any node (`--point A16 --rule 12,10 --worker i/n`, output to `runs/R7/`). The program that collects node logs into the table and the exact certificate are not included. `stu_node.py` recomputes one node, which agrees exactly, so the table can be spot-checked at any node.
- **The residual.** The gravity sum misses the index by $`+2.2\times10^{-7}`$ ($`+1.6\times10^{-7}`$ on the coarser rule). The two finest rules differ by $`6\times10^{-8}`$. The float64 estimates of part F are $`1.1\times10^{-7}`$ rms from the equivalent points and $`5\times10^{-7}`$ from plain against exact summation of the coefficients. The certified node shows a relative roundoff of $`10^{-11}`$ per node, multiplied by the cancellation between classes of order $`10^6`$. The quoted uncertainty $`2\times10^{-6}`$ extrapolates these. It is an estimate, not a bound, and the package does not separate roundoff from quadrature error in the residual.
- **Cancellation.** On rule (16,12) the $`G^8`$ class gives $`-2634186.51`$ and $`\mathcal L_{(1,6,0)}`$ gives $`+2448098.76`$, while the total is $`-2.37`$ (part F, per class). The comparison therefore requires a relative accuracy of about $`10^{-12}`$ in each of these classes.
- **B16 is not integrated.** For $`\mathfrak n=-(\tfrac15,\tfrac12,\tfrac35,\tfrac7{10})`$ the package checks only the following: the exact branch, $`\Lambda_\text{FT}=-\tfrac{781}{312}`$, $`v_2=\sqrt7/5`$ and the near-horizon data (part A); and the uplift, the field equations and the measure at one internal point (part B). No local action or Chern–Simons piece is integrated over $`S^7`$ for B16. The paper quotes no B16 value. B16 has no U(2) symmetry and would need the three-dimensional rule `stu_quad.rule3`. Part E tests that rule on $`\langle\tilde\Delta^{-12}\rangle`$ only.
- **Not covered.** Other unequal-flux horizons, electric charges, $`k>1`$ and higher genus at fixed fluxes are not covered. Neither is any statement of `eq:W2-STU` (the STU $`D`$-term function $`h`$), which has no released program.
- **Inputs reused as comparisons.** The six-digit near-horizon values in A6 come from an independent evaluation and are compared with 60-digit values computed here. They are checks, not inputs. `stu_compare.py` reuses the closed form of A2 as its target.
