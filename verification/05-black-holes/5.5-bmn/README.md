# 5.5 The BMN mass deformation of the thermal D0-brane

Anchors: `sec:W3-branes` (Section 5.5), `eq:W3-b0` (5.14), `eq:W3-bmn` (5.16), and the paragraph *The BMN mass* of `app:W3-branes` (Appendix F.6). The equation and section numbers in parentheses are those of the present build of the paper and may change with pagination; the TeX labels are stable.

**Claim.** On the deconfined thermal branch of the BMN matrix model that reduces to the BFSS solution at $`\mu=0`$, the genus-one corrections to the free energy and the energy at fixed $`N`$, $`\lambda`$ and $`\mu`$ are, with $`t=T/\lambda^{1/3}`$ and $`x=\mu/T`$,

```math
\begin{aligned}
\frac{\delta F}{\lambda^{1/3}}&=t^{2/5}\big[f_0+f_2x^2+O(x^4)\big], \\
\frac{\delta E}{\lambda^{1/3}}&=t^{2/5}\big[\tilde e_0(0)+b_2x^2+O(x^4)\big],
\end{aligned}
```

with $`f_2\simeq0.209891`$, $`b_2=\tfrac{13}{5}f_2\simeq0.545716`$ and $`f_0=\tfrac53\tilde e_0(0)`$, $`\tilde e_0(0)=-\tfrac{61}{140}\,14^{3/5}15^{1/5}\pi^{2/5}`$.

**Coverage: full for $`\tilde e_0(0)`$, $`f_2`$, $`b_2`$ and the split of $`f_2`$ quoted in F.6; none for the other results of F.6** (see *Limits*).

## Commands

From `verification/`, after the setup of `../../README.md` (`python3 setup_action.py`). Python 3.9 or later with SymPy and mpmath (tested: CPython 3.9.6, SymPy 1.14.0, mpmath 1.3.0 with its pure-Python backend). NumPy is not used.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/bmn/check_inputs.py     # 6 s, 60 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/bmn/check_bmn.py        # 98 s, 83 MB
```

Drop `-s` if SymPy and mpmath are installed in the user site. Both programs print one `PASS` or `FAIL` line per check and one line per control, end with `0 failures; <time> s`, and exit with status 1 if a check fails or a control passes. They read `input/action/` only, after checking it, and write nothing. To keep a log, `mkdir -p runs/R2` and append `| tee runs/R2/check_bmn.log`.

`check_inputs.py` is the fast part: what is read from the action and the BFSS coefficient. `check_bmn.py` is the complete regression (16 checks, 9 controls); below, its checks are numbered in the order in which they are printed. Time and memory were measured on one core of an Apple M1 Max under `nice -n 19`.

## What is computed, step by step

The first assumed inputs are the four operator files `t8t8R4`, `E`, `G2R3`, `B32` with their weights (read from `input/action/`), the two-derivative reduced action and the uplift of the thermal branch of Santos [arXiv:2610.02305], the normalization $`b_1=1/((2\pi)^4\,9\cdot8192)`$ of the eight-derivative action, and the dictionary of the D0-brane (both in `integrate.py`). The last independently computed quantity is $`f_2`$; $`b_2`$ follows from it by the thermodynamic step 8. The check of $`a_2`$ also prints $`\tfrac32a_2=-0.476528`$, the coefficient that Costa, Greenspan, Penedones and Santos [arXiv:1411.5541] quote as $`-0.4765`$ in their normalization of the mass; it is printed, not asserted.

| step | class | module, check | first input | output | reference (source) | tolerance | control |
|---|---|---|---|---|---|---|---|
| 1. Response coefficients | action | `forms.py`, `evaluator.py`; `check_inputs.py`; checks 10–11 | the four operator files and weights | exact rationals: $`J_0`$ of $`t_8t_8R^4`$ and $`E`$ on the background, their linear response to the sectional curvatures, the $`G^2R^3`$ form on 4 components of $`G_4`$ and the $`\mathcal B_{(3.2)}`$ form on 24 components of $`\nabla G_4`$ | Euler homogeneity $`\sum K R_0=4J_0`$ | exact | `check_inputs.py`: the plain `Fraction(c)` parser refuses the coefficients `20//9`, `-40//9` of `G2R3` |
| 2. BFSS coefficient | action, then comparison | `integrate.I0`; check 1 | $`J_0`$, $`b_1`$, dictionary | $`\tilde e_0(0)=\tfrac35f_0`$ | `eq:W3-b0` | $`10^{-35}`$ | Euler weight $`-\tfrac14`$ in place of $`+\tfrac14`$ gives $`-4.538`$ (the value quoted after `eq:W3-b0`) |
| 3. Two-derivative branch | formula | `radial.py`; checks 2–7 | reduced action of the thermal branch | radial equations at orders $`s`$, $`s^2`$ ($`s=7x/16\pi`$), their series solution matched at $`w=0.535`$ with 160 terms, $`a_2`$ | Euler–Lagrange equations of the reduced action (exact, sympy); closed form of $`a_2`$ in F.6; first law, Smarr | $`10^{-30}`$–$`10^{-35}`$ | source coefficient $`[w^3]U_3=0`$; Smarr with the wrong coefficient |
| 4. Eleven-dimensional fields | formula | `uplift.py`, `geom.py`; checks 8–9 | uplift of the branch | metric to order $`s^2`$, $`G_4`$ to order $`s`$, at a point | 11d Einstein and four-form equations at $`(r,\zeta)=(1.37,0.31)`$, $`(2.9,0.77)`$ | $`10^{-30}`$ | $`A_1`$ shifted; $`\omega_3-\omega_6`$ shifted; $`G_4`$ scaled by 1.01 |
| 5. Density at order $`s^2`$ | action | `density.py`; check 12 | steps 1 and 4 | $`\sqrt{-g}\,(\mathcal J_M+\mathcal L_{(3,2,0)}+16\mathcal B_{(3.2)})`$ at order $`s^2`$, by sector | finite differences of the full curvature at $`s=10^{-8},10^{-9}`$ | relative $`10^{-16}`$, error falling as $`s^2`$ | $`E`$ response without the pairs containing the M-theory circle |
| 6. Radial and angular quadrature | action | `integrate.py`, `quad.py`; checks 13–14 | step 5 | $`f_0`$, $`f_2`$ and the six sector parts | reference values of $`f_0`$, $`f_2`$ (below) | $`f_2`$: $`10^{-15}`$; $`f_0`$: $`10^{-35}`$ | — |
| 7. The $`\mathbf{44}`$ | action | check 15 | step 5 with $`[w^3]U_3=\tfrac4{27}`$ and $`0`$ | $`\zeta`$-integrated density at $`r=1.2`$, $`2.0`$ | independence of the source of the $`\mathbf{44}`$ | relative $`10^{-30}`$ | the same comparison at one $`\zeta`$ differs |
| 8. Energy at fixed $`\mu`$ | formula | check 16 | $`f_0`$, $`f_2`$ of step 6 | $`\delta E=\delta F-T\partial_T\delta F`$ at fixed $`\mu`$: $`\tilde e_0(0)=\tfrac35f_0`$, $`b_2=\tfrac{13}5f_2`$ | numerical derivative at $`t=0.7`$, $`\mu=0.3`$ | $`10^{-30}`$ | derivative at fixed $`x=\mu/T`$ |

**Quadrature (step 6).** $`f_2`$ is an integral over $`r\in[1,\infty)`$ and the angle $`\zeta\in[0,1]`$ of $`S^8\supset S^2\times S^5`$, done by Gauss–Legendre in $`w=1/r`$ on $`[0,0.535]`$ and $`[0.535,1]`$ with 12 nodes each, and 8 nodes in $`\zeta`$, at 40 digits. The regression compares the result with reference values computed in advance with 30 and 40 nodes per segment and 200–260 series terms at 40–50 digits (three runs that agree in $`f_2`$ to better than $`10^{-38}`$; not part of this package):

```
f2 reference  0.2098909598426055007130096202307372724437
f0 reference -9.611818717324213165804658691370683006466
```

The 12-node value, $`0.20989095984260551829`$, differs from the reference by $`1.8\times10^{-17}`$, within the tolerance $`10^{-15}`$ of the check. This comparison of 12 nodes with 30–40 is the resolution test behind the printed value: it establishes $`f_2`$ to about fifteen digits, far more than the six printed in `eq:W3-bmn`. $`f_0`$ involves no quadrature: it is $`J_0`$ times constants, and the comparison at $`10^{-35}`$ tests arithmetic only.

**Sectors (F.6).** The program prints the six parts of $`f_2`$ and the two sums. In the basis of Appendix G, $`\mathcal J_M`$ (the four sectors `t8_g`, `t8_R`, `E_g`, `E_R`: measure and curvature response of $`t_8t_8R^4`$ and $`\tfrac14E`$) gives $`0.385037`$, $`\mathcal L_{(3,2,0)}`$ (`G2R3`) $`-0.108825`$, and $`16\,\mathcal B_{(3.2)}`$ (`B32`) $`-0.066321`$, the three numbers of F.6. Their ratio, $`0.175146/0.385037=0.455`$, is the reduction of the curvature contribution by about 45% quoted after `eq:W3-bmn`. Only the sum is invariant under field redefinitions.

**Thermodynamics (step 8).** The constant term of $`\delta F`$ scales as $`T^{2/5}`$ and the quadratic term, $`f_2\mu^2T^{-8/5}`$, as $`T^{-8/5}`$ at fixed $`\mu`$, so $`1-T\partial_T`$ multiplies them by $`\tfrac35`$ and $`\tfrac{13}5`$. The control holds $`x=\mu/T`$ fixed instead; then both terms scale as $`T^{2/5}`$ and the quadratic coefficient comes out as $`\tfrac35f_2`$, which fails the check.

**The $`\mathbf{44}`$ (step 7).** At order $`s^2`$ the squashing mode of $`S^8`$ in the $`\mathbf{44}`$ of $`SO(9)`$ enters linearly. It is an $`l=2`$ harmonic and integrates to zero over $`\zeta`$, so $`f_2`$ does not depend on its source condition (and on the finite counterterm that fixes it). The check compares two solutions with different sources after the $`\zeta`$ integral; at a single $`\zeta`$ they differ.

## Expected output

`check_inputs.py`: 6 PASS, 2 controls, `0 failures`, among them

```
      monomials: t8t8R4 36, E 25, G2R3 24, B32 11
      J0: t8t8R4 474647040, E 226437120
PASS  BFSS: b0 = 3 f0/5 equals the closed form of eq:W3-b0   b0 = -5.767091230394527899482795
      control: reversed Euler weight (-1/4) FAILS as it should   b0 = -4.538039
```

`check_bmn.py`: 16 PASS, 9 controls, `0 failures`, among them

```
PASS  f2 reproduces the frozen value (12 nodes per radial segment)   f2 = 0.20989095984260551829
      explicit flux (G2R3 + B32): -0.175146022823411024   curvature (J_M): 0.385036982666016543
PASS  Delta E = Delta F - T dF/dT at fixed mu gives b0 = 3f0/5, b2 = 13f2/5
```

The lines `sha256 ...` print the checksums of the files in `input/action/` that were read; they identify the input of the run and are not compared with anything.

## What is read from the action, and what is supplied

Read from `input/action/`: the monomials of `t8t8R4`, `E`, `G2R3`, `B32` and their weights 1, $`\tfrac14`$, 1, 16 (`evaluator.read`, `evaluator.weights`). The weight $`\tfrac14`$ of $`E`$ is also written into the code in two places: in $`f_0`$ (`integrate.I0`) and in the finite-difference check. The parity-odd evaluation is not implemented: `evaluator.py` refuses files with $`\epsilon`$.

Supplied in the code: $`b_1`$ and the conversion $`f=-(b_1/2\pi)(4\pi/7)^{2/5}(240\pi^5)^{1/5}I_9`$ with $`s=7x/(16\pi)`$ (`integrate.py`); the reduced action, the radial gauge and the uplift (`radial.py`, `uplift.py`, transcribed from Santos); the source condition $`[w^3]U_3=\tfrac4{27}`$; the closed forms of $`a_2`$ and $`\tilde e_0(0)`$ and the reference values above, which are used only for comparison.

Not evaluated: the other thirteen operators. Their absence at order $`\mu^2`$ is argued, not computed. The four-form is odd in $`\mu`$ and the free energy is even (a reflection of $`S^5`$ with $`C\to-C`$ maps $`\mu\to-\mu`$). Hence the Chern–Simons terms (linear in $`C`$; also $`X_8=0`$ on the $`SO(9)`$-invariant background), $`\mathcal L_\text{odd}`$ (three $`\nabla G_4`$) and the classes `g231`, `g053`, `g151`, `g071` (an odd number of four-form factors) do not contribute at any even order. $`\mathcal B_{(3.3)}`$, `g142` and `g240` have four four-form factors and start at $`\mu^4`$, `g062` and `g160` at $`\mu^6`$, `g080` at $`\mu^8`$.

## Limits

- First order in $`\ell_p^6`$, on the two-derivative solution at fixed $`T`$, $`\mu`$, $`N`$; boundary terms of the eight-derivative action are assumed to vanish (the density falls off as $`r^{-19}`$ or faster); small $`x`$, non-rotating branch connected to BFSS, regular horizon.
- Only the order $`x^2`$. The terms of order $`x^4`$ and higher, where $`\mathcal B_{(3.3)}`$ and the classes with four or more four-forms first enter, are not computed.
- The reference values of $`f_0`$, $`f_2`$ come from a production run that is not included. The regression establishes agreement to $`10^{-15}`$ at 12 nodes; it does not reproduce the 40-digit values.
- The representation of $`f_2/f_0`$ by two moments of the linear solution quoted in F.6 is not checked here.
- The other results of F.6 and of Section 5.5 have no check in this package: the rotating D0-brane (`eq:W3-d0rot`, `eq:W3-d0small`, Table `tab:W3-d0rot`), the genus-zero coefficient $`e_1(0)`$ of `eq:W3-FD0`, the D2-brane (`eq:W3-b0D2`) and the D4/M5-brane (`eq:W3-sigmaD4`, Table `tab:W3-d4`). Their general $`\mathcal L_G`$ content needs separate evidence.

## Files

`scripts/bmn/`: `check_bmn.py` (regression), `check_inputs.py` (inputs and BFSS), `evaluator.py` (exact contraction of the operator files in an orthonormal frame), `forms.py` (response coefficients on the background), `radial.py` (radial equations and series solution), `uplift.py`, `geom.py` (eleven-dimensional fields and curvature at a point), `dual.py`, `jets.py` (numbers $`a+b\,s^2`$ and second-order Taylor jets), `density.py` (the density at order $`s^2`$), `quad.py`, `integrate.py` (Gauss–Legendre quadrature and the conversion to $`f_0`$, $`f_2`$). No data files.
