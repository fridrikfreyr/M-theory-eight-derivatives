# 4.5 AdS<sub>7</sub>×S<sup>4</sup> and the (2,0) theory; 4.6–4.7 wrapped M5-branes

Paper: Section 4.5 (`sec:holo-ads7`), equations (4.19)–(4.21) (`eq:W2-ads7density`, `eq:W2-xi3`, `eq:W2-ac20`), Appendix E.7 (`app:W2-ads7`); Sections 4.6–4.7 (`sec:holo-M5`, `sec:holo-M5cycles`) and Appendix E.8 (`app:W2-M5`), for which no released check exists (last section). Printed numbers are those of the present build and may move with pagination; the TeX labels are stable.

**What this guide covers.** Two programs. `ads7_typeb.py` derives the condition $`\xi_3=-\frac13\xi_2`$ (`eq:W2-xi3`) that the $`(2,0)`$ Ward identities impose on the reduced seven-dimensional action, and the first-order shifts of $`a`$ and of the type-B anomalies, and then compares with the coefficients of the action and with the order-$`N`$ terms of `eq:W2-ac20`. `ads7_vacuum_charge.py` computes the Kaluza–Klein charge that $`A_3\wedge X_8`$ assigns to global $`\mathrm{AdS}_7`$ along the Hopf circle, of magnitude $`N/64`$, and shows that it is the same for every state of the equal-rotation family, so that it is a constant shift between the two definitions of angular momentum. Both are **formula** checks with a separate **comparison** step. Neither reads the action: the coefficients of the reduced action enter as literals (see "Inputs").

Coverage: **partial** for Section 4.5 and E.7; **none** for Sections 4.6–4.7 and E.8.

## Setup

Work in `verification/` (the parent of this directory's parent). Both programs need SymPy (and NumPy or mpmath); they do not read `input/action/`, so the setup step is not required for them, and they write nothing:

```sh
OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/<program>.py
```

Drop `-s` if the packages are installed in the user site.

## The anomalies: `ads7_typeb.py`

The program treats the neutral action $`R+30+\xi_0+\xi_2W^2+\frac{\xi_3}4L_3(W)+\xi_4\,t_8t_8W^4`$ at unit AdS radius (`eq:W3-reduced`, `eq:W3-L3`) to first order. Sections A–F contain the derivation and use no number of the eleven-dimensional action; section G is the comparison. The sections are independent and can be run separately with `--sections`.

| section | class | first input | last independent output | control |
|---|---|---|---|---|
| A | formula | random algebraic curvature tensors in $`d=6,7`$ (integers) | $`L_3(W)=4(I_2+2I_1)`$; $`E_6(W)=32(2I_1+I_2)`$; BT (6.22) and the HMS Euler density | $`L_3=4(I_2+I_1)`$; $`E_6=32(I_1+I_2)`$ |
| B | formula | the transcribed coefficients of Beccaria–Tseytlin [1510.02685] (6.5), (6.11)–(6.12) | BT's linearized map depends only on the restriction to Einstein metrics; $`\delta a/a=\delta c_i/c_i=-\xi_0/12`$; $`W^2`$: $`\delta c_{1,2,3}/c_{1,2,3}=\frac{16}3,-\frac{16}3,16`$ times $`\xi_2`$; cubic: $`\delta c_1=1536k\eta_1`$, $`\delta c_2=1536k\eta_2`$ | one entry changed by $`1/3072`$ |
| C | formula | cones $`z^{-2}(\mathrm{d} z^2+g_0)`$ over two Ricci-flat Kasner metrics | $`\delta A_6=1536k(\eta_1I_1+\eta_2I_2)`$ without BT (6.5); normalization $`\Omega=-(4\pi)^3`$ from $`S^6`$ | the two Kasner metrics separate $`I_1`$ and $`I_2`$ |
| D | formula | Gauss–Bonnet $`C_T`$ [0911.4257] (3.15) | the factor 16 in $`\delta C_T/C_T=-\xi_0/12+16\xi_2`$ | factors 15 and 17 |
| E | formula | exact Lovelock anomalies [1101.5813] | first-order shifts of $`c_1,c_2,c_3,a`$; $`q_1=0`$; $`q_2/c_1=\frac{32}3(\xi_2+3\xi_3)`$ | normalization of $`L_6`$ dropped |
| F | formula | $`c_1=4c_2=-12c_3`$ [Cordova:2019wns], as in `app:W2-ads7` | $`q_1=1536k(\eta_1-2\eta_2)`$, $`q_2=-1024k(\xi_2+3\xi_3)`$ for the Lovelock cubic, hence **$`\xi_3=-\frac13\xi_2`$** (`eq:W2-xi3`); second route through the Ricci-flat anomaly; $`c/a=1+16\xi_2`$ | $`\xi_3`$ shifted at fixed $`\xi_2`$; BT's raw $`\frac53`$ |
| G | comparison | $`N^2\xi_0=\frac{27}4`$, $`N^2\xi_2=-\frac3{256}`$, $`N^2\xi_3=\frac1{256}`$, $`N^2\xi_4=\frac1{1179648}`$ (`tab:W3-reduced`, literals) and the coefficients $`31104,-864,288`$ of `eq:W2-ads7density` | $`\xi_2+3\xi_3=0`$; BT (6.30) $`u_{3,1}=1/(512N^2)`$, $`\bar u_{2,2}=27/(1792N^2)`$; $`\delta a/a=-\frac9{16}N^{-2}`$, $`\delta c/c=-\frac34N^{-2}`$, i.e. $`-\frac97N`$ and $`-3N`$ of `eq:W2-ac20`; black-brane coefficients 100 and 330 of `eq:W3-highT` and the split of `eq:W3-f7` | $`L_3`$ for $`L_3/4`$; $`S^4`$-radius units read as AdS units |

**State-independent content.** Sections A–F hold for any action of this form and contain no number from eleven dimensions. The relation $`\xi_3=-\frac13\xi_2`$ is a condition; section G shows that the eleven-dimensional values satisfy it, independently of the tests of $`a`$ and $`C_T`$, which use $`\xi_0`$ and $`\xi_2`$ only.

```sh
OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/ads7_typeb.py --sections D,E,F    # 24/24 claims passed, 3 s, 80 MB
OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/ads7_typeb.py --sections G        # 13/13 claims passed, 7 s, 80 MB
OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/thermo/ads7_typeb.py          # all sections: 115/115 claims passed, about 164 s, 0.07 GB
```

The last line reads `<p>/<n> claims passed`; the exit status is 1 if any claim fails. Everything is exact (integers, Fractions and SymPy rationals).

## The vacuum charge: `ads7_vacuum_charge.py`

The program works on the $`SU(3)\times U(1)`$-invariant seven-dimensional metrics of the equal-rotation family, with the Kaluza–Klein-basic transgression $`Y_7`$ of $`X_8`$ (`eq:X8`). Its parts build on each other; `--upto X` stops after part X.

| part | class | first input | last independent output | control |
|---|---|---|---|---|
| A | formula | the ansatz and the reference connection | metric compatibility and torsion; global $`\mathrm{AdS}_7`$ has $`R^a{}_b=-e^a\wedge e_b`$; normalization of the Kaluza–Klein charge on slowly rotating Kerr | holomorphic curvature 2; $`\mathrm{d}\eta=J`$ |
| B | formula | $`(2\pi)^4X_8=\frac1{192}\mathrm{tr}R^4-\frac1{768}(\mathrm{tr}R^2)^2`$ | **magnitude**: $`J_\text{KK}(\text{AdS}_7)=-s_oN/64`$ at every radius, equal to $`s_oNX_8(w)/e(w)`$ at $`w=(1,1,1)`$; split $`-48`$, $`-288`$ | weight $`-\frac1{512}`$; squashed $`S^5`$ |
| C | formula | deformations of the profiles with fall-off $`r^{-k}`$ | linear response zero; $`r^{-1}`$ (boundary data) changes the charge; black-hole fall-offs change it only at $`O(r^{-12})`$ (200 digits, random rational points) | the $`r^{-1}`$ deformation |
| D | formula | an arbitrary change of the two-dimensional block of the reference connection | **state independence**: the charge is unchanged identically | a reference with a fibre component changes it by a state-dependent amount |
| E | formula | the entropy function $`-I-\omega J_\psi+\Delta Q`$ with $`I=\Delta^4/(24\omega^3)`$ and the order-$`N`$ anomaly polynomial | a term $`\lambda\omega`$ in $`I`$ is the shift $`J_\psi\to J_\psi+\lambda`$; the T-only part $`-\omega/64`$; $`-\frac9{64}-\frac1{64}=-\frac5{32}`$ | — |
| E (numeric), F | comparison | printed charges, saddles, $`-\mathrm{Re}\,I_N/N`$ and residuals of the black holes at $`\delta=0.3,0.4,0.9`$ | $`\omega^*`$ and $`-\mathrm{Re}\,I_N/N`$ reproduced; residuals as fractions of $`\mathrm{Re}\,\omega^*/64`$ | omitted and reversed vacuum term |

**Orientation.** The sign of the shift is not computed: the paper takes $`\sigma s_o=+1`$ for the relative orientation of $`J_\psi`$ in the entropy function and of the orientation $`s_o`$ of part B (`app:W2-ads7`). The program establishes the magnitude $`N/64`$ and the state independence within the symmetric family; it does not cover unequal rotations.

**Data not distributed.** The numerical check of part E and all of part F read `data/R3/ads7_bh_rows.json`, the printed black-hole data. That file is not part of this release. Without it the program prints `SKIP` for 7 claims and 2 controls and runs the other 27. The residuals $`3\times10^{-6}`$ and $`8\times10^{-6}`$ quoted in Section 4.5 are therefore not reproduced here; neither is the near-horizon evaluation of the action that produced them.

```sh
OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/thermo/ads7_vacuum_charge.py --upto B    # 12 PASS, 0 FAIL, 5 s, 72 MB
OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/thermo/ads7_vacuum_charge.py  # 27 PASS, 0 FAIL; 7 claims and 2 controls skipped; 140 s, 0.1 GB
```

The exit status is 1 if any claim fails. The complete run took 140 s and 0.1 GB on one core; part C (large-radius scaling at 200 digits) takes most of it.

## Inputs entering as literals

- `ads7_typeb.py` section G: $`N^2\xi_n`$ of `tab:W3-reduced` and the coefficients of `eq:W2-ads7density`. These come from the product formula `eq:W2-FRdensity` at $`\varrho=1/(4L^2)`$; see the guide `04-holography/4.1-freund-rubin`.
- `ads7_typeb.py` sections B, D, E: the coefficients transcribed from [1510.02685], [0911.4257] and [1101.5813], each with the equation number of the source in the code.
- `ads7_vacuum_charge.py`: the normalization of $`X_8`$ (`eq:X8`), the entropy function and the order-$`N`$ term of the index (Cardy-like limit, [1907.12582]), and, in part F, the printed black-hole data.

## Sections 4.6–4.7 and Appendix E.8: no released check

None of the results on wrapped M5-branes is reproduced by a program in this release:

| result | label | status |
|---|---|---|
| central charges of the BBBW theories at order $`N^3`$ and $`N`$ | `eq:W2-acN`, `eq:W2-bbbwcoeffs`, `tab:W3-bbbw-full` | field-theory formulas of [1203.0303, 1408.2538]; their expansion is described in `app:W2-M5` but no program is included |
| $`\delta a/a=-\xi_0/8`$, $`(c-a)/a=8\xi_2`$ on $`\mathrm{AdS}_5`$ | `eq:W2-ac5d` | relations of four-derivative gravity [1408.2538]; the arithmetic $`N^2\xi_0=3`$, $`N^2\xi_2=-\frac1{64}`$ at $`z=1`$ is stated in Section 4.6, without a program |
| evaluation of the action on $`\mathrm{AdS}_5\times M_6(z)`$: $`c-a`$ at five twists, $`a`$ at three | `app:W2-M5` | no program in this release |
| class $`\mathcal R`$: $`N^2\xi_2=-\frac1{16}`$, $`N^2\xi_0=\frac92`$ | `sec:holo-M5cycles`, `app:W2-M5` | no program in this release |
| M5-branes on a divisor: $`\frac12(c_L+c_R)-6D=\frac34c_2\cdot P`$, $`c_L-c_R`$ | `sec:holo-M5cycles`, `app:W2-M5` | no program in this release |
| two Riemann surfaces: $`c_R-c_L`$ from $`A_3\wedge X_8`$ | `sec:holo-M5cycles`, `app:W2-M5` | no program in this release |

The product formula `eq:W2-FRdensity` does not substitute for these evaluations. It requires a product of Einstein spaces with parallel flux on one factor (`app:W2-FR`). On $`\mathrm{AdS}_5\times M_6(z)`$ and on the class $`\mathcal R`$ vacuum the four-sphere is squashed and fibred and the flux varies, on $`\mathrm{AdS}_3\times\Sigma_1\times\Sigma_2\ltimes S^4`$ likewise, and on $`\mathrm{AdS}_3\times S^2\times\mathrm{CY}_3`$ the flux is not parallel in general. None of these backgrounds satisfies the hypotheses.

The other parts of Section 4.5 and E.7 not covered here are the $`R`$-symmetry current $`C_J`$ and the Kaluza–Klein masses on $`\mathrm{AdS}_7\times S^4`$.
