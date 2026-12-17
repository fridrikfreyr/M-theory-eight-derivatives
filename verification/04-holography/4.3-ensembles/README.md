# 4.3 M2-brane partition functions at fixed chemical potential

Paper: Section 4.3 (`sec:holo-mu`, `sec:holo-SE`), equations (4.9)–(4.16) (`eq:W2-calF` … `eq:W2-bSE`), Table 4 (`tab:W2-SE7`), and Appendices E.3–E.6 (`app:W2-Dterm`, `app:W2-SE`, `app:W2-transgression`, `app:W2-tests`). Printed numbers are those of the present build and may move with pagination; the TeX labels are stable.

**What this guide covers.** Three programs check the relations of Section 4.3 between couplings of the four-dimensional action and the constants $`\mathcal C`$, $`\mathcal B`$, $`\mathfrak b_1`$ of $`\mathcal Z_\text{M2}(\mu)=\frac{\mathcal C}3\mu^3+\mathcal B\mu+\dots`$. They are **formula** checks: they start from numbers that the action produces elsewhere (the constants $`a_0`$, $`a_2`$ of each vacuum, Table 4 and `tab:W2-FR`), and from the published field-theory formulas, and derive what Section 4.3 states. None of them reads the action. An optional Mathematica program checks that the $`D`$-term integrates to zero on the supersymmetric saddles. The general derivation of the partition functions, and the truncation of $`\mathcal Z_\text{M2}(\mu)`$ at the linear term, are not checked here, and the paper does not claim them.

Coverage: **partial**. See "Not covered" at the end.

## Setup

Work in `verification/` (the parent of this directory's parent). The programs below need NumPy, SymPy and mpmath (see `../../README.md`, *Requirements*); `n010_torsion.py` needs only the standard library. They do not read `input/action/`, so `python3 setup_action.py` is not required for them. They write nothing. Each runs in its own process:

```sh
OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/fourd/<program>.py
```

Drop `-s` if NumPy, SymPy and mpmath are installed in the user site rather than in a virtual environment.

## The checks

| step | class | entry point | first input | last independent output | reference value (used after the calculation) | tolerance | control |
|---|---|---|---|---|---|---|---|
| fixed $`\mu`$ ↔ fixed $`N`$, ABJM | formula | `mu_conversions.py` A, B | $`\mathcal Z_\text{M2}(\mu)`$ cubic + linear (`eq:W2-Zmu`); $`a_0=31104`$, $`a_2=3456`$ on $`S^7/\mathbb Z_k`$ (`tab:W2-FR`); charge shift $`(k-1/k)/24`$ (`eq:W2-chibnd`, orbifold Euler number) | $`\mathfrak b_1=1/k`$, $`\mathcal B=k/24+1/(3k)`$ (`eq:W2-bvalues`, 4.14); $`F_{S^3}=\frac23\mathcal C^{-1/2}N^{3/2}-\mathcal C^{-1/2}\mathcal BN^{1/2}`$ | the value of $`\mathcal B`$ inferred from the ABJM Airy function [2607.06493] | exact (SymPy) | $`a_0=31105`$; $`-\frac1{3k}`$ for $`-\frac2{3k}`$; $`(k^2+7)`$ |
| coupling dictionary | formula | `mu_conversions.py` F1–F3 | $`K a_n=\xi_n/(16\pi G_N)`$, $`N=\mathcal C(L/\ell_p)^6`$ | $`\mathfrak b_1=\frac83N\xi_2`$, $`\frac12(2\mathfrak b_2+\pi\mathfrak b_0)_\text{local}=\frac19N\xi_0`$ (`eq:W2-xib`, 4.12); the factor of two in the footnote of Section 4.3 | — | exact | $`\frac43 N\xi_2`$ |
| three saddles | formula | `mu_conversions.py` C1, C2 | renormalized $`\mathcal F`$ and Euler characteristic $`\chi`$ of the TN, KN and RN fillings [2006.09390, 2106.04581]; $`\mathfrak b_1`$ and $`\mathcal B`$ of ABJM | $`\mathcal B`$ of `eq:W2-BCsaddles` (4.15) for $`S^3_b`$, $`S^1\times_\omega S^2`$, $`S^1\times\Sigma_\mathfrak g`$ | the constants of [2607.06493] and the conjecture of [2210.09318] for $`S^3_b`$ | exact | $`\mathcal B+1/(24k)`$ |
| $`C_T`$ from squashing | formula | `mu_conversions.py` E1–E4 | $`\mathcal B(b)`$ of the TN row | $`\partial_b^2\mathcal B\vert _{b=1}=-2\mathfrak b_1`$; $`C_T/F_{S^3}=\frac{64}{\pi^2}(1+\frac{3\mathfrak b_1}{2N})`$ | the Sasaki–Einstein values of BCHR | exact | $`3/(4kN)`$; $`\mathfrak b_1=3/4`$ for $`Q^{1,1,1}`$ |
| Sasaki–Einstein table | formula | `mu_conversions.py` I1 | $`\mathcal V`$, $`\lvert \mathsf B\rvert ^2=16\,W_7^2`$, $`L_3(\mathsf B)=64\,L_3(W_7)`$, $`\chi_\text{bnd}`$, $`\chi(Y)`$ of each $`X_7`$ (Table 4) | $`a_0`$, $`a_2`$, $`\mathfrak b_1`$ and $`\mathcal B`$ of Table 4 and `eq:W2-bSE` (4.16) | the field-theory values quoted in Section 4.3 (comparison in the text, not in the program) | exact | $`-55\lvert \mathsf B\rvert ^2`$ in $`a_0`$ |
| $`N^{0,1,0}`$: flux and sign | formula | `n010_flux.py --exact-only` | topology of $`Y=T^*\mathbb{CP}^2`$; Witten's quantization condition; the sign of $`-\frac12 g\cdot g`$ in $`\delta N`$ (assumption, tested by two controls) | $`x\in\frac16+\frac13\mathbb Z`$, $`\mathcal B=\frac18-\frac32x^2`$, $`\mathcal B=\frac1{12}`$ at $`x=\pm\frac16`$, no allowed flux gives $`\frac1{16}`$ | — | exact (Fractions) | sextic fourfold and ABJ with the opposite sign fail; $`\mathcal B=\frac1{16}`$ |
| $`N^{0,1,0}`$: Fermi gas | comparison | `n010_flux.py` (part B, optional) | Fermi-gas density matrix of $`U(N)_1\times U(N)_{-1}`$ with one flavour [1110.4066] | $`Z(N)`$ for $`N\le22`$; Airy fit $`\mathcal B(N)\to\frac1{12}`$, $`\mathcal C\pi^2=\frac34`$ | $`\mathcal B=\frac1{12}`$ of Table 4 | $`20\,\lvert B(21)-B(20)\rvert `$ for the Aitken limit; $`10^{-6}`$ for $`\mathcal C\pi^2`$; two grids to $`10^{-9}`$ | ABJM $`k=1`$, Mariño–Putrov $`r_1=r_2`$, direct $`N=1`$ integral; $`\frac1{16}`$ excluded |
| $`N^{0,1,0}`$: torsion class | formula, then comparison | `n010_torsion.py` | $`H^*(N^{0,1,0})`$ from the pair sequence; Hanany–Witten moves; **assumption**: a fractional brane shifts the class additively and nontrivially, parity negates it | the invariant $`\ell`$ mod 3, the map $`\alpha(\ell+1)`$ with $`\alpha=\pm1`$ undetermined, the equal-rank theories in the two nontrivial classes | Fermi-gas value $`0.08333323`$ (literal from part B above), compared only after the assignment | $`10^{-6}`$ | trivial class gives $`-\frac14`$; opposite linking form; changed coefficient of $`\ell`$ |
| universal twist | formula | `mu_conversions.py` D | local $`-\frac{65}{32}`$, $`A_3\wedge X_8`$ $`+\frac1{128}`$, $`-\frac5{128}`$ (literals, computed by `scripts/thermo/universal_twist.py`, see the guide `05-black-holes/`) | $`\mathcal B=k/24+4/(3k)`$, $`\Lambda=-\frac{33}{16}`$, entropy $`\frac{11}8\pi n(1-\mathfrak g)`$ | the twisted index [2210.09318] | exact | opposite sign of $`A_3\wedge X_8`$ gives $`-2`$ |
| deformations of ABJM | formula | `mu_conversions.py` G, H | the BHR formula for $`(\mathcal C,\mathcal B)`$ at general $`\Delta_a`$ | $`\mathfrak b_1(\Delta)`$; mABJM and GMPS constants; $`\delta F/n`$ on the Freedman–Pufu slice | — | exact | $`\frac1{11}`$ for $`\frac1{12}`$; $`\frac15\sum\Delta^2`$ |
| transgression relation | comparison | `mu_conversions.py` F5 | $`\delta\mathcal B_{X_8}`$ of `eq:W2-To`, `eq:W2-To3` (literals) | $`N\xi_0=9(\mathcal B-\delta\mathcal B_{X_8})`$ | 6.3712054, 3.6798682 | $`10^{-6}`$ | — |
| $`D`$-term on the saddles | formula (optional) | `saddles.wls` | $`\mathcal L_D`$ of `eq:W2-LD` (E.13); the saddles of BCHR [2106.04581] | $`\int\sqrt g\,\mathcal L_D=0`$ on TN, $`U(1)^2`$, RN (all $`\kappa`$, all $`Q`$) and KN (two points) | — | exact; KN at $`10^{-40}`$ relative (60 digits) | coefficient $`816\to817`$; non-BPS RN and KN |

Parts G and H of `mu_conversions.py` belong to Section 4.4; see the guide `04-holography/4.4-masses`. The geometry of the Sasaki–Einstein manifolds and the numbers $`a_0`$, $`a_2`$, $`\lvert \mathsf B\rvert ^2`$, $`L_3`$, $`\chi_\text{bnd}`$ that enter part I as literals are computed in the guide `04-holography/4.2-minimal` (the minimal reduction and `se7.py`).

## Commands and expected output

```sh
OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/fourd/mu_conversions.py
```
Ends with `73 PASS, 0 FAIL`; exit status 0. 2.5 s, 70 MB.

```sh
OPENBLAS_NUM_THREADS=1 python3 -E -s -B scripts/fourd/n010_flux.py --exact-only
```
Ends with `19 passed, 0 failed`; exit status 0. 0.1 s, 20 MB.

```sh
OPENBLAS_NUM_THREADS=1 python3 -E -B scripts/fourd/n010_torsion.py
```
Ends with `75 passed, 0 failed`; exit status 0. 0.2 s, 18 MB. Lines starting with `NOTE` state steps of the argument that are not computed; they are not counted.

Optional, longer:

```sh
OPENBLAS_NUM_THREADS=1 nice -n 19 python3 -E -s -B scripts/fourd/n010_flux.py           # 42 claims, about 72 s, 0.53 GB
nice -n 19 wolframscript -file scripts/fourd/saddles.wls                                 # 46 claims, about 456 s, 0.3 GB, Mathematica
```

`n010_flux.py` prints `42 passed, 0 failed` at the end. The Fermi-gas part works in double precision with $`2001\times3501`$ complex matrices; its tolerances are set by the convergence in $`N`$ and by the agreement of two grids, as listed in the table. `saddles.wls` needs Mathematica (tested with 13.0.1) and is not part of the Python requirements; it prints `46 PASS, 0 FAIL (46 of 46 checks ran)` and exits with status 1 on any failure. Its claims on $`T^{ab}\nabla_aF_{cd}\nabla_bF^{cd}`$ are auxiliary: the paper uses only the vanishing of $`\int\mathcal L_D`$.

## Assumptions to keep in view

- **Inputs from elsewhere.** The numbers $`a_0`$, $`a_2`$ on each vacuum, the universal-twist densities and the transgression terms enter as literals. The programs here show what follows from them, not that the action produces them.
- **The sign of the flux term for $`N^{0,1,0}`$.** $`\delta N`$ contains $`-\frac12\int G_4\wedge G_4`$, with flux and M2-branes on the same side and the curvature term on the other, as in the Calabi–Yau tadpole. `n010_flux.py` tests this sign on the sextic fourfold (integrality of $`N`$) and on ABJ (the quadratic part of the field-theory shift of [0906.2390]); the opposite sign fails both.
- **The torsion assignment for $`N^{0,1,0}`$.** `n010_torsion.py` derives the class of each equal-rank theory under the stated additivity assumption and parity covariance. The sign $`\alpha`$ is left undetermined, as in the paper. The Fermi-gas value is compared only after the assignment.
- **Field-theory formulas.** The all-orders expressions for the squashed sphere, the indices and the mass deformations [1102.4716, 2210.09318, 2210.15326, 1504.03698] are conjectures, partly confirmed (see Section 4.3).

## Not covered

- **The evaluation of the full action on the uplifted saddles** (`app:W2-tests`, paragraph *Supersymmetric saddles and real masses*: $`S^3_b`$ at $`b^2=2,3`$, Kerr–Newman at two $`\omega`$, Romans at $`Q=3,5`$; Kerr–Newman near-horizon ratios $`0.999990`$, $`0.999994`$, $`0.999993`$) and the **transgression terms** $`\delta\mathcal B_{X_8}`$ (`eq:W2-To`, `eq:W2-To3`, `app:W2-transgression`): no program in this release performs these quadratures. The numbers are used above only as literals.
- The independence of $`\delta N`$ of the choice of filling $`Y`$ (stated as open in `app:W2-SE`).
- The equivariant formula of [2603.19159] for $`\mathcal B`$ (`app:W2-SE`); see the guide `04-holography/4.2-minimal`.
- The universal twist from the action: see the guide `05-black-holes/` (`universal_twist.py`).
