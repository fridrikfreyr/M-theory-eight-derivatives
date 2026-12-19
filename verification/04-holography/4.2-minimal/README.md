# 4.2 Four-dimensional minimal gauged supergravity: the action from $`F=0`$, parity and direct checks

Anchors: `sec:holo-FR` (Section 4.1) with `eq:W2-FRdensity` (4.1) and `eq:FRvalues` (4.2); `sec:holo-4d` (Section 4.2) with `eq:W2-uplift` (4.3), `eq:W2-4dred` (4.5), `eq:W2-a0SE` (4.6), `eq:4daction` (4.7) and `eq:W2-4dcoeffs` (4.8); `app:W2-reduction` (Appendix E.2) with `eq:W2-4dcomponents` (E.3), `eq:W2-C1` (E.5), `eq:W2-C2` (E.6), `eq:W2-dFident` (E.8), `eq:W2-WdFdF` (E.9), `eq:W2-Gsplit` (E.10), `eq:W2-Phi` (E.12); `app:W2-Dterm` (Appendix E.3) with `eq:W2-LD` (E.13), `eq:W2-F4` (E.14) and its paragraph *Parity*; `app:W2-SE` (Appendix E.4) with `tab:W2-SE7` (Table 4); the symmetry of the action in `sec:W1-classes` (Section 2.3). The numbers in parentheses are those of the present build of the paper and may change with pagination. The TeX labels are stable.

**Claim.** If the corrected four-dimensional theory is supersymmetric, the reduction on solutions without graviphoton, $`F=0`$, fixes all its coefficients, and the order-$`\ell_p^6`$ bosonic action on the uplift `eq:W2-uplift` of any solution of minimal gauged supergravity is `eq:4daction`: the shift of the two-derivative action, the two BCHR invariants with the coefficients `eq:W2-4dcoeffs`, and $`-K S_D`$ with the complete on-shell $`D`$-term `eq:W2-LD`. We have tested the assumption of supersymmetry by evaluating the complete action, including $`A_3\wedge X_8`$, on uplifts with $`F\neq0`$ and comparing it with the supersymmetric prediction through eight fields. The stored evaluations of that comparison are not distributed with this package (see *The test of four-dimensional supersymmetry* below). In that comparison the reduced density contains no pseudoscalar: a reflection of the four-dimensional spacetime lifts to eleven-dimensional parity with $`A_3\to-A_3`$, under which every term of the action is invariant, so the 58 pseudoscalar coefficients vanish at every point, before any integration by parts.

**Coverage.** This package contains the parts of the argument that start from the action and the uplift alone:

- **The action from $`F=0`$** (fully tested): under the assumption of supersymmetry, the coefficients of `eq:4daction` from the action on products of an Einstein four-manifold and a Sasaki–Einstein $`X_7`$, with the programs of Sections 4.1 and 4.2. See the next section.
- **A. Parity** (the paragraph *Parity* of E.3 and the corresponding paragraph of Section 4.2): every monomial of the action is parity invariant; the uplift of reflected four-dimensional data is the eleven-dimensional parity image, exactly; the four-dimensional contractions split into 67 scalars and 58 pseudoscalars, and the predicted density $`P`$ is a scalar.
- **B. Direct checks of the reduction**: the uplift solves the eleven-dimensional field equations, the four-dimensional identities used in the fits, the whole action on $`\mathrm{AdS}_4\times S^7`$ equals $`a_0=31104`$, and (optional, slow) the whole action at the uplifted point of five homogeneous Sasaki–Einstein manifolds, which equals $`a_0`$ of `eq:W2-a0SE`.

**Not included: C. the test of four-dimensional supersymmetry.** The rank-67 fit of the scalar coefficients, the joint kernel with both parities (ranks 67, 58, 105), the explicit current that makes the difference with $`P`$ a total derivative, the comparison at the holdout primes, the chiral test and the graviphoton sector on curved Sasaki–Einstein manifolds replay stored evaluations of the action at many points. These evaluations are not distributed with this package, so none of these steps can be rerun from it. What they established is summarized under *The test of four-dimensional supersymmetry* below; it is not checked here.

## The action from $`F=0`$, assuming supersymmetry in four dimensions

**The assumption.** The corrected theory is minimal gauged supergravity whose action, on shell and modulo total derivatives, is a combination of the supersymmetric invariants of `eq:4daction`: the two-derivative action with $`1/(16\pi G_N)`$ shifted by $`\delta n`$, the Weyl-squared and Gauss–Bonnet invariants $`S_{W^2}`$ and $`S_\text{GB}`$ of BCHR (`eq:W2-4dcomponents`), and the eight-derivative invariant $`S_D`$, normalized so that its gravitational density is $`96\,L^4(W^+)^2(W^-)^2`$. Supersymmetry fixes the graviphoton couplings of each invariant (for $`S_D`$, `eq:W2-LD`), so only their coefficients are unknown. That no further invariant contributes, in particular none that vanishes at $`F=0`$, is part of the assumption.

**The reduction at $`F=0`$.** For $`F=0`$ the uplift `eq:W2-uplift` is the product of an Einstein metric $`g_4`$ with $`R_{\mu\nu}=-3g_{\mu\nu}/L^2`$ and $`X_7`$, with $`G_4=3\,\mathrm{vol}_4/L`$: a background with parallel flux of Section 4.1. On it only six classes of the action survive, and they reduce to `eq:W2-FRdensity`. Setting $`\varrho=-1/(4L^2)`$ there gives the local correction `eq:W2-4dred`,

```math
\delta I=-K\int\mathrm d^4x\sqrt{g_4}\,\Big[a_0L^{-4}+a_2\,W^2+96\,L^4\,(W^+)^2(W^-)^2\Big]\,,\qquad
a_0=31104-864\,L^4W_7^2-288\,L^6L_3(W_7)\,,\qquad a_2=3456+48\,L^4W_7^2\,,
```

with the internal Weyl tensor $`W_7`$ at radius $`2L`$ and its invariants averaged over $`X_7`$. In units of $`L=1`$ the terms of `eq:W2-FRdensity` give $`7962624\,\varrho^4=31104`$, $`-13824\,\varrho^2W_7^2=-864\,W_7^2`$, $`1152\,\varrho L_3=-288\,L_3`$, $`55296\,\varrho^2W_4^2=3456\,W_4^2`$ and $`48\,W_4^2W_7^2`$; $`t_8t_8W_7^4`$ vanishes on the Bochner tensor of a Kähler–Einstein base, and $`t_8t_8W_4^4=96\,(W^+)^2(W^-)^2`$. No other class contributes a term quartic in $`W_4`$: only $`t_8t_8R^4`$ and $`E`$ have four curvatures, and $`E`$ vanishes when all of them are four-dimensional, since it antisymmetrizes eight indices. At $`F=0`$ the Chern–Simons term adds no local density; it shifts the M2-brane charge (Section 4.3 and the guide `../4.3-ensembles`).

**Matching.** On an Einstein metric with $`F=0`$ the densities of $`S_{W^2}`$, $`S_\text{GB}`$, of the shift $`\delta n`$ and of $`S_D`$ are $`W^2`$, $`W^2+24/L^4`$, $`6\,\delta n/L^2`$ and $`96\,L^4(W^+)^2(W^-)^2`$. Writing the coefficients of the two BCHR invariants as $`c_1-c_2`$ and $`c_2`$ and comparing with $`\delta I`$ gives `eq:W2-4dcoeffs` and the coefficient of $`S_D`$,

```math
c_1=-a_2K\,,\qquad \frac{6\,\delta n}{L^2}+\frac{24\,c_2}{L^4}=-\frac{a_0K}{L^4}\,,\qquad S_4\supset-K\,S_D\,.
```

Only $`L^2\delta n+4c_2=-a_0K/6`$ is fixed, because $`S_\text{GB}-S_{W^2}`$ is four times the two-derivative density on shell, also for $`F\neq0`$ (E.2). With the normalizations of `../../README.md`, $`b_1T_{M2}=\pi^2\ell_p^6/(18432\cdot2\kappa_{11}^2)`$, $`2\kappa_{11}^2=(2\pi)^8\ell_p^9`$ and $`\mathrm{Vol}(S^7)=\pi^4/3`$, the constant $`K=b_1T_{M2}\,\mathrm{Vol}(X_7)(2L)^7/L^4`$ is $`K=\mathcal V(L/\ell_p)^3/(110592\,\pi^2)`$ with $`\mathcal V=\mathrm{Vol}(X_7)/\mathrm{Vol}(S^7)`$; `scripts/fourd/mu_conversions.py` (guide `../4.3-ensembles`) uses this value. All coefficients of `eq:4daction` are thus fixed by $`a_0`$, $`a_2`$ and the normalization of the quartic Weyl term, and every graviphoton coupling of the action follows from supersymmetry.

**Commands.** From `verification/`, after the setup of `../../README.md`:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/fr_split.py      # F1, F2: 18 checks, 17 s, 35 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/check_flux.py    # F1, F3: 19 checks, 15 s, 24 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/weyl96.py        # F4: 12 checks, 4 s, 35 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/fourd/se7.py          # F3: 82 claims, 252 s, 67 MB
```

Times and peak memory were measured on one core of an Apple M1 Max under `nice -n 19`. The first three programs are described in full in the guide `../4.1-freund-rubin`, which also gives their complete expected output.

| step | class | program, check | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| F1. Classes that survive | action | `fr_split.py`, first 9 checks; `check_flux.py`, "odd densities on closed simple flux" | the operator files of `input/action/` | the 9 classes with $`\nabla G_4`$ vanish, since $`\nabla G_4=0`$ at $`F=0`$, and so do the parity-odd classes on this flux; $`t_8t_8R^4`$, $`E`$, $`G^2R^3`$, $`G^4R^2`$, $`G^6R`$, $`G^8`$ remain | E.1 | exact (a count) | as in the guide `../4.1-freund-rubin`, step 1 |
| F2. $`a_0`$ and $`a_2`$ on $`S^7/\mathbb Z_k`$ | action | `fr_split.py`, "totals 31104, 3456, -864" (two independent methods) | the six classes with their weights | $`a_0=31104`$, $`a_2=3456`$ | `eq:FRvalues`; `eq:W2-a0SE` at $`W_7=0`$ | exact | the total without $`G^8`$ |
| F3. Dependence on $`X_7`$ | action, then formula | `check_flux.py`, "Einstein product s=1, -2, 3"; `se7.py` | the six classes; the structure constants of $`S^7`$, $`V^{5,2}`$, $`Q^{1,1,1}`$, $`M^{1,1,1}`$, $`N^{0,1,0}`$ | `eq:W2-FRdensity` as a polynomial in $`(W_4,W_7)`$, hence $`a_0`$ and $`a_2`$ of `eq:W2-a0SE` (arithmetic above); on the five spaces the internal Weyl tensor of the uplift is $`\mathsf B/4`$, with $`\mathsf B`$ the Bochner tensor of the base, $`t_8t_8\mathsf B^4=0`$, and $`a_0`$ of `eq:W2-a0SE` equals the Freund–Rubin formula on the uplift; the printed $`a_2=3456+3\lvert\mathsf B\rvert^2`$ is `eq:W2-a0SE` evaluated, not an independent check | `eq:W2-a0SE`, `tab:W2-SE7` | exact | the coefficient of $`L_3`$; $`-55\lvert\mathsf B\rvert^2`$ for $`-54\lvert\mathsf B\rvert^2`$ |
| F4. The quartic Weyl term | action | `weyl96.py` | `t8t8R4.txt` | $`t_8t_8W^4=96\,(W^+)^2(W^-)^2`$ for generic four-dimensional Weyl tensors, and agreement with the trace formula for $`t_8`$ | `eq:W2-4dred` | exact | 95 in place of 96 |
| F5. Coefficients of `eq:4daction` | formula | none (the matching above) | F2–F4; the on-shell densities of E.2 | `eq:W2-4dcoeffs` and the coefficient $`-K`$ of $`S_D`$ | `eq:W2-4dcoeffs` | — | — |

Expected output: `fr_split.py` ends with the line `total              31104           3456           -864` of its table and `18/18 checks passed`; `check_flux.py` prints `PASS Einstein product s=1 residual 0 control -3317760` (and the same for $`s=-2,3`$) and ends with `19/19 checks passed`; `weyl96.py` prints `t8t8W^4/(W+^2 W-^2) = 96` for each random Weyl tensor and ends with `12/12 checks passed`; `se7.py` prints a table of the five spaces whose columns `a_0` and `a_2` are 31104, 3456 ($`S^7`$), 34944, 4096 ($`V^{5,2}`$), −17280, 4608 ($`Q^{1,1,1}`$), 10368, 4096 ($`M^{1,1,1}`$) and 10368, 4608 ($`N^{0,1,0}`$), and ends with `82 passed, 0 failed`.

## Parity and direct checks: commands

From `verification/`, after the setup of `../../README.md` (`python3 setup_action.py`). Python 3.9 or later with NumPy and SymPy (tested: CPython 3.9.6, NumPy 2.0.2, SymPy 1.14.0). Each program runs in its own process on one thread:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/fourd/parity/audit_classes.py                      # 0.2 s, 21 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/fourd/check_fourd.py --slow                        # 39 s, 1.7 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/fourd/parity/reflect.py --configs s7:1 --axes 1    # 112 s, 1.7 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/fourd/parity/pointwise4d.py                        # 58 s, 52 MB
```

Drop `-s` if NumPy and SymPy are installed in the user site. Times and peak memory were measured on one core of an Apple M1 Max under `nice -n 19`. Every program prints one `PASS` or `FAIL` line per check, including its controls (a control passes when the deliberately wrong variant fails), and a final count. `audit_classes.py`, `check_fourd.py` and `reflect.py` exit with status 0 if every line passes and 1 otherwise. `pointwise4d.py` exits with status 3 because its check Q3 is not run (see step A3). The programs read `input/action/` only, after checking it, and write nothing. To keep a log, `mkdir -p runs/R5` and append `| tee runs/R5/<name>.log`.

Optional, longer commands (not rerun for this package; the times are those of the original runs on the same machine):

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/fourd/check_fourd.py                 # fast claims only, about 35 s, 0.1 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/fourd/parity/reflect.py --configs s7:1,s7:2,s7:3,se7:1 --full s7:1   # about 20 min, 1.7 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/fourd/se7.py --slow                  # 92 claims, about 5.6 min, 1.7 GB
```

`check_fourd.py --fit` and `--closure` replay stored evaluations; in this package they stop with a message before any check.

## Parity and direct checks: what is computed

Conventions are those of `scripts/fourd/geometry.py`: Lorentzian signature with $`\eta=\mathrm{diag}(-1,1,1,1)`$, $`\varepsilon_{0123}=+1`$ in an oriented orthonormal frame, $`\star X_{ab}=\tfrac12\varepsilon_{ab}{}^{cd}X_{cd}`$, $`L=1`$, and the action in the conventions of the derivation (`input/action/`). The uplift is evaluated with the signs `points.SIGNS` $`=(s_G,s_T,s_A,s_J)=(1,1,-1,1)`$, i.e. $`G_4=3\,\mathrm{vol}_4+2J\wedge\star_4F`$ and fibre form $`\mathrm d y+2\sigma-A/2`$; this is `eq:W2-uplift` after $`A\to-A`$, which maps solutions to solutions, and the parity argument treats both signs of $`A`$ alike. A configuration is a point of four-dimensional spacetime with data $`J=(W,F,T=\nabla F)`$ in Riemann normal coordinates: $`W`$ a Weyl tensor, $`F`$ a two-form, $`T`$ subject to the Maxwell equation and the Bianchi identity, the Ricci tensor fixed by the Einstein equation, and on curved $`X_7`$ a Bochner tensor added to the curvature of $`\mathbb{CP}^3`$. All arithmetic is exact: fractions, or integers modulo the prime $`p=699961`$, where a check passes only if the residual vanishes identically.

The first assumed inputs are the 17 operator files and weights of `input/action/`, the uplift `eq:W2-uplift` (coded in `geometry.uplift`), the four-dimensional two-derivative field equations, and, for step A3, the predicted density $`P`$ with the eleven coefficients of `eq:W2-LD` (coded in `mixed/target.py`). The last independently computed quantities are the parity signs of the 1637 monomials, the reflected uplift and the values of the parity-odd classes on it, and the whole action at the $`\mathrm{AdS}_4\times S^7`$ point.

| step | class | program, check | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| A1. Parity of every term | action | `parity/audit_classes.py`, 17 checks `A <class>` | the 17 files of `input/action/` | for each of the 1637 monomials: closed contraction, weight $`2n_R+n_G+2n_{\nabla G}=8`$, parity sign $`(-1)^{b+e}=+1`$, with $`b`$ the number of $`G`$ and $`\nabla G`$ and $`e`$ the number of $`\varepsilon`$ (the Chern–Simons monomials count $`C`$ and $`\varepsilon`$) | `sec:W1-classes`: $`b+e`$ is even for every eight-derivative term | exact (a count) | a monomial with one more $`G`$, and one with its $`\varepsilon`$ removed, come out odd |
| A2. Reflection of the uplift | formula, then action | `parity/reflect.py`; U1–U5 | a configuration of set `s7` (generic data of both chiralities, round $`S^7`$) or `se7` (with a Bochner tensor); a reflection $`x^i\to-x^i`$ | exact: the metric jets transform as tensors (U1); $`\star(\rho F)=-\rho\star F`$, and $`(R,G,\nabla G)\to(\rho R,-\rho G,-\rho\nabla G)`$, each term of $`G_4`$ separately (U2); the field equations on the reflected uplift (U3); the Chern–Simons pieces of `cs.py`: $`Y_1`$ polar, $`(\star F\wedge Y_2)_{0123}`$ and $`(\mathrm d\tilde\omega)_{0123}`$ invariant (U4); mod $`p`$: the five parity-odd classes $`\mathcal L_\text{odd}`$, $`\mathcal L_{(2,3,1)}`$, $`\mathcal L_{(0,5,3)}`$, $`\mathcal L_{(1,5,1)}`$, $`\mathcal L_{(0,7,1)}`$ take the same value on $`J`$ and $`\rho J`$ (U5) | the uplift of $`(p^*g,p^*A)`$ is $`(P^*g_{11},-P^*G_4)`$ (paragraph *Parity* of E.3) | exact | C1: a proper rotation gives $`G\to+\mathcal R G`$; C2: the Hodge star of the reflected orientation is not the parity image and violates the field equations; C3: without $`A_3\to-A_3`$ every odd class changes sign and is nonzero; C4: the odd scalar $`G_{abcd}G^{cdef}G_{ef}{}^{ab}`$ (value 648 at `s7:1`) changes sign |
| A3. Four-dimensional parity | formula | `parity/pointwise4d.py`; Q1–Q5 | six random points of the on-shell data, mod $`p`$; the contraction bases of `mixed/common.py` (seed 11 even, seed 111 odd) | Q1: all 67 scalar contractions are invariant and all 58 pseudoscalars change sign, and a pseudoscalar is nonzero in each of $`W^2(\nabla F)^2`$, $`W\!F^2(\nabla F)^2`$, $`W^3F^2`$, $`W^2F^4`$; Q2: $`P(\rho J)=P(J)`$ | the counts 67 and 58 of E.3 | exact mod $`p`$ | Q4: $`P`$ plus one pseudoscalar of $`W\!F^2(\nabla F)^2`$ fails; Q5: the divergences $`F\cdot\tilde F`$ and $`W\cdot\tilde W`$ are odd and nonzero, so the test applies to a representative ($`\mathcal L_\text{red}`$ is taken at the point, without integration by parts) |
| A3, Q3 | replay | `parity/pointwise4d.py` | the Chern–Simons pieces stored at the configurations of set `s7` | the exact primitive $`\varphi`$ of $`Y_1`$ and the vanishing of its four odd coefficients | — | exact | **not run**: the stored pieces are not distributed (see *The fits*) |
| B1. Uplift and four-dimensional identities | formula | `check_fourd.py`, first 11 checks | a random exact configuration with Bochner tensor | the uplift solves the eleven-dimensional Einstein equation and the four-form equation with its Chern–Simons source, exactly; on shell $`W\!\cdot\!W=E-24+\tfrac12\mathrm{tr}F^4-\tfrac18(F\!\cdot\!F)^2`$, $`R_{abcd}F^{ab}F^{cd}-2R_{ab}(FF)^{ab}=W\!FF+4F^2`$, $`(F\cdot\tilde F)^2=4\mathrm{tr}F^4-2(F\cdot F)^2`$; $`F\cdot\Box F=-R_{abcd}F^{ab}F^{cd}+2R_{ab}(FF)^{ab}`$ for a dyonic field on a generic static metric (SymPy), the identity behind `eq:W2-dFident` | the field equations of `eq:S2`; the on-shell densities of E.2 | exact | the opposite sign of $`A`$ in the fibre violates the four-form equation; $`+\tfrac18`$ for $`-\tfrac18`$; the opposite sign of the Ricci term |
| B2. The whole action on $`\mathrm{AdS}_4\times S^7`$ | action | `check_fourd.py --slow`, checks 12–13 | all 15 local classes and their weights | the weighted sum at the point with $`F=W=0`$, mod $`p`$ | $`a_0=31104`$ of `eq:W2-a0SE` at $`W_7=0`$ (also `eq:FRvalues`, Section 4.1) | exact mod $`p`$ | the weight of $`\mathcal L_{(0,8,0)}`$ changed by one moves the total |
| B3. Sasaki–Einstein manifolds (optional) | formula, then action | `se7.py` (`--slow` for the action) | the structure constants of $`S^7`$, $`V^{5,2}`$, $`Q^{1,1,1}`$, $`M^{1,1,1}`$, $`N^{0,1,0}`$; `t8t8R4.txt` through `../flux/weyl96.py`; with `--slow` all classes | exact curvature by the Nomizu map, Bochner tensor $`=4L^2W_7`$, $`\lvert\mathsf B\rvert^2`$, $`L_3`$, $`t_8t_8\mathsf B^4=0`$, $`a_0`$ and $`a_2`$ of `eq:W2-a0SE`, the columns of `tab:W2-SE7`; with `--slow` the whole action at the uplifted point equals $`a_0`$ | `eq:W2-a0SE`, `tab:W2-SE7`; Chen–Ogiue for $`\int\lvert\mathsf B\rvert^2`$ | exact | $`-55\lvert\mathsf B\rvert^2`$ for $`-54\lvert\mathsf B\rvert^2`$; a generic six-dimensional Weyl tensor has $`t_8t_8W^4\neq0`$ |

`se7.py` also computes the charge shift and the Airy constants of Section 4.3; those claims are described in the guide `../4.3-ensembles`.

### How the parity checks combine

The argument of E.3 is analytic. Step A1 confirms its eleven-dimensional input on the released files, exhaustively. Step A2 confirms on sample configurations, exactly, that the uplift turns a four-dimensional reflection into eleven-dimensional parity with $`A_3\to-A_3`$, including both terms of $`G_4`$, the Chern–Simons pieces and the field equations, and that the parity-odd classes are then invariant. Together they give $`\mathcal L_\text{red}(\rho J)=\mathcal L_\text{red}(J)`$ for every $`J`$, off shell. Step A3 shows that the four-dimensional contractions separate into scalars and pseudoscalars, that a pseudoscalar coefficient would be visible in each of the four types where the stored data alone leave combinations undetermined, and that $`P`$ is a scalar. Hence every pseudoscalar coefficient of $`\mathcal L_\text{red}`$, and of $`\mathcal L_\text{red}-P`$, vanishes identically. The checks test the ingredients of the proof. They do not replace it, and they do not test the scalar coefficients (part C).

The parity argument concerns the local functional. It does not constrain terms that depend on flat three-form data, such as the torsion class of $`A_3`$ on $`S^7/\mathbb Z_k`$, which parity sends to its negative. It does not assume that $`X_7`$ is regular.

### Where the equations of motion enter

- The four-dimensional data are on shell before the uplift: the Einstein equation fixes the Ricci tensor, and the Maxwell equation and Bianchi identity constrain $`\nabla F`$ (`geometry.maxwell_jet_basis`).
- The eleven-dimensional field equations are not imposed. They are verified on the uplift (B1) and on the reflected uplift (A2, U3).
- The parity statement for $`\mathcal L_\text{red}`$ uses no field equation. That the on-shell data form a reflection-invariant set uses the parity invariance of the two-derivative equations.
- $`P`$ uses the on-shell forms of the BCHR densities (E.2) and the reductions $`\Box F_{ab}=-4F_{ab}-W_{abcd}F^{cd}`$ and $`\nabla^aW_{abcd}=\tfrac14(\nabla_cT_{bd}-\nabla_dT_{bc})`$ (`mixed/target.py`).
- The integrations by parts of part C use the differentiated field equations, including the sourced second Bianchi identity.

## Parity and direct checks: expected output

`audit_classes.py`: a table of the 17 classes (monomials, $`b`$, $`e`$, weight 8, sign 1, closed), `1637 monomials in 17 files`, 19 PASS (17 classes, 2 controls), `19 PASS, 0 FAIL`.

`check_fourd.py --slow`: 13 PASS, among them

```
PASS  whole action on AdS4 x S7 (F = 0, W = 0) = Freund-Rubin constant 31104 (mod 699961) 31104
PASS  control: changing the weight of g080 by 1 moves the total
13 passed, 0 failed (38 s)
```

`reflect.py --configs s7:1 --axes 1`: 14 PASS, among them

```
PASS  U5 s7:1, x1 -> -x1: parity-odd classes Lodd,g231,g053,g151,g071 invariant mod 699961
PASS  C3 s7:1, x1 -> -x1: without A3 -> -A3 every odd class flips (and is nonzero)
PASS  C4 s7:1, x1 -> -x1: inserted odd scalar G^3 flips (value 648)
14 PASS, 0 FAIL
```

The checks C2–C4 run only for the reflection of $`x^1`$. Without `--axes`, the program reflects each of $`x^0,\dots,x^3`$ (about 290 s per configuration); `--full s7:1` adds all 15 classes and their weighted total at `s7:1` and its mirror image (about 35 s).

`pointwise4d.py`: 7 PASS, one NOT RUN, among them

```
PASS  Q1 67 even contractions invariant at 6 points
PASS  Q1 58 odd contractions change sign at 6 points
PASS  Q1 nonzero pseudoscalar in each of WWTT, WFFTT, WWWFF, WWFFFF (WWTT 429228, WFFTT 524193, WWWFF 90706, WWFFFF 365512)
PASS  Q2 P(rho J) = P(J) at 6 points
NOT RUN  Q3 phi and its odd coefficients: needs the Chern-Simons pieces data/R5/points/s7cs_*.log (not distributed)
7 PASS, 0 FAIL, 1 NOT RUN (58 s)
```

## The test of four-dimensional supersymmetry (not included in this package)

The paper does not assume that the reduced theory is supersymmetric. We tested this by evaluating the complete action, including $`A_3\wedge X_8`$, on the uplift of generic solutions with $`F\neq0`$, and comparing the result with the supersymmetric prediction $`P`$ of the section *The action from $`F=0`$*, modulo total derivatives and the two-derivative field equations, at every number of fields up to eight. The prediction passes: the coefficients of the graviphoton terms that supersymmetry ties to $`a_0`$ and $`a_2`$ come out as predicted, $`\alpha=a_0/24-a_2=-2160`$ and $`\gamma=0`$ in `eq:W2-C1` and `eq:W2-C2`; the couplings of two gravitons to two graviphotons have the normalization of $`S_D`$ fixed by the quartic Weyl term, which leaves no room for the chiral invariant $`\int\mathrm d^4\theta\,(\mathbb W^2)^2/X^2`$; and the four-photon terms and every one of the eleven coefficients of `eq:W2-LD` agree. The comparison rests on about two thousand evaluations of the action at single points, modulo three primes, together with the Chern–Simons pieces at the same points. These stored evaluations are not distributed with this package, so the comparison cannot be rerun from it; parts A and B above check those of its ingredients that need no stored evaluations. In the conventions of parts A and B:

- **The fit.** With the 67 scalar contractions, 274 equations from the field-counting grids (configurations 1–6), the configurations with $`W=0`$ (1–40) and the $`\lambda`$-scans (1–12) have rank 67 and are consistent at each prime.
- **Both parities.** With the 58 pseudoscalars added, the scalar block has rank 67 and the pseudoscalar block rank 58, each of full column rank, but their union has rank 105 of 125. The column spaces meet in $`67+58-105=20`$ dimensions, so the joint kernel has dimension 20, and every null vector changes scalar and pseudoscalar coefficients together. The kernel lies in $`W^2(\nabla F)^2`$, $`W\!F^2(\nabla F)^2`$, $`W^3F^2`$ and $`W^2F^4`$. With the pseudoscalar coefficients set to zero, as part A requires, the system has rank 67 again, is consistent, and gives the scalar fit.
- **The comparison with $`P`$.** Divergences of 126 currents built from $`W,\nabla W,F,\nabla F,\nabla^2F`$, with the differentiated field equations imposed, span 11 relations among the 67 scalars. At each of the three primes the difference $`\mathcal L_\text{red}+\mathcal L_{A_3\wedge X_8}-P`$ lies in their span at every number of fields from two to eight, and the corresponding current was evaluated on twelve fresh configurations. Changing any one of the eleven coefficients of `eq:W2-LD` by one spoils the agreement. At three further primes, which entered no fit, the stored $`\lambda`$-scans satisfy the identity.
- **One chirality.** With $`W`$, $`F`$ and $`\nabla F`$ all of one chirality, the reduction equals $`31104+3456\,W^2-2160\,F^2`$ modulo total derivatives through degree seven, as the prediction requires (E.3, paragraph *The restriction to one chirality*, with its qualification on the coefficient of $`\int\mathrm d^4\theta\,(\mathbb W^2)^3/X^4`$).
- **Curved $`X_7`$.** On $`V^{5,2}`$, $`Q^{1,1,1}`$, $`M^{1,1,1}`$, $`N^{0,1,0}`$ and a random Bochner tensor, the difference from $`S^7`$ of the whole action and of $`A_3\wedge X_8`$ gives the table of E.4 and `tab:W2-defects`.

These are modular results without a rational reconstruction of all coefficients, as stated in Section 4.2 and E.3. None of them can be rerun from this package.

## Limits

- The section *The action from $`F=0`$* assumes that the corrected four-dimensional theory is supersymmetric, with the invariants listed there. The test of this assumption (part C) is not rerun here.
- First order in $`\ell_p^6`$, on the two-derivative uplift. Agreement of on-shell actions does not establish a consistent truncation of the corrected field equations, or that the corrections do not source massive Kaluza–Klein modes.
- Part A tests the ingredients of an analytic argument at sample configurations (`s7:1` with the reflection of $`x^1`$ in the commands above) and at six random points. The argument holds for every Sasaki–Einstein $`X_7`$; the configurations tested here are on the round $`S^7`$, plus one with a Bochner tensor in the optional full run.
- Q3 of step A3, the Chern–Simons primitive, is not run (the stored pieces are not distributed). U4 of step A2 tests the transformation of the Chern–Simons pieces at the point directly.
- The scalar coefficients, the comparison with $`P`$ and the extension to curved $`X_7`$ (part C) are not checked here.
- Global torsion, flat three-form potentials, inner boundaries and the corrected uplift are outside the scope of these checks.
- B2 checks the vacuum constant only. The coefficients $`a_2`$ and the curvature dependence of $`a_0`$ follow in the section *The action from $`F=0`$* (steps F2–F3, with `se7.py` run there) and in the guide `../4.1-freund-rubin`.

## Files

`scripts/flux/`: `fr_split.py` (F1, F2), `check_flux.py` (F1, F3), `weyl96.py` (F4), described in the guide `../4.1-freund-rubin`. `scripts/fourd/`: `check_fourd.py` (B1, B2), `se7.py` (F3, B3), `fourfield.py` (contractions mod $`p`$, ranks and kernels), `chiral_fit.py`, `chiral_jets.py` (helpers imported by `mixed/`); `parity/audit_classes.py` (A1), `parity/reflect.py` (A2), `parity/pointwise4d.py` (A3); `mixed/common.py` (density types, contraction bases, generic on-shell data), `mixed/target.py` ($`P`$), `mixed/cs_fit.py`, `mixed/data_fit.py` (imported by `pointwise4d.py`; their fits need the stored evaluations). The shared modules `evaluate.py`, `geometry.py`, `cs.py`, `points.py`, `fit.py`, `fourd.py` and `../flux/weyl96.py` are described in `../../README.md`. No data files.
