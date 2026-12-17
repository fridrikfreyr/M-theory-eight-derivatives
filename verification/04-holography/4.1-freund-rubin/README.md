# 4.1 The action on Freund–Rubin backgrounds, products with parallel flux, and the shifted curvature

Anchors: `sec:holo-FR` (Section 4.1), `eq:W2-FRdensity` (4.1), `eq:FRvalues` (4.2), `tab:W2-FR` (Table 3); `app:W2-FR` (Appendix E.1) with `eq:W2-a0Einstein` (E.1) and `eq:W2-three` (E.2); `app:shifted` (Appendix H) with `eq:W5-shift` (H.2), `eq:W5-recast` (H.4), `eq:W5-T` (H.5), `eq:W5-S8-parallel` (H.6), `eq:W5-A2` (H.7), `eq:W5-L080t` (H.8), `eq:W5-cubic` (H.9) and `eq:W5-susy` (H.10). The numbers in parentheses are those of the present build of the paper and may change with pagination. The TeX labels are stable.

**Claim.** On a product $`M_4\times M_7`$ of Einstein spaces with $`G_4`$ proportional to the volume form of $`M_4`$, the local eight-derivative terms reduce to `eq:W2-FRdensity`:

```math
\begin{aligned}
\mathcal L_8&=t_8t_8W_4^4+t_8t_8W_7^4+48\,W_4^2W_7^2 \\
&\quad{}+1152\,\varrho\big[L_3(W_7)+12\varrho(4W_4^2-W_7^2)+6912\,\varrho^3\big], \\
\varrho&=\frac{G_{MNPQ}G^{MNPQ}}{864}.
\end{aligned}
```

On the vacua, with $`\lvert \varrho\rvert =1/(4L^2)`$, this gives $`a_0=31104`$ on both, and $`a_2=3456`$ on $`\mathrm{AdS}_4\times S^7/\mathbb Z_k`$ and $`a_2=-864`$ on $`\mathrm{AdS}_7\times S^4`$ (`eq:FRvalues`). The split of these numbers by class is given in `tab:W2-FR`, and their split into $`J(\mathcal R)`$, $`Q(\mathcal R)`$ and $`\widetilde{\mathcal L}_{(0,8,0)}`$ of the shifted form is given in E.1. The table of the shifted form (Appendix H, `../action/shifted_bilinears.txt`) follows from the action.

**Coverage.**
- *Full:* `eq:W2-FRdensity` (on diagonal curvature operators), the constant and the two Weyl-squared coefficients of `eq:FRvalues` (on generic Weyl tensors, by two methods), every entry of `tab:W2-FR`, the vanishing of every class with $`\nabla G_4`$ and of every parity-odd local class, `eq:W2-three`, the overlap of `eq:W2-three` with `eq:W2-FRdensity`, and the constant of the shifted form.
- *Partial:* the derivation of the shifted table from the action (steps 7 and 8 below) was rerun and reproduced the published table. The off-shell checks of `check.py` and the Weyl-squared columns of the shifted form were not rerun in the public copy; they have only an earlier record.
- *Not covered:* see *Limits*.

## Commands

Run the commands from `verification/`, after the setup of `../../README.md` (`python3 setup_action.py`). You need Python 3.9 or later. `x8_sign.py`, `shifted_table.py` and `compare_shifted.py` use the standard library only. The `scripts/flux/` checks need NumPy. `certificate.py` and `scripts/recast/` need SymPy (and NumPy for `check_parallel.py`). The tested setup was CPython 3.9.6, NumPy 2.0.2 and SymPy 1.14.0. Drop `-s` if the packages are installed in the user site. Each program runs in its own process. Times and peak memory were measured on one core under `nice -n 19`, with other jobs running on the machine.

**First result (17 s).** The class-by-class evaluation of the action on the Freund–Rubin products:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/fr_split.py          # 18 checks, 17 s, 35 MB
```

**The parallel-flux identities and the quartic term (about 30 s together):**

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/check_flux.py        # 19 checks, 16 s, 23 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/weyl96.py            # 12 checks, 4 s, 35 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/shifted_table.py     # reads the shifted table, 0.1 s
```

**Slower and optional:**

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/fr_shifted.py --constant   # 8 of 13 checks, 141 s, 122 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/fr_shifted.py              # 13 checks, about 3 min, 116 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/recast/build.py           # writes runs/R1/recast/, 36 s, 328 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/recast/remainder.py       # needs build.py first; 50 s, 347 MB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/recast/compare_shifted.py # needs remainder.py first; 0.1 s
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/recast/check.py           # needs build.py first; 15 checks, about 30 s, under 0.3 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/recast/check_parallel.py  # 18 checks, about 6 min per prime, 0.16 GB
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/recast/check_parallel.py 2097097
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/flux/certificate.py       # writes runs/R1/flux/g160.txt, g240.txt; about 20 s, 84 MB
```

Every check prints one `PASS` or `FAIL` line with a residual and a control. A check passes when the residual is exactly zero and the control, the same quantity after a deliberate change, is non-zero. Each program exits with status 1 if a check fails. The programs read `input/action/` after checking it, `../action/shifted_bilinears.txt` as published, and `data/R1/` after checking checksums. Only `scripts/recast/build.py`, `remainder.py` and `scripts/flux/certificate.py` write, and they write only under `runs/R1/`. All arithmetic is exact: rationals, or integers in NumPy object arrays. The only exception is `check_parallel.py`, which works modulo a prime $`p\equiv1\bmod4`$ for the parts that are not Lorentzian.

## Conventions used by the programs

- The programs write $`s`$ for the $`\varrho`$ of the paper. The curvatures are $`4s\,I+W_4`$ and $`-s\,I+W_7`$, and $`q=G^2/24=36s`$. The vacua have $`s=-\tfrac14`$ ($`\mathrm{AdS}_4\times S^7`$, electric) and $`s=+\tfrac14`$ ($`\mathrm{AdS}_7\times S^4`$, magnetic, or Euclidean $`S^4\times H^7`$), with unit radius $`L`$ of the four-dimensional factor. Method B of `fr_split.py` and `fr_shifted.py` works at $`s=1`$ ($`G=6\,\epsilon_4`$) and divides by $`4^4=256`$ (constant) and $`4^2=16`$ (Weyl squares). Each class is homogeneous of degree four in $`(R,G^2)`$, so the constant and the Weyl-squared coefficients do not depend on the sign of $`s`$; this is checked.
- **The alternating contraction.** The Euler-type density enters $`\mathcal J_M=t_8t_8R^4+\tfrac14 E_8`$ with weight $`\tfrac14`$. The file `E.txt` carries no $`\tfrac14`$: the programs apply it (`CLASSES` in `fr_split.py`, and `E` in `check_flux.py` and `fr_shifted.py`). `fr_split.py` also evaluates $`E_8`$ from its definition, $`2^8\,4!`$ times the sum over matchings of the diagonal curvature operator. All other classes have weight 1.
- The coefficients are those of `input/action/`, in the conventions of the derivation. No even class depends on the translation. The odd classes enter only through checks that they vanish.
- $`W^2=W_{abcd}W^{abcd}`$, and $`L_3(W)=4\,W_{abcd}W_{abef}W_{cdef}-8\,W_{abcd}W_{aecf}W_{bedf}`$, which is `4*i - 8*j` in `check_flux.py`. The column `cubic7 (I,J)` of `fr_split.py` gives the coefficients of these two cubic invariants.

## What is computed, step by step

| step | class | program, check | first input | output (last independent quantity) | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| 1. Classes that vanish | action | `fr_split.py`, first 9 checks; `check_flux.py`, "odd densities on closed simple flux" | the 9 operator files with $`\nabla G_4`$ (among them `Lodd`); the 7 odd files | every monomial of the 9 classes contains $`\nabla G_4`$. On closed simple flux no odd monomial gets the 7 transverse indices its $`\epsilon`$ needs (each $`\nabla G`$ gives at most 1, each $`R`$ at most 2, each $`G`$ none) | E.1, first paragraph | exact (count) | number of monomials; the same count with $`\nabla G`$ allowed 4 transverse indices |
| 2. Constant and Weyl squares, class by class | action | `fr_split.py`: method A (`product_curvature.diagonal`, contraction of $`G`$ by the determinant identity) and method B (direct `einsum` of every monomial, generic exact Weyl tensors) | the 6 classes $`t_8t_8R^4`$, $`E`$, $`G^2R^3`$, $`G^4R^2`$, $`G^6R`$, $`G^8`$ with weights $`1,\tfrac14,1,1,1,1`$ | per-class constant, $`W_4^2`$ and $`W_7^2`$ coefficients and cubic Weyl terms: the rows of `tab:W2-FR` | method A = method B class by class; sign of $`s`$ irrelevant | exact | method B with the first monomial of every class dropped; the odd cubic term in $`s`$ |
| 3. Totals | action | `fr_split.py`, "totals 31104, 3456, -864" | step 2 | $`a_0=31104`$, $`a_2=3456`$, $`a_2=-864`$ (`eq:FRvalues`) | `eq:FRvalues` (comparison) | exact | the total without $`G^8`$ |
| 4. $`\mathcal L_8`$ on products | action | `check_flux.py`, "Einstein product s=1, -2, 3" | the same 6 classes | the full polynomial in $`(W_4,W_7)`$ on diagonal curvature operators: $`t_8t_8W^4`$ of each factor, $`48\,W_4^2W_7^2`$, $`1152\,s\,L_3`$, $`55296\,s^2W_4^2`$, $`-13824\,s^2W_7^2`$, $`7962624\,s^4`$ | `eq:W2-FRdensity` (expanded) | exact | the coefficient of $`L_3`$ |
| 5. Further parallel-flux identities | action | `check_flux.py`: "g160/g240 symmetric squares", "simple G6R and G8", "projected G4R2", "moving plane", "three surfaces (X)", "single flux overlap" | the action files; the two certificates `data/R1/g160.txt`, `g240.txt` (checksums verified) | `eq:W2-three` at 7 flux distributions; its overlap with `eq:W2-FRdensity`; $`G^8=\tfrac{4721614561}{324}q^4`$ on simple flux | `eq:W2-three` | exact | see the printed controls; the certificate check without the first original term |
| 6. Quartic term | action | `weyl96.py` | `t8t8R4.txt` | $`t_8t_8W^4=96\,W_+^2W_-^2`$ in four dimensions, and equality with the trace formula for $`t_8`$ | `eq:W2-4dred` (Section 4.2) | exact | 95 in place of 96 |
| 7. The shifted form on the vacua | action | `fr_shifted.py` (`--constant`: first 8 checks) | $`J`$ from `t8t8R4.txt` and `E.txt`; `../action/shifted_bilinears.txt` (74 rows, read by `shifted_table.py`) | Einstein equation, $`[\nabla,\nabla]G=0`$, $`\mathcal R`$ on the background, $`\mathrm{Ric}(\mathcal R)=M/4`$. Constant: $`J(\mathcal R)=-4346784`$, $`Q(\mathcal R)=-15338160`$, $`\widetilde{\mathcal L}_{(0,8,0)}=19716048`$, sum $`31104`$. Full run: the Weyl-squared columns and $`T(\mathcal R)`$ without Weyl-squared term | E.1, paragraph on the shifted form (about $`-140`$, $`-490`$, $`+630`$ times the total); `eq:FRvalues` | exact | one coefficient of $`T`$ or of a $`Q`$ row changed by $`\tfrac1{45}`$ |
| 8. The shifted table from the action | action, then comparison | `recast/build.py` → `recast/remainder.py` → `recast/compare_shifted.py` | the even operator files (weights 16 and 8/3 for B32 and B33 are built in, as in the derivation conventions) | `build.py`: the cubic shift (rank 4; the wrong sign of the $`H_{ab,cd}`$ direction is rejected), the algebraic terms in bilinears (14, 1, 59). `remainder.py`: the change of basis to the shifted curvature with the $`T`$ coefficient going from $`\tfrac{436}{45}`$ to $`-\tfrac{464}{45}`$, the shifted table and its remainder linear in $`P`$, $`[\nabla,\nabla]G`$ and $`G\wedge G`$ (`eq:W5-recast`) | `../action/shifted_bilinears.txt` (row by row) | exact | the remainder with the linear coefficient changed by 1; the compared table with one coefficient changed by $`\tfrac1{45}`$ |
| 9. Off-shell identities (optional) | action | `recast/check.py` | step 8 output | reverse expansion of the recast tables into the original basis, the symmetric second derivatives cancelling, the cyclic identity by symmetric squares | `eq:W5-recast` | exact | 15 non-zero controls |
| 10. Cubic consistency and supercovariant curvature (optional) | action | `recast/check_parallel.py` | `G2R3.txt`, `t8t8R4.txt`, `E.txt` | the $`(3,2,0)`$ coordinates and the four shift directions at parallel-flux points; the $`\Gamma^{(2)}`$ part of $`[D_a,D_b]`$ | `eq:W5-cubic`, `eq:W5-susy` | exact (mod $`p`$; Lorentzian fit in rationals) | opposite sign of the Einstein term; unit change of 21 of the 24 $`G^2R^3`$ coefficients |

`eq:W2-a0Einstein` follows from `eq:W2-FRdensity` by arithmetic at $`\varrho=-1/(4L^2)`$: $`1152\varrho=-288`$, $`1152\cdot12\varrho^2\cdot(-1)=-864`$. No program evaluates it separately. Steps 2 and 4 check the coefficients that enter it.

## Expected output

`fr_split.py` ends with

```
class      constant          W4^2              W7^2         cubic4 (s=-1/4)  cubic7 (I,J) (s=-1/4)
t8t8R4           71361/4           1278            666          0  96, -192
E                  15120           1260           -288          0  -768, 1536
G2R3            -1020654          -6048          -6264          0  -480, 960
g240         -29286117/2           6966           5022          0  0, 0
g160        -95597033004              0              0          0  0, 0
g080      382450779441/4              0              0          0  0, 0
total              31104           3456           -864

18/18 checks passed in 16.83 s
```

The rows `t8t8R4` and `E` add up to the row $`\mathcal J_M`$ of `tab:W2-FR`: $`\tfrac{131841}{4}`$, $`2538`$, $`378`$. The other rows are the rows of that table. The cubic column adds up to $`-1152\,I+2304\,J=-288\,L_3`$ at $`s=-\tfrac14`$, the term $`1152\varrho L_3`$ of `eq:W2-FRdensity`. In four dimensions it vanishes class by class.

`check_flux.py` ends with `19/19 checks passed`, `weyl96.py` with `12/12 checks passed`, and `shifted_table.py` with `PASS counts 14, 1, 59 and T coefficient -464/45 of app:shifted`. `fr_shifted.py --constant` ends with

```
J(Rs)        constant (|s|=1/4) -4346784
Q(Rs)        constant (|s|=1/4) -15338160
Lt_(0,8,0)   constant (|s|=1/4) 19716048

8/8 checks passed in 140.58 s (--constant)
```

`build.py` prints `PASS cubic shift, rank 4, wrong H sign rejected`, `PASS algebraic counts Counter({0: 59, 2: 14, 1: 1})` and tables of term counts. `remainder.py` prints four `PASS` lines, the last being `PASS shifted remainder plus transfer, residual 0, control 1`. `compare_shifted.py` prints `PASS regenerated table = published table, row by row mismatches 0 control 1`.

## Related checks in the same directory

- `scripts/flux/x8_sign.py` (standard library, 7 s, 16 MB): the sign of $`X_8`$ against the Pontryagin forms in `sec:W1-known` and `eq:X8` (Section 2.2). It checks $`X_8=-\tfrac1{48}(p_2-\tfrac14p_1^2)`$ on random antisymmetric matrices, the Pontryagin numbers of $`\mathbb{CP}^2`$ and $`\mathbb{CP}^4`$ ($`\int_{\mathbb{CP}^4}X_8=-\tfrac5{64}`$), and $`\int X_8=-\chi/24`$ on a Calabi–Yau fourfold. This is a formula check and does not read the action. Control: $`+\tfrac1{48}`$ fails. It ends with `ALL PASS`.
- `scripts/flux/certificate.py` regenerates the two certificates of step 5 from the action. It writes them to `runs/R1/flux/`. The supplied copies in `data/R1/` are the ones read by `check_flux.py`, and comparing the two shows whether the regenerated copies are identical.

## Limits

- **Scope of the backgrounds.** Every statement here holds for products of Einstein spaces with *parallel* flux, $`\nabla G_4=0`$, and $`G_4`$ along $`M_4`$ (or, for `eq:W2-three`, along products of three surfaces), on solutions of the two-derivative equations. Only the local terms are included; $`A_3\wedge X_8`$ is not, as in `tab:W2-FR`. `eq:W2-FRdensity` is checked on diagonal curvature operators, which have independent quadratic and cubic Weyl invariants in seven dimensions. The two Weyl-squared coefficients are also checked on generic Weyl tensors. The quartic $`t_8t_8W^4`$ terms are identified, not reduced. None of this extends to wrapped M5-brane backgrounds (Sections 4.6–4.7). There the flux is not confined to one parallel four-form on a product of Einstein spaces, or it has derivatives. Those backgrounds satisfy the hypotheses of `eq:W2-three` only when they are products of three surfaces and an Einstein five-manifold with constant fluxes $`x_i`$. No program here evaluates a wrapped-brane solution.
- `eq:W2-FRdensity` is not checked term by term against the paper's statement that $`t_8t_8R^4`$ and $`E_8`$ each contribute $`24\,W_4^2W_7^2`$. Only the sum $`48`$ is checked (step 4). Likewise, that individual contractions of $`\mathcal L_{(3,2,0)}`$ generate four-dimensional cubic terms is not checked; the classes give zero.
- The full shifted identity `eq:W5-recast` holds off shell only with the remainder $`\Delta\mathcal L`$. That remainder is written by `remainder.py` to `runs/R1/recast/shifted_extra.txt` and is not part of the published action. `check.py` and the controls of `remainder.py` test it.
- `fr_shifted.py` without `--constant`, `check.py`, `check_parallel.py` and `certificate.py` were not rerun in the public copy (time). Their record from the original tree is: 13/13 in 183 s; 15/15 in 30 s; 18/18 at both primes in 335 s each; and both certificates regenerated in 19 s, after which `check_flux.py` passed on them.
