# The eight-derivative action of eleven-dimensional supergravity

This repository contains the complete eight-derivative bosonic action of eleven-dimensional supergravity, determined from the supersymmetry of tree amplitudes with up to eight fields. At order $`\ell_p^6`$ relative to the two-derivative theory the action is

```math
S_8=b_1T_{M2}\int\mathrm d^{11}x\,\sqrt{-g}\,\mathcal L_8-T_{M2}\int A_3\wedge X_8\,,
```

where $`\mathcal L_8`$ contains the pure-curvature combination $`t_8t_8R^4+\tfrac14E`$ together with every coupling of the four-form $`G_4=\mathrm dA_3`$, with and without its derivatives, from four to eight fields, and $`X_8`$ is the eight-form of the Chern–Simons coupling. Every coefficient is an exact rational number. The action is written in the basis of monomials in which it was determined; another choice of basis gives an action that differs from this one by field redefinitions and total derivatives. The files are in the conventions of the paper, and their coefficients are those printed in its appendix on the full eight-derivative action.

This repository accompanies *The eight-derivative action of eleven-dimensional supergravity* by Nikolay Bobev and Friðrik Freyr Gautason.

| Directory | Contents |
|---|---|
| [action/](action/) | The exact coefficients in the conventions of the paper, the operator weights and the shifted-curvature table for parallel flux. |
| [code/](code/README.md) | Julia programs for tree amplitudes, contact interactions, supersymmetry constraints and the determination of the eight-derivative couplings. |
| [tools/](tools/convention.py) | The translator between the conventions of the paper and those used in the derivation. |
| [verification/](verification/README.md) | Checks of selected results in Sections 4 and 5 and the appendices, including the Freund–Rubin reduction, black hole thermodynamics and the thermal BMN free energy. |

To check the action conventions with Python 3, run `python3 tools/convention.py check action` from the repository root. For a first calculation from the action, follow the [verification guide](verification/README.md) to reproduce the Freund–Rubin coefficients.

## Planned additions

The complete action is available in [action/](action/). We plan to extend the verification package with the real-mass deformations (§4.4 and Appendix E): we plan to add the 85 quadrature records for the one-scalar solution so that readers can repeat the sum that gives the gravitational correction to the free energy.

The four-dimensional action of §4.2 is derived in the [verification package](verification/04-holography/4.2-minimal/README.md) from the action on solutions without graviphoton, assuming that the four-dimensional theory is supersymmetric. We have tested this assumption by comparing the complete reduced action with the supersymmetric prediction; the stored evaluations of the action used in that comparison are not part of this repository.

The [verification guide](verification/README.md) lists which results can already be computed from the action, which checks use stored numerical data and which calculations are still missing.

## Contact

If you find an error or would like a script that is missing from this repository, please contact the authors of the paper.

## Conventions

We use mostly-plus signature, with the Riemann tensor defined by $`[\nabla_M,\nabla_N]V^P=R^P{}_{QMN}V^Q`$ and the Ricci tensor by $`R_{MN}=R^P{}_{MPN}`$, so that spheres have positive curvature. A $`p`$-form is $`\omega_p=\frac1{p!}\,\omega_{M_1\cdots M_p}\,\mathrm dx^{M_1}\wedge\dots\wedge\mathrm dx^{M_p}`$, and the four-form field strength is $`G_4=\mathrm dA_3`$, in components $`G_{MNPQ}=4\,\partial_{[M}A_{NPQ]}`$. The orientation is fixed by $`\epsilon_{01\cdots10}=+\sqrt{-g}`$, so that $`\epsilon^{01\cdots10}=-1/\sqrt{-g}`$. The two-derivative action is

```math
S_2=\frac{1}{2\kappa_{11}^2}\int\Big[R\star1-\frac12\,G_4\wedge\star G_4-\frac16\,A_3\wedge G_4\wedge G_4\Big]\,,
```

whose four-form kinetic term is $`-\tfrac1{48}\sqrt{-g}\,G_{MNPQ}G^{MNPQ}`$. The gravitational coupling, the M2-brane tension and the coefficient of the eight-derivative action are

```math
\begin{aligned}
2\kappa_{11}^2&=(2\pi)^8\ell_p^9\,, \\
T_{M2}&=\frac1{(2\pi)^2\ell_p^3}\,, \\
b_1&=\frac1{(2\pi)^4\,3^2\,2^{13}}\,,
\end{aligned}
```

so that $`b_1T_{M2}=\frac{\pi^2}{18432}\,\ell_p^6/(2\kappa_{11}^2)`$, and every coefficient in the files is in units of $`b_1T_{M2}`$, with unit weight on $`t_8t_8R^4`$. The pure-curvature part is $`t_8t_8R^4+\tfrac14E=t_8t_8R^4+4L_4=t_8t_8R^4-\tfrac1{4!}\epsilon_{11}\epsilon_{11}R^4`$, where $`E=\sum_{\sigma\in S_8}\text{sgn}\sigma\,R^{a_{\sigma(1)}a_{\sigma(2)}}{}_{a_1a_2}\cdots R^{a_{\sigma(7)}a_{\sigma(8)}}{}_{a_7a_8}=16\,L_4`$ is the alternating product of four curvatures and $`L_4`$ the eight-derivative Lovelock density. The tensor $`t_8`$ is defined by its contraction with four antisymmetric matrices,

```math
\begin{aligned}
t_8M_1M_2M_3M_4&=8\,\mathrm{tr}\big(M_1M_2M_3M_4+M_1M_3M_2M_4+M_1M_3M_4M_2\big) \\
&\quad{}-2\big(\mathrm{tr}\,M_1M_2\,\mathrm{tr}\,M_3M_4+\mathrm{tr}\,M_1M_3\,\mathrm{tr}\,M_2M_4\\
&\qquad{}+\mathrm{tr}\,M_1M_4\,\mathrm{tr}\,M_2M_3\big)\,,
\end{aligned}
```

and in $`t_8t_8R^4`$ one $`t_8`$ acts on the first index pair of each Riemann tensor and the other on the second. The eight-form of the Chern–Simons term is

```math
X_8=\frac{1}{(2\pi)^4}\Big[\frac1{192}\,\mathrm{tr}R^4-\frac1{768}\,\big(\mathrm{tr}R^2\big)^2\Big]\,,
```

with the traces taken over the curvature two-form $`R^a{}_b=\tfrac12R^a{}_{bMN}\,\mathrm dx^M\wedge\mathrm dx^N`$. Since $`A_3\wedge\mathrm{tr}R^4=-\tfrac1{96}\sqrt{-g}\,\epsilon A\,\mathrm{tr}R^4\,\mathrm d^{11}x`$ and $`(2\pi)^4\cdot192\cdot96\,b_1=\tfrac14`$, the Chern–Simons term becomes $`b_1T_{M2}\int\mathrm d^{11}x\,\sqrt{-g}\,\big(4\,\epsilon A\,\mathrm{tr}R^4-\epsilon A(\mathrm{tr}R^2)^2\big)`$, which is how it appears in the files.

## The files of the action

Each line of an operator file gives one monomial, as an exact rational coefficient followed by the factors of the monomial, separated by spaces. Lines that begin with `#` are comments; every operator file begins with a header that names the term, its class, the number of its monomials, its weight and the conventions. A coefficient is an integer or a fraction written `p//q`. The factors are

- `R:abcd` for $`R_{abcd}`$,
- `G:abcd` for $`G_{abcd}`$,
- `D:abcde` for $`\nabla_aG_{bcde}`$,
- `C:abc` for $`A_{abc}`$, which occurs only in the Chern–Simons term,
- `E:abcdefghijk` for the alternating tensor $`\epsilon^{abcdefghijk}`$ with upper indices, normalized by $`\epsilon_{01\cdots10}=+\sqrt{-g}`$.

Each letter appears exactly twice in a monomial. A letter carried by two tensors, or twice by the same tensor, is contracted with the inverse metric, $`X_{\cdots a\cdots}Y_{\cdots a\cdots}\equiv g^{ab}X_{\cdots a\cdots}Y_{\cdots b\cdots}`$, so that a time-like contraction carries a minus sign, while a letter carried by `E` contracts the upper index of $`\epsilon`$ with the lower index of the other factor. The line `16 R:abab R:cdcd R:efef R:ghgh` of `E.txt`, for instance, is $`16\,R^4`$, with $`R`$ the Ricci scalar. Every monomial, with or without $`\epsilon`$, enters the action with the factor $`\sqrt{-g}`$, and the sum of the monomials of a file is multiplied by the weight of that file in `weights.txt`, so that

```math
\begin{aligned}
S_8&=b_1T_{M2}\int\mathrm d^{11}x\,\sqrt{-g}\, \\
&\quad{}\sum_{\text{files}}(\text{weight})\sum_{\text{lines}}(\text{coefficient})\times(\text{monomial})\,,
\end{aligned}
```

where the two files of the Chern–Simons term together give $`-T_{M2}\int A_3\wedge X_8`$ and all the others give $`\mathcal L_8`$. The terms with an odd number of four-forms are odd under parity, and every one of their monomials contains $`\epsilon`$. For every class from five fields on, the monomials are chosen such that their contact amplitudes are linearly independent and span those of all terms of the class, and monomials with vanishing coefficient are omitted.

The files and the terms they contain are listed in the table below, where a class $`(n_R,n_G,n_\nabla)`$ collects the terms with $`n_R`$ Riemann tensors and $`n_G`$ four-forms, $`n_\nabla`$ of which carry a derivative. The weights of the two files of $`\mathcal L_{(2,2,2)}`$ and $`\mathcal L_{(0,4,4)}`$ are one because the factors $`16`$ and $`\tfrac83`$ that multiply the tensor structures of eqs. (3.2) and (3.3) of Peeters, Plefka and Stern (hep-th/0507178) are absorbed into their coefficients.

| file | term | class | fields | weight | monomials |
|---|---|---|---|---|---|
| `t8t8R4.txt` | $`t_8t_8R^4`$ | (4,0,0) | 4 | 1 | 36 |
| `E.txt` | $`E`$ | (4,0,0) | 4 | 1/4 | 25 |
| `B32.txt` | $`\mathcal L_{(2,2,2)}`$ | (2,2,2) | 4 | 1 | 11 |
| `B33.txt` | $`\mathcal L_{(0,4,4)}`$ | (0,4,4) | 4 | 1 | 10 |
| `Lodd.txt` | $`\mathcal L_{(1,3,3)}`$ | (1,3,3) | 4 | 1 | 1 |
| `C_trR4.txt` | $`\epsilon A\,\mathrm{tr}R^4`$ | Chern–Simons | 5 | 4 | 1 |
| `C_trR2sq.txt` | $`\epsilon A(\mathrm{tr}R^2)^2`$ | Chern–Simons | 5 | -1 | 1 |
| `G2R3.txt` | $`\mathcal L_{(3,2,0)}`$ | (3,2,0) | 5 | 1 | 24 |
| `g231.txt` | $`\mathcal L_{(2,3,1)}`$ | (2,3,1) | 5 | 1 | 41 |
| `g142.txt` | $`\mathcal L_{(1,4,2)}`$ | (1,4,2) | 5 | 1 | 138 |
| `g053.txt` | $`\mathcal L_{(0,5,3)}`$ | (0,5,3) | 5 | 1 | 69 |
| `g240.txt` | $`\mathcal L_{(2,4,0)}`$ | (2,4,0) | 6 | 1 | 118 |
| `g151.txt` | $`\mathcal L_{(1,5,1)}`$ | (1,5,1) | 6 | 1 | 237 |
| `g062.txt` | $`\mathcal L_{(0,6,2)}`$ | (0,6,2) | 6 | 1 | 346 |
| `g160.txt` | $`\mathcal L_{(1,6,0)}`$ | (1,6,0) | 7 | 1 | 172 |
| `g071.txt` | $`\mathcal L_{(0,7,1)}`$ | (0,7,1) | 7 | 1 | 260 |
| `g080.txt` | $`\mathcal L_{(0,8,0)}`$ | (0,8,0) | 8 | 1 | 147 |
| total | | | | | 1637 |

The files can be read with the functions of `tools/convention.py`, which uses the Python standard library only; for instance,

```python
import sys; sys.path.insert(0, "tools")
from convention import read_rows, read_weights
weights = read_weights("action/weights.txt")            # {"t8t8R4": Fraction(1, 1), "E": Fraction(1, 4), ...}
comments, rows = read_rows("action/g231.txt")            # rows: [(Fraction(16, 1), ["E:abcdefghijk", "R:mblk", ...]), ...]
```

## The shifted-curvature form

On a solution of the two-derivative equations with parallel four-form, $`\nabla G_4=0`$, which includes the Freund–Rubin backgrounds $`\mathrm{AdS}_4\times X_7`$ and $`\mathrm{AdS}_7\times S^4`$, only the terms without derivatives of $`G_4`$ and the Chern–Simons term survive, and in the appendix of the paper on the shifted curvature they are rewritten as

```math
\begin{aligned}
S_8&=b_1T_{M2}\int\mathrm d^{11}x\,\sqrt{-g}\,\Big(J(\mathcal R)+Q(\mathcal R)+\widetilde{\mathcal L}_{(0,8,0)}\Big) \\
&\quad{}-T_{M2}\int A_3\wedge X_8\,,
\end{aligned}
```

in terms of the bilinears $`S=G_{abcd}G_{abcd}`$, $`M_{ab}=G_{aijk}G_{bijk}`$, $`H_{ab,cd}=G_{abij}G_{cdij}`$ and $`N_{abc,def}=G_{abci}G_{defi}`$, contracted with the rule above, and of the shifted curvature

```math
\begin{aligned}
\mathcal R_{abcd}&=R_{abcd}-\frac16\,H_{ab,cd}-\frac1{24}\big(H_{ac,bd}-H_{ad,bc}\big) \\
&\quad{}+\frac1{24}\big(g_{ac}M_{bd}-g_{ad}M_{bc}-g_{bc}M_{ad}+g_{bd}M_{ac}\big) \\
&\quad{}-\frac{S}{288}\,\big(g_{ac}g_{bd}-g_{ad}g_{bc}\big)\,.
\end{aligned}
```

Here $`J(\mathcal R)`$ is $`t_8t_8R^4+\tfrac14E`$ with $`R`$ replaced by $`\mathcal R`$ in every monomial of `t8t8R4.txt` and `E.txt` as written there; since $`\mathcal R`$ does not obey the cyclic identity, the monomials have to be used as they stand. The file `shifted_bilinears.txt` contains the contractions of $`Q(\mathcal R)`$ and of $`\widetilde{\mathcal L}_{(0,8,0)}`$, each with weight one, with the factors

- `X:abcd` for $`\mathcal R_{abcd}`$,
- `H:abcd` for $`H_{ab,cd}`$,
- `M:ab` for $`M_{ab}`$,
- `N:abcdef` for $`N_{abc,def}`$,
- `S` for $`S`$, a factor without indices.

It has the format of the operator files, with a header, and its comment lines group the contractions by their factors: `# HHXX (5)` heads the five contractions of two shifted curvatures with two $`H`$, for instance. The file contains no $`\epsilon`$ and no weights, and is therefore the same in the conventions of the paper and in those of the derivation.

| file | terms | contractions |
|---|---|---|
| `shifted_bilinears.txt` | $`Q(\mathcal R)`$ and $`\widetilde{\mathcal L}_{(0,8,0)}`$ | 74 |

## The conventions of the derivation and the translator

The code that derived the action works in slightly different conventions, which are more convenient for the computation of amplitudes, and its own files of the action are written in them. They differ from those of the paper in three points, which is why the translator `tools/convention.py` is provided with the files.

The first concerns the alternating symbol. The derivation uses the numerical symbol $`\tilde\varepsilon^{a_1\cdots a_{11}}`$ with $`\tilde\varepsilon^{01\cdots10}=+1`$, with the same orientation, $`\mathrm dx^{a_1}\wedge\dots\wedge\mathrm dx^{a_{11}}=\tilde\varepsilon^{a_1\cdots a_{11}}\,\mathrm d^{11}x`$, and a monomial that contains it is a density, which enters the action without the factor $`\sqrt{-g}`$. Raising the indices of $`\epsilon_{01\cdots10}=+\sqrt{-g}`$ with the inverse metric gives $`\epsilon^{a_1\cdots a_{11}}=\det(g^{-1}) \sqrt{-g}\,\tilde\varepsilon^{a_1\cdots a_{11}}=-\tilde\varepsilon^{a_1\cdots a_{11}}/\sqrt{-g}`$, since $`\det g<0`$ in mostly-plus signature, so that

```math
c\,\tilde\varepsilon\,X\,\mathrm d^{11}x=-c\,\sqrt{-g}\,\epsilon\,X\,\mathrm d^{11}x\,.
```

The coefficient of every parity-odd monomial therefore has the opposite sign in the derivation's files, which are those of $`\mathcal L_{(1,3,3)}`$, $`\mathcal L_{(2,3,1)}`$, $`\mathcal L_{(0,5,3)}`$, $`\mathcal L_{(1,5,1)}`$ and $`\mathcal L_{(0,7,1)}`$. For the two monomials of the Chern–Simons term the sign is carried by the weights instead, which are $`-4`$ and $`1`$ in the derivation and $`4`$ and $`-1`$ here, while the monomials keep the coefficient one. The forms $`A_3\wedge G_4\wedge G_4`$ and $`A_3\wedge X_8`$, and the action itself, are the same in both conventions.

The second point is a normalization. In the derivation the files of $`\mathcal L_{(2,2,2)}`$ and $`\mathcal L_{(0,4,4)}`$ keep the normalization of the tensor structures of Peeters, Plefka and Stern, with weights $`16`$ and $`\tfrac83`$; here these weights are absorbed into the coefficients.

The third point concerns amplitudes only. The amplitude of an eight-derivative operator $`\mathcal O`$ is the part of $`\int\mathrm d^{11}x\,\sqrt{-g}\,\mathcal O`$ that is multilinear in the polarizations, evaluated on the solution of the two-derivative field equations sourced by the external plane waves. With plane waves $`e^{ik\cdot x}`$, as in the paper, the four-graviton amplitude of $`t_8t_8R^4`$ is $`192\,stu\,M_\text{tree}`$, where $`s`$, $`t`$, $`u`$ are the Mandelstam invariants and $`M_\text{tree}`$ is the two-derivative tree amplitude of the same four gravitons. The code uses real plane waves, with derivatives replaced by momenta without a factor of $`i`$, and finds $`-192\,stu\,M_\text{tree}`$ instead. This choice does not affect the action, and the translator leaves the files unchanged by it; it matters only when amplitudes computed with the code are compared with those of the paper.

The translator acts on the seventeen operator files and `weights.txt`; it uses the Python standard library only. From the directory that contains this README,

```sh
python3 tools/convention.py check action                             # conventions of the paper? round trip paper -> derivation -> paper
python3 tools/convention.py to-derivation action action-derivation   # paper -> derivation conventions
python3 tools/convention.py to-paper action-derivation action-paper  # derivation -> paper conventions
python3 tools/convention.py identify action-derivation               # which conventions a directory is in
```

The two directions write a new directory with one file per operator and a file of weights, in the target conventions, and leave the input untouched; the operator files keep their names and order of monomials, and only coefficients and weights change. The weights identify the conventions: $`E`$ has weight $`\tfrac14`$ in both, while the weights of `B32`, `B33` and of the two Chern–Simons monomials are $`1`$, $`1`$, $`4`$, $`-1`$ here and $`16`$, $`\tfrac83`$, $`-4`$, $`1`$ in the derivation, and every other weight is one. Before anything is written, the translator requires exactly the seventeen operator files, each weight given once, and the weights of the conventions the direction starts from, and it requires an output directory that is new or empty and does not overlap the input; otherwise it stops with a message and writes nothing. This prevents a translation in the wrong direction, a second translation and a translation in place. The operator files are written with coefficients `p//q` in both directions. The file `weights.txt` is written in the spelling of its conventions: here with `p//q` and the names of the files, in the derivation's with `p/q` and the names `t8t8R^4`, `C_trR^4`, `C_(trR^2)^2` used by the files of the derivation. Either spelling is accepted on input. The command `check` requires the conventions of the paper, translates every file to those of the derivation and back, and reports for each file whether every coefficient and every weight is recovered; it stops with an error if a file mixes monomials with and without $`\epsilon`$, since the sign rule would then be ambiguous. These commands check the conventions and the translation, not the coefficients themselves. We have verified that the files of this directory, translated to the derivation conventions, reproduce term by term the files produced by the derivation, weights included, and that they agree coefficient by coefficient with the action printed in the paper.

## Derivation of the action

The directory `code/` contains the code with which the action was derived, in Julia (version 1.12) with its standard library only. It consists of four parts, each with its own README and regression scripts. The first, `code/sugra/`, computes the two-derivative tree amplitudes of gravitons and three-form quanta at any multiplicity by a perturbiner, solving the classical field equations order by order on a sum of plane waves. The second, `code/contact/`, enumerates the contractions of each eight-derivative class and evaluates their on-shell contact amplitudes, exactly modulo a prime. The third, `code/susy/`, computes the tree amplitudes of ten-dimensional super-Yang–Mills theory with gluons and gluinos, their double copy, and from them the spaces of supersymmetric amplitudes. The fourth, `code/eight/`, evaluates the eight-derivative operators on the classical solution, which includes the exchange diagrams and the covariant completion of the terms with fewer fields, and solves the linear systems that fix the coefficients class by class. The code works in the conventions of the derivation described above, and writes the three-form potential as $`C`$; an action in the conventions of the paper is brought to those of the code with `tools/convention.py to-derivation`.

## Verification of the calculations in the paper

The directory `verification/` contains Python programs that start from the files of `action/` and reproduce calculations of Sections 4 and 5 and of the appendices of the paper: the action on Freund–Rubin and other holographic backgrounds, the reduction to four-dimensional minimal gauged supergravity, black-hole thermodynamics and the BMN matrix model, among others. Its [README](verification/README.md) explains the setup, gives a first result that takes under 20 seconds, and lists for each section the programs, what they compute, their run times and how far they have been tested. The file `verification/SHA256SUMS` contains the SHA-256 checksums of the files of `action/`, of the translator and of the programs.

## Licence

Everything in this repository, data and code alike, is licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0), <https://creativecommons.org/licenses/by/4.0/>. You may share and adapt it for any purpose, provided that you give appropriate credit, which for scientific use means citing the paper.
