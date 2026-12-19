# Inventory of `verification/`

Every file of this directory, with its role, and every supplied input with its source and checksum. The SHA-256 checksums of all of them, of the published action in `../action/` and of the translator are in `SHA256SUMS`; from this directory, `shasum -a 256 -c SHA256SUMS` (or `sha256sum -c SHA256SUMS`) checks them. The last column of the file tables names the guides that refer to a file (`index` is `README.md`). Paths are relative to this directory.

## The published action

These files are not part of this directory. They are listed here because every program starts from them.

| file | SHA-256 |
|---|---|
| `../action/B32.txt` | `8c61144cb50dae22f238bc7902e80262e1eaa887b3b113cc9c31058ef80e0d73` |
| `../action/B33.txt` | `df61f322fbb0b9082e999bb4380d00e1ea16050c3f5e8d2cbfb5659411f186ae` |
| `../action/C_trR2sq.txt` | `395e2709985bd0a169d366599cc527e690550be8e4d8e8150d4bf2c5c508e19b` |
| `../action/C_trR4.txt` | `5d3c2190ee5225b9ba7e788f39bc390bc45fed4d1470005c0f70a5681d1e1dcb` |
| `../action/E.txt` | `399abf935ae546fe42f5b99bfa54054b9064c85247b49c0ce35588bfe3d46f02` |
| `../action/G2R3.txt` | `696ebb6f4122f7a81034500f35f8d95fc52d2fa5bca7af7e11eff2cfac23bcc2` |
| `../action/Lodd.txt` | `bc1e0b307fe3ab016aa132f752460882dfacde49aeaccf35767c07a9a2fb4fef` |
| `../action/g053.txt` | `f4fd2e2f15aeaee4623f3616f90c27df7c4db6c9598b3ac735f5d240f7e36781` |
| `../action/g062.txt` | `a4edbe7bebb6cfb84c04c2fe5472779415bc3778070981eb1b63d0d4cc562a58` |
| `../action/g071.txt` | `0f0a0b364270a3bae23240581ee9c9e56876b087646fe3c365b83a76de125533` |
| `../action/g080.txt` | `f5a9b5267427bd3e0ac566b5109e1c6e7c9c2199029fbba13ba0f051c1ac67db` |
| `../action/g142.txt` | `d0bba85be6cb24f5b11d32d84c9c01421a1cc542ca2c9eb5d3641264a6102989` |
| `../action/g151.txt` | `fb85423db5906f74697d9c0fc8c8d87906fbf4e8ba6d12569c5e241efb99bf65` |
| `../action/g160.txt` | `a8b3b8bc87b6681ce130c1103fc444c8afc6a7d87bb9e0eb8ca9c10909748ee2` |
| `../action/g231.txt` | `f28166d25a34a5c6da1c28a9608fae14c447a4a2524c72112d50cd50aa56c9b9` |
| `../action/g240.txt` | `ea79204754596b3971636a767b89357c691725f1ea03b8547badf12cc8c3122a` |
| `../action/shifted_bilinears.txt` | `c096e6614ee56deadf370627ac27079ce1227414ac94d411a0daa6bb46079580` |
| `../action/t8t8R4.txt` | `7c3d5fee5b373e36e40b31bf9388857e7fdf258032adcaec38365f27e85a2b1b` |
| `../action/weights.txt` | `4e29d327117910a03a4f7b45848d1a38c3791c6f03ce4f8a3c4ffb8ed16dcf93` |
| `../tools/convention.py` | `0a0e133ac801bb8f75283a3800f748eadc5936215690d810ea19c5db46678eac` |

## Supplied inputs

All of them were computed for the paper by the programs named, from the action. Each is read only after its checksum has been compared with the one written in the program that reads it. The guide named in the last column describes its format, precision and use; `data/R1/`, `data/R7/` and `data/R8/` also contain a README.

| file | bytes | SHA-256 | content | read by | guide |
|---|---|---|---|---|---|
| `data/R1/g160.txt` | 16563 | `4d490587343b4961b9d7bfddb7b497577812f0ae86666281e2c96818589325e8` | the class $(1,6,0)$ rewritten with the commutator $[\nabla,\nabla]G$ (237 rows), written by `scripts/flux/certificate.py` from the action | `scripts/flux/check_flux.py` (through `verify.py`) | [4.1](04-holography/4.1-freund-rubin/README.md) |
| `data/R1/g240.txt` | 9847 | `8d338bf15d0ee2fa2354e8500d4123410061d333ca1cab8732248b9672677b34` | the same for the class $(2,4,0)$ (155 rows) | the same | [4.1](04-holography/4.1-freund-rubin/README.md) |
| `data/R6/prediction_cc0.json` | 1520 | `2b4b1c99afcb8f0730e5d14edb90f0e2b0337d52c10728e080c6bf7880353131` | the predicted real-mass series, written by `scripts/masses/series.py --write` | `scripts/masses/check_extract.py`, `scripts/masses/cc0/compare_c00.py` | [4.4](04-holography/4.4-masses/README.md) |
| `data/R6/c00_gravity.json` | 10841 | `0f44ba7904be9906721440e91165bd9e2cb679462f81df8d09ba68233ef09e2b` | the integral of the action over the one-scalar uplift $(c,0,0)$ at orders $c^4$, $c^6$, $c^8$, with its uncertainty, from 85 quadrature nodes | `scripts/masses/cc0/compare_c00.py`, `scripts/masses/cc0/check_record.py` | [4.4](04-holography/4.4-masses/README.md) |
| `data/R7/A16_nodes.json` | 728980 | `675e7dae916dab8cca94d8ece0d0cb2b1cdcc01e1d0cda417e2c8d8948382fa9` | the local action and the two pieces of $A_3\wedge X_8$ at the 752 quadrature nodes of the STU horizon A16 | `scripts/thermo/stu_unequal.py` (part F), `stu_compare.py`, `stu_node.py` | [5.2, unequal fluxes](05-black-holes/5.2-unequal-flux/README.md) |
| `data/R7/A16_summary.json` | 2061 | `ca4e49ade7ff3beed4362b65ec935b314c37365e6b6de2d3b86d980227087a16` | the totals of the node table by quadrature rule, and the exact certificate of one node | the same | [5.2, unequal fluxes](05-black-holes/5.2-unequal-flux/README.md) |
| `data/R8/coupling_structures.txt` | 47186 | `53b2ab6a8cdd36856b704d6382a79c30b75da8e82a1b1bfcf6c954ff3b93bcb3` | the 319 monomials of $\mathcal L_{(1,6,0)}$ and $\mathcal L_{(0,8,0)}$ on the smeared M2$\perp$M2 background, as exact combinations of 51 invariants, written by `scripts/noforce/fit.py` | `scripts/noforce/check_noforce.py` (through `pointwise.py`) | [D.6](appendices/D/D.6-branes/README.md) |
| `data/R8/integrals.txt` | 98607 | `ef2880e5a0366dc9187e26353f79d547afe7d678c21a90906e1fac56517ec2eb` | the integrals of the 51 invariant densities on 43 configurations of centres, about 31 significant digits, written by `integrate.jl` and `integrated.py --merge` | `scripts/noforce/check_noforce.py` (through `integrated.py`) | [D.6](appendices/D/D.6-branes/README.md) |

Three inputs are named by programs but not distributed. Without them the programs stop or skip the checks that need them, and say so: `data/R5/points/` (stored evaluations of the action for the fits of Section 4.2: `fourd/check_fourd.py --fit`, `--closure` and check Q3 of `fourd/parity/pointwise4d.py`), `data/R6/quad/` (the quadrature nodes of the one-scalar integral: `masses/cc0/check_record.py`), and `data/R3/ads7_bh_rows.json` (black-hole data compared with in the last part of `thermo/ads7_vacuum_charge.py`).

## Generated, not distributed

`input/` is written by `setup_action.py`; `runs/` receives the output of the programs that write. Both are disposable and ignored by `.gitignore`.

## Files

### Top level

| file | role | named in |
|---|---|---|
| `.gitignore` | generated input, output and undistributed data are not committed |  |
| `INVENTORY.md` | this list |  |
| `README.md` | the index: setup, first results, checks by section of the paper |  |
| `SHA256SUMS` | checksums of ../action/, ../tools/convention.py and every other file of this directory |  |
| `requirements.txt` | NumPy, SymPy and mpmath, in the tested versions |  |
| `setup_action.py` | writes input/action/, the action in the conventions of the derivation, from ../action/ |  |

### `examples/`

| file | role | named in |
|---|---|---|
| `example_io.py` | read the action through the shared reader and write only disposable output | index; [G](appendices/G/README.md), [I](appendices/I/README.md) |

### `scripts/`

| file | role | named in |
|---|---|---|
| `action_input.py` | the action as the verification scripts read it, and the places they may write | index |

### `scripts/bmn/`

| file | role | named in |
|---|---|---|
| `check_bmn.py` | regression for the thermal BMN free energy at order mu^2 from the eight-derivative action | index; [5.5-bmn](05-black-holes/5.5-bmn/README.md) |
| `check_inputs.py` | the inputs of the BMN calculation, read from the action, and the BFSS coefficient | [5.5-bmn](05-black-holes/5.5-bmn/README.md) |
| `density.py` | the order-s^2 eight-derivative density of the thermal BMN branch, sector by sector |  |
| `dual.py` | numbers a + b eps with eps^2 = 0 (eps = s^2, the order of the metric deformation), mpmath entries |  |
| `evaluator.py` | exact evaluation of the operators of the action (input/action/) on sparse frame tensors |  |
| `forms.py` | exact response coefficients of the order-mu^2 operators on the D0 background |  |
| `geom.py` | frame curvature and connection of a doubly warped product (symbolic part, generic) |  |
| `integrate.py` | I9 through order s^2 and the coefficients f0, f2, b0, b2 |  |
| `jets.py` | second-order Taylor jets in (dr, dz) with Dual (or mpf) coefficients |  |
| `quad.py` | Gauss-Legendre nodes and weights on [a, b] at the working precision (Newton on P_n) |  |
| `radial.py` | the two-derivative thermal BMN branch to order s^2, s = bar mu (g = r_+ = 1) |  |
| `uplift.py` | the eleven-dimensional fields of the thermal branch at a point, to order s^2 (g = r_+ = 1) |  |

### `scripts/flux/`

| file | role | named in |
|---|---|---|
| `certificate.py` | regenerates the certificates of data/R1/ from the action; writes runs/R1/flux/ | [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md) |
| `check_flux.py` | exact parallel-flux identities: eq:W2-FRdensity on products, eq:W2-three, G^8 on simple flux, the certificates of data/R1/ | [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md), [4.2-minimal](04-holography/4.2-minimal/README.md) |
| `commute.py` | the curvature dependence from commuting two derivatives on G |  |
| `fr_shifted.py` | Freund-Rubin constant and Weyl-squared coefficients split by the pieces of the shifted form | [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md), [H](appendices/H/README.md) |
| `fr_split.py` | the Freund-Rubin constant and Weyl-squared coefficients of the action, class by class (tab:W2-FR) | index; [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md), [4.2-minimal](04-holography/4.2-minimal/README.md), [D.5-torus](appendices/D/D.5-torus/README.md), [G](appendices/G/README.md) |
| `jet.py` | first jets of a varying simple flux satisfying the form equations |  |
| `product_curvature.py` | diagonal curvature operators on each factor; exact coefficient extraction |  |
| `reduce_flux.py` | contraction of a simple G by the determinant identity |  |
| `shifted_table.py` | Reader of the table of the shifted-curvature form, ../action/shifted_bilinears.txt (paper, app:shifted) | [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md), [H](appendices/H/README.md), [I](appendices/I/README.md) |
| `surfaces.py` | three Einstein surfaces and a five-dimensional Einstein factor |  |
| `verify.py` | comparison of the certificates of data/R1/ with the action, by polarization of R |  |
| `weyl96.py` | t8t8 W^4 = 96 W_+^2 W_-^2 for four-dimensional Weyl tensors, exactly | index; [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md), [4.2-minimal](04-holography/4.2-minimal/README.md), [5.1-method](05-black-holes/5.1-method/README.md) |
| `x8_sign.py` | Sign of X_8 against the Pontryagin forms, in exact rational arithmetic | [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md), [G](appendices/G/README.md) |

### `scripts/fourd/`

| file | role | named in |
|---|---|---|
| `check_fourd.py` | regression for the reduction to four dimensions: the uplift, four-dimensional identities, the action on AdS4 x S7 | [4.2-minimal](04-holography/4.2-minimal/README.md) |
| `chiral_fit.py` | field-counting coefficients c_{a,k} of the reduced Lagrangian on the chiral sector |  |
| `chiral_jets.py` | on-shell jets at a point of the chiral sector C_s of AdS4 (L = 1), exactly mod p |  |
| `cs.py` | the Chern-Simons term C ^ X8 of the action on the uplift, as a local 4d density | [5.2-ads4](05-black-holes/5.2-ads4/README.md) |
| `evaluate.py` | every operator of the action at one point, exactly modulo a prime p = 1 mod 4, p < 700000 | index; [D.6-branes](appendices/D/D.6-branes/README.md), [I](appendices/I/README.md) |
| `fit.py` | from the point values of points.py to the four-dimensional Lagrangian |  |
| `fourd.py` | four-dimensional invariants at a point (Lorentzian, mostly plus, eps_{0123} = +1 lower) |  |
| `fourfield.py` | the four-photon sector (W = 0) on AdS4 (L = 1), modulo total derivatives, exact mod p |  |
| `geometry.py` | the uplift of a 4d Einstein-Maxwell configuration to AdS4 x X7 at one point, exactly | [4.2-minimal](04-holography/4.2-minimal/README.md), [5.2-ads4](05-black-holes/5.2-ads4/README.md), [5.4-extremality](05-black-holes/5.4-extremality/README.md), [D.6-branes](appendices/D/D.6-branes/README.md) |
| `mu_conversions.py` | the holographic tests of Section 4 restated in the ensemble of fixed mu | [4.3-ensembles](04-holography/4.3-ensembles/README.md), [4.4-masses](04-holography/4.4-masses/README.md), [5.2-ads4](05-black-holes/5.2-ads4/README.md) |
| `n010_flux.py` | the Airy constant of AdS4 x N^{0,1,0}: flux on the filling and the Fermi gas | [4.3-ensembles](04-holography/4.3-ensembles/README.md) |
| `n010_torsion.py` | the torsion class of the AdS4 x N^{0,1,0} duals of T(k,r1,r2)_{N1,N2} (app:W2-SE of the paper) | [4.3-ensembles](04-holography/4.3-ensembles/README.md) |
| `points.py` | evaluate the action (every class, unit weights) on uplifted 4d configurations |  |
| `saddles.wls` | Mathematica: the integral of the D-term on the supersymmetric Euclidean saddles (optional) | index; [4.3-ensembles](04-holography/4.3-ensembles/README.md) |
| `se7.py` | the Bochner invariants, a_0, a_2 and the local Airy constant of regular Sasaki-Einstein X7, exactly | [4.2-minimal](04-holography/4.2-minimal/README.md) |

### `scripts/fourd/mixed/`

| file | role | named in |
|---|---|---|
| `common.py` | shared pieces of scripts/fourd/mixed/: density types, bases of contractions, stored logs |  |
| `cs_fit.py` | the local density of C ^ X8 on the uplift through eight fields, exactly |  |
| `data_fit.py` | the reduced Lagrangian as a density in the contraction bases (its fits need stored evaluations) |  |
| `target.py` | the on-shell density P predicted by eq:4daction (BCHR invariants and the D-term) |  |

### `scripts/fourd/parity/`

| file | role | named in |
|---|---|---|
| `audit_classes.py` | the sign of every monomial of the action under eleven-dimensional parity | [4.2-minimal](04-holography/4.2-minimal/README.md) |
| `pointwise4d.py` | four-dimensional pointwise parity tests, exact mod p, on generic mixed-chirality data | [4.2-minimal](04-holography/4.2-minimal/README.md) |
| `reflect.py` | the Gauntlett-Varela uplift commutes with parity, exactly, at stored configurations | [4.2-minimal](04-holography/4.2-minimal/README.md) |

### `scripts/masses/`

| file | role | named in |
|---|---|---|
| `check_extract.py` | regression script for extract.py on synthetic grids | [4.4-masses](04-holography/4.4-masses/README.md) |
| `extract.py` | reader and coefficient extraction for real-mass node tables |  |
| `printed.py` | arithmetic on the real-mass numbers printed in Section 4.4 and Appendix E.6 (app:W2-tests) | [4.4-masses](04-holography/4.4-masses/README.md) |
| `r6data.py` | the supplied inputs of the real-mass checks (data/R6/), each read after checking its SHA-256 | [4.4-masses](04-holography/4.4-masses/README.md) |
| `series.py` | the predicted real-mass series of the three-mass Airy formula along (c,c,0) | [4.4-masses](04-holography/4.4-masses/README.md) |

### `scripts/masses/cc0/`

| file | role | named in |
|---|---|---|
| `aggp.py` | the U(1)^4-invariant uplift of the STU model with vanishing gauge fields (1606.06954) |  |
| `aggp_point.py` | a short subset of check_aggp.py for the (c,c,0) uplift at one point | [4.4-masses](04-holography/4.4-masses/README.md) |
| `check_aggp.py` | regression for the (c,c,0) uplift | [4.4-masses](04-holography/4.4-masses/README.md) |
| `check_record.py` | Re-sum the one-scalar node records independently of the integration that produced the gravity record | [4.4-masses](04-holography/4.4-masses/README.md) |
| `check_so4.py` | regression for the explicit (c,0,0) uplift | [4.4-masses](04-holography/4.4-masses/README.md) |
| `compare_c00.py` | compare the frozen gravity record along (c,0,0) with the predicted series | [4.4-masses](04-holography/4.4-masses/README.md) |
| `fast.py` | compact frame expressions for the cohomogeneity-two ansatz of so4.py with abstract functions |  |
| `forms.py` | exterior algebra on sorted index tuples (dict {sorted tuple: value}), any coefficient ring |  |
| `frame.py` | Cartan structure equations in an orthonormal Euclidean frame (sympy, exact) |  |
| `kse.py` | integrability of the eleven-dimensional Killing spinor equation (Euclidean, complex G) at a point |  |
| `series_point.py` | Taylor coefficients in c of the frame tensors R, H = -iG, nabla H and of sqrt(g) at (r, theta) |  |
| `sevaluate.py` | every operator of the action on Euclidean frame tensors that are truncated power series in c |  |
| `so4.py` | the explicit eleven-dimensional uplift of the Freedman-Pufu saddle (c,0,0) |  |
| `so4_point.py` | a short subset of check_so4.py for the explicit (c,0,0) uplift | [4.4-masses](04-holography/4.4-masses/README.md) |

### `scripts/noforce/`

| file | role | named in |
|---|---|---|
| `Manifest.toml` | Julia environment of integrate.jl (standard library only) |  |
| `Project.toml` | Julia environment of integrate.jl (standard library only) | [D.6-branes](appendices/D/D.6-branes/README.md) |
| `branes.py` | brane backgrounds of eleven-dimensional supergravity at one point, exactly |  |
| `check_noforce.py` | regression for the no-force test on smeared M2 _|_ M2 (sec:W4-branes) | [D.6-branes](appendices/D/D.6-branes/README.md) |
| `fit.py` | the coupling-to-structure matrix of L_(1,6,0) and L_(0,8,0) on the smeared M2 _|_ M2 background | [D.6-branes](appendices/D/D.6-branes/README.md) |
| `integrate.jl` |  | index; [D.6-branes](appendices/D/D.6-branes/README.md) |
| `integrated.py` | rank of the integrated no-force conditions on smeared M2 _|_ M2 against the pointwise quotient | [D.6-branes](appendices/D/D.6-branes/README.md) |
| `points.py` | values of the operators of L_(1,6,0) and L_(0,8,0) on the smeared M2 _|_ M2 background, mod p | [D.6-branes](appendices/D/D.6-branes/README.md) |
| `pointwise.py` | the pointwise no-force condition on smeared M2 _|_ M2 for L_(1,6,0) + L_(0,8,0), exactly mod p | [D.6-branes](appendices/D/D.6-branes/README.md) |
| `quotient.py` | which combinations of the 51 M2 _|_ M2 structures are total derivatives on harmonic jets |  |
| `structures.py` | invariant densities and currents of harmonic functions on flat R^n, exactly modulo a prime |  |
| `structures51.txt` | the 51 structures of the smeared M2-brane background, as exported by structures.py |  |

### `scripts/recast/`

| file | role | named in |
|---|---|---|
| `algebra.py` | relations with their complete right-hand sides, including traces |  |
| `build.py` | the algebraic terms of the action in bilinears and the cubic shift; writes runs/R1/recast/ | index; [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md), [H](appendices/H/README.md) |
| `check.py` | reverse expansion of the tables of build.py into the original basis (run build.py first) | [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md), [H](appendices/H/README.md) |
| `check_parallel.py` | the cubic consistency of the shifted curvature at parallel-flux points (eq:W5-cubic, eq:W5-susy) | [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md), [H](appendices/H/README.md) |
| `compare_shifted.py` | Compare the table of the shifted-curvature form regenerated from the action with the published one | index; [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md) |
| `flow.py` | integration by parts, with the surface current retained |  |
| `hessian.py` | the span of bilinear insertions in the two quartic invariants |  |
| `modp.py` | Exact arithmetic modulo a prime p < 2^21 for tensors in eleven dimensions |  |
| `obstruction.py` | whether derivatives of the curvature can be avoided in the cubic reduction |  |
| `points.py` | Points with parallel-flux algebra: R Ricci-flat curvature tensor with R.G = 0, G^G = 0 (Euclidean, exact mod p) |  |
| `prefer.py` | representatives made from quadratic flux tensors |  |
| `ranks.py` | diagnostics on the images of the curvature shifts |  |
| `remainder.py` | the change of basis to the shifted curvature; writes the shifted table and its remainder to runs/R1/recast/ | index; [4.1-freund-rubin](04-holography/4.1-freund-rubin/README.md) |
| `shift.py` | J = t8t8R^4 + E/4 polarized as a polynomial on symmetric bivector operators |  |
| `spinor.py` | Spinor-trace quartics of the supercovariant curvature C_ab = [D_a, D_b] (parallel flux), exact mod p |  |
| `squares.py` | two ways of squaring a symmetric double two-form, and their projections |  |
| `tensor.py` | signed multigraph contractions with distinguished derivative and Riemann slots; reads input/action/ |  |
| `wedge.py` | factorization of eight antisymmetrized slots of two fluxes |  |

### `scripts/thermo/`

| file | role | named in |
|---|---|---|
| `README.md` | the programs and modules of this directory | index |
| `ads7_typeb.py` | the six-dimensional type-B anomalies at first order: eq:W2-xi3 and eq:W2-ac20 | [4.5-ads7](04-holography/4.5-ads7/README.md), [5.1-method](05-black-holes/5.1-method/README.md), [5.3-ads57](05-black-holes/5.3-ads57/README.md) |
| `ads7_vacuum_charge.py` | the Kaluza--Klein Hopf charge of A3^X8 on AdS7 and its state independence | [4.5-ads7](04-holography/4.5-ads7/README.md) |
| `check_phases.py` | Weyl contractions on Schwarzschild-AdS7, eq:W3-G7, eq:W3-THP and the C_T ratios | [5.1-method](05-black-holes/5.1-method/README.md), [5.2-ads4](05-black-holes/5.2-ads4/README.md), [5.3-ads57](05-black-holes/5.3-ads57/README.md), [5.4-extremality](05-black-holes/5.4-extremality/README.md) |
| `extremal_rn.py` | the complete action on the near horizon of extremal dyonic RN-AdS4, against the reduced 4d action | [5.2-ads4](05-black-holes/5.2-ads4/README.md), [5.4-extremality](05-black-holes/5.4-extremality/README.md) |
| `fixed_charge_entropy.py` | A3^X8 in Sen's entropy function at fixed M2 charge: radial conservation against the density | [5.4-extremality](05-black-holes/5.4-extremality/README.md) |
| `stu_bh.py` | static magnetic BPS black holes of the STU model with unequal fluxes (AdS4 x S^7/Z_k), order N^{1/2} |  |
| `stu_compare.py` | the A16 comparison of sec:W3-ads4 and app:W2-tests from the stored node table (test entry point) | [5.2-unequal-flux](05-black-holes/5.2-unequal-flux/README.md) |
| `stu_cs.py` | the two pieces of A3 ^ X8 on the uplifted STU near horizons |  |
| `stu_eval.py` | node data and the local action on the uplifted STU near horizons, for algebraic horizon data |  |
| `stu_node.py` | one node of the stored A16 table recomputed from the action (test entry point) | [5.2-unequal-flux](05-black-holes/5.2-unequal-flux/README.md) |
| `stu_nodes.py` | the local action at the quadrature nodes of an STU horizon, float64 after mp node data |  |
| `stu_parts.py` | selected parts of stu_unequal.py, which takes about 5 min in full (test entry point) | [5.2-unequal-flux](05-black-holes/5.2-unequal-flux/README.md) |
| `stu_quad.py` | quadrature on the simplex x_a = mu_a^2 (uniform measure = prod mu dOmega_3) for the STU horizons |  |
| `stu_unequal.py` | regression script: the unequal-flux STU horizons A16, B16 (sec:W3-ads4, app:W2-tests) | [5.2-unequal-flux](05-black-holes/5.2-unequal-flux/README.md) |
| `twist_action_point.py` | short test of the published action on the near horizon of the universal twist | [5.2-ads4](05-black-holes/5.2-ads4/README.md) |
| `universal_twist.py` | the BPS black hole of the universal twist on AdS4 x S^7/Z_k at order N^{1/2} | [4.3-ensembles](04-holography/4.3-ensembles/README.md), [5.2-ads4](05-black-holes/5.2-ads4/README.md) |

### `scripts/torus/`

| file | role | named in |
|---|---|---|
| `rankacct.py` | exact row and rank accounting for constraint rows on real couplings |  |
| `tau_sector.jl` | Julia: rank of the G^8 contact amplitudes on three-form states of T^3; needs ../code/contact/ | [D.5-torus](appendices/D/D.5-torus/README.md) |
| `test_rankacct.py` | regression for rankacct.py and the rank bounds for the eight-point torus rules (sec:W4-torus) | [D.5-torus](appendices/D/D.5-torus/README.md) |
| `test_tau_sector.jl` | Julia: regression for tau_sector.jl (the matching bound of sec:W4-torus) | index; [D.5-torus](appendices/D/D.5-torus/README.md) |

### Guides

| file | role | named in |
|---|---|---|
| `04-holography/4.1-freund-rubin/README.md` | guide |  |
| `04-holography/4.2-minimal/README.md` | guide |  |
| `04-holography/4.3-ensembles/README.md` | guide |  |
| `04-holography/4.4-masses/README.md` | guide |  |
| `04-holography/4.5-ads7/README.md` | guide |  |
| `05-black-holes/5.1-method/README.md` | guide |  |
| `05-black-holes/5.2-ads4/README.md` | guide |  |
| `05-black-holes/5.2-unequal-flux/README.md` | guide |  |
| `05-black-holes/5.3-ads57/README.md` | guide |  |
| `05-black-holes/5.4-extremality/README.md` | guide |  |
| `05-black-holes/5.5-bmn/README.md` | guide |  |
| `appendices/D/D.5-torus/README.md` | guide |  |
| `appendices/D/D.6-branes/README.md` | guide |  |
| `appendices/G/README.md` | guide |  |
| `appendices/H/README.md` | guide |  |
| `appendices/I/README.md` | guide |  |
