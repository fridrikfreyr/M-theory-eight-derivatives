# Supplied data: the A16 node table and the exact node certificate

These two files are read by part F of `scripts/thermo/stu_unequal.py` and by `stu_parts.py`, `stu_compare.py` and `stu_node.py`, always through `scripts/action_input.py` `frozen()`, which refuses a file whose SHA-256 differs from the one below. No program writes here. The guide is `../../05-black-holes/5.2-unequal-flux/`.

| file | SHA-256 | size |
|---|---|---|
| `A16_nodes.json` | `675e7dae916dab8cca94d8ece0d0cb2b1cdcc01e1d0cda417e2c8d8948382fa9` | 728 980 bytes |
| `A16_summary.json` | `ca4e49ade7ff3beed4362b65ec935b314c37365e6b6de2d3b86d980227087a16` | 2 061 bytes |

**Source.** Both files were computed by the authors with the programs of `scripts/thermo/`. The node values come from `stu_nodes.py` (local action, and the two pieces of $`A_3\wedge X_8`$ with `--cs`) on the level-set rules of `stu_quad.py`. They were collected by an integration script, and the certificate comes from an exact evaluation over 52 primes. Neither of those two programs is included. They are copied here unchanged.

**Point.** A16: genus 2, $`k=1`$, magnetic fluxes $`\mathfrak n=-(\tfrac7{20},\tfrac35,\tfrac9{20},\tfrac35)`$, no electric charges, on the BPS branch of `app:W2-tests`. `v1`, `X` and `Q` are the near-horizon data at 40 digits.

**`A16_nodes.json`.** Three rules `"8,8"`, `"12,10"` and `"16,12"` of `stu_quad.rule2`, with $`2n_dn_y`$ nodes each (128, 240 and 384). Per node:

| key | meaning | precision |
|---|---|---|
| `node`, `x1`, `x3`, `s`, `w` | index in the rule; the point $`x=(x_1,s/2,x_3,s/2)`$ with $`x_a=\mu_a^2`$; the weight, normalized so that $`\sum w f`$ is the uniform average over the simplex | 40 digits |
| `Dt` | $`\tilde\Delta=\sum_aX_ax_a`$ | 40 digits |
| `vals` | each of the 15 local classes at unit weight, in the units of the action files: each monomial contracted in float64, multiplied by its exact coefficient and summed exactly | float64 |
| `L` | the weighted total $`\sum_Cw_C\,\mathcal L_C`$ with the weights of the action | float64 |
| `Lplain`, `twinLplain` | rules 8,8 and 12,10 only: the same total with rounded coefficients in plain float64; on 12,10 also at the equivalent point $`(x_1,s/5,x_3,4s/5)`$ | float64 |
| `eom` | largest residual of the eleven-dimensional field equations at the node | float64 |
| `Lex`, `T7r`, `kappa`, `fibre_res` | the density of the exact part of $`A_3\wedge X_8`$; the fibre component $`T_7(2\pi)^4/(\mu_1\mu_2\mu_3)`$ of the transgression; $`G_\text{coh}`$; the largest fibre residual of $`G-\mathrm dA_\text{ex}`$ | 35 digits (`fibre_res` float64) |

Units: the densities are those of the local action with unit weight on $`J_M`$. The pieces $`\Lambda=N\,\delta S/S_0`$ follow by the formulas in `stu_unequal.totals`. Uncertainty: the float64 contractions carry a relative roundoff of about $`10^{-11}`$ per node (certificate below). Each class is of order $`10^6`$ after integration while their sum is of order 1, so the estimated uncertainty of $`\Lambda_\text{loc}`$ is about $`2\times10^{-6}`$ (see the guide).

**`A16_summary.json`.** Key `crt`: node 85 of rule 12,10. The frame components of $`R`$, $`G`$ and $`\nabla G`$ are rounded to integer multiples of $`2^{-112}`$, and every class is evaluated exactly at the rounded data, modulo 52 primes, and reconstructed by Chinese remainders. `stable` records that two further primes confirm the reconstruction. `exact` and `total` are the class values and the weighted total to 40 digits. `float_vals`/`float_total` are the float64 values of the same node, as in the table, and `plain_vals`/`plain_total` the plain float64 sum.
