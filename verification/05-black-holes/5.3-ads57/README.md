# 5.3 Black holes in AdS₅ and AdS₇

Anchors: `sec:W3-ads57` (Section 5.3): `eq:W3-G5` (5.7), `tab:W3-bbbw` (Table 6), `eq:W3-G7` (5.8), `eq:W3-f7` (5.9). In Appendix F.5 (`app:W3-kerr7`): `tab:W3-kerr7` (Table 12). The numbers in parentheses are those of the present build and may change with pagination; the TeX labels are stable.

**Claim checked.** With the $`\mathrm{AdS}_7\times S^4`$ row of Table 5 in the reduced action `eq:W3-reduced`, Schwarzschild–$`\mathrm{AdS}_7`$ (unit radius, $`x=r_+^2`$, $`1/(16\pi G_N^{(7)})=N^3/(3\pi^3)`$) has

```math
\begin{aligned}
\delta\mathcal G(T)&=-\frac{N\,P(x)}{2304\,x}, \\
P(x)&=23x^4+3062x^3+4260x^2+2450x+365 .
\end{aligned}
```

**Coverage: partial.** $`\mathrm{AdS}_7`$ is covered for Schwarzschild–$`\mathrm{AdS}_7`$ only. No released program covers $`\mathrm{AdS}_5`$ or Kerr–$`\mathrm{AdS}_7`$ (see *Not covered*).

## Command

From `verification/`. Python 3.9 or later with NumPy and SymPy (tested: CPython 3.9.6, NumPy 2.0.2, SymPy 1.14.0). Drop `-s` if they are in the user site.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/check_phases.py      # 12 checks, 2 s, 80 MB (one core, nice -n 19)
```

It reads no file and writes nothing. It ends with `12 passed, 0 failed` and exits with status 1 if any check fails.

## What is computed (part (b) of `check_phases.py`)

| step | class | check (printed text begins) | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| 1. Weyl invariants | formula | `shape invariants ...` | curvature of Schwarzschild–$`\mathrm{AdS}_7`$ | $`W^2=600`$, $`L_3=15840`$, $`t_8t_8W^4=10091520`$ (times $`(\mu/r^6)^n`$, $`\mu=x^2(1+x)`$) | — (see `../5.1-method/`) | exact | tracelessness |
| 2. Free energy | formula | `delta G = -N P(x)/(2304 x) of eq:W3-G7 ...` | $`\xi_n`$ of Table 5, **supplied**; $`\delta\mathcal G=-\tfrac{N^3}{3}\int_{r_+}^\infty r^5\,\delta L\,\mathrm{d}r`$ for the Weyl terms; $`\xi_0`$ entering as $`-\tfrac{\xi_0}{12}\mathcal G_0`$ | $`\delta\mathcal G(T)`$ as a function of $`x`$ (exact integrals, SymPy) | `eq:W3-G7` | exact | `control: doubling xi_3 spoils eq:W3-G7` |

The first assumed inputs are the reduced action with the four coefficients of Table 5 and the two-derivative thermodynamics $`\mathcal G_0=\tfrac{N^3}3x^2(1-x)`$, $`T=(3x+2)/(2\pi\sqrt x)`$, $`S_0=\tfrac{4\pi}3N^3x^{5/2}`$. The last independently computed quantity is $`\delta\mathcal G(T)`$.

Two consequences are not asserted by the program but follow from `eq:W3-G7` by one line of algebra. **(i)** The high-temperature limit `eq:W3-f7`: the $`x^4`$ term of $`P`$ gives $`\delta f/f_0=3\cdot23/(2304N^2)=23/(768N^2)`$. **(ii)** $`\delta S\vert _E=-\delta\mathcal G/T`$, the second formula of `eq:W3-G7`. The split $`-432-900+990+365=23`$ (units of $`1/768N^2`$) and its anomaly part $`-342`$ are checked in `scripts/thermo/ads7_typeb.py` (guide `../../04-holography/4.5-ads7/`). The shifts of the Hawking–Page and minimal temperatures computed from the same $`\delta\mathcal G`$ are in `../5.4-extremality/`.

## Limits

- **The coefficients $`\xi_n`$ are inputs** (see `../5.1-method/`). The claim of the paper that they give $`\delta a/a=-\tfrac9{16N^2}`$ and $`\delta c/c=-\tfrac3{4N^2}`$ in agreement with the anomalies is only arithmetic on these inputs in `check_phases.py`. The independent anomaly calculation is `ads7_typeb.py`.
- **The method assumes that the Weyl terms need no boundary terms and that $`\xi_0`$ rescales the action.** This is stated in Section 5.1 and is not tested here.

## Not covered

No released program computes the following:

- **$`\mathrm{AdS}_5`$ (BBBW family):** `eq:W3-G5`, every column of Table 6 (`tab:W3-bbbw`: $`10^6N^2\xi_4`$, $`N^2(f/f_0-1)`$, $`N^2\delta T_\text{HP}/T_\text{HP}`$, $`N^2\delta T_\text{min}/T_\text{min}`$ at $`z=0,\tfrac13,\tfrac12,1,2`$), the percentages quoted after it, and the decomposition at $`z=1`$ in F.5 ($`-\tfrac38-\tfrac9{32}+0.05030`$). Their inputs are the central charges of Table 11 (`tab:W3-bbbw-full`) and the numerical $`\xi_4`$. The direct evaluations of $`a`$ and $`c-a`$ on $`\mathrm{AdS}_5\times M_6(z)`$ belong to Section 4.6.
- **Kerr–$`\mathrm{AdS}_5`$:** the entropy at fixed energy and angular momenta and the first law "to $`2\times10^{-6}`$".
- **Kerr–$`\mathrm{AdS}_7`$:** every entry of Table 12 (`tab:W3-kerr7`), and the statements of Section 5.3 that rest on it.
- **Charged black holes in $`\mathrm{AdS}_5`$ and $`\mathrm{AdS}_7`$:** the paper gives no results, and none are expected here.
