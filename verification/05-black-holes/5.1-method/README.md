# 5.1 The method: the reduced action of neutral configurations

Anchors: `sec:W3-method` (Section 5.1), `eq:W3-reduced` (5.1), `tab:W3-reduced` (Table 5), and in Appendix F.1 (`app:W3-reduced`) `eq:W3-L3` (F.1), `eq:W3-highT` (F.2) and `eq:W3-THP4` (F.3). The numbers in parentheses are those of the present build of the paper and may change with pagination; the TeX labels are stable.

**Claim.** On the uplift of an Einstein metric through minimal gauged supergravity, with the graviphoton switched off, the eight-derivative action reduces to the polynomial $`\xi_0+\xi_2W^2+\tfrac14\xi_3L_3(W)+\xi_4\,t_8t_8W^4`$ in the Weyl tensor of the $`d`$-dimensional metric, with the coefficients of Table 5.

**Coverage: partial.** This package checks the Weyl-tensor contractions that the reduced action needs on Schwarzschild–$`\mathrm{AdS}_7`$, and the four-dimensional identity $`t_8t_8W^4=96\,(W^+)^2(W^-)^2`$. It does not derive the coefficients $`\xi_n`$ of Table 5 from the action. For $`\mathrm{AdS}_7\times S^4`$ and $`\mathrm{AdS}_4\times S^7/\mathbb Z_k`$ they come from Section 4.1 (`sec:holo-FR`) and Section 4.5 (`sec:holo-ads7`), which are covered by the guides `../../04-holography/4.1-freund-rubin/` and `../../04-holography/4.5-ads7/`. Here they are inputs. The guides of the phase shifts (`../5.3-ads57/`, `../5.4-extremality/`) use the same script.

## Commands

From `verification/`, after `python3 setup_action.py` (see `../../README.md`). Python 3.9 or later with NumPy and SymPy (tested: CPython 3.9.6, NumPy 2.0.2, SymPy 1.14.0).

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -E -s -B scripts/thermo/check_phases.py      # 12 checks, 2 s, 80 MB
```

Drop `-s` if NumPy and SymPy are installed in the user site. The program prints one `PASS` or `FAIL` line per check, ends with `12 passed, 0 failed`, and exits with status 1 if any check fails. It reads no file, including `input/action/`, and writes nothing. Time and memory were measured on one core of an Apple M1 Max under `nice -n 19`.

## What is computed

The program has two parts. Part (b) belongs here and to Sections 5.3–5.4. Part (a) is the comparison with $`C_T`$, described in `../5.2-ads4/`.

| step | class | check (printed text begins) | first input | output | reference | tolerance | control |
|---|---|---|---|---|---|---|---|
| 1. $`t_8`$ contraction | formula | `t8t8 code: in 4d t8t8 W^4 = 96 (W+)^2 (W-)^2` | the eight index patterns of $`t_8`$ in `eq:W4-t8` (A.5) | $`t_8t_8W^4/[(W^+)^2(W^-)^2]`$ on a random four-dimensional Weyl tensor | 96 (Section 5.1, the sentence after Table 5) | $`10^{-9}`$, **double precision** | none in this script. The exact identity, read from the action file `t8t8R4`, is checked by `scripts/flux/weyl96.py` (guide `../../04-holography/4.1-freund-rubin/`) |
| 2. Weyl tensor of Schwarzschild–$`\mathrm{AdS}_7`$ | formula | `Schwarzschild-AdS7: the mu/r^6 part ...`, `shape invariants ...` | the sectional curvatures of the $`\mu/r^6`$ part of the curvature (10 in the $`\tau r`$ plane, $`-2`$ in planes containing one of $`\tau`$ or $`r`$, $`+1`$ in the sphere planes) | tracelessness and the exact integers $`W^2=600`$, $`L_3=15840`$, $`t_8t_8W^4=10091520`$ (times $`(\mu/r^6)^n`$) | $`W^2=(d-1)(d-2)^2(d-3)`$ at $`d=7`$ (Appendix F.1) | exact (NumPy integers) | the trace is asserted to vanish |

The first assumed inputs are the index structure of $`t_8`$ and the curvature of the Schwarzschild–$`\mathrm{AdS}_7`$ metric of unit radius. The last independently computed quantities are the three integers of step 2. These integers then enter the free energy `eq:W3-G7` (`../5.3-ads57/`).

`eq:W3-L3` defines $`\tfrac14L_3`$ as the combination of the two cubic contractions. The program computes $`L_3=4\,W_{abcd}W_{abef}W_{cdef}-8\,W_{abcd}W_{aecf}W_{bedf}`$, which is that combination in the sign convention $`I_1=-W_{abcd}W_{aecf}W_{bedf}`$.

## Limits

- **$`\xi_n`$ are inputs.** The values of Table 5 for $`\mathrm{AdS}_7\times S^4`$ are typed into `check_phases.py`: $`N^2(\xi_0,\xi_2,\xi_3,\xi_4)=(\tfrac{27}4,-\tfrac3{256},\tfrac1{256},\tfrac1{1179648})`$. The check `arithmetic: delta a/a = -xi_0/12 ...` only does arithmetic on these inputs. It shows that they give $`\delta a/a=-\tfrac9{16N^2}`$ and $`\delta c/c=-\tfrac3{4N^2}`$, as stated before `eq:W3-G7`. It is not an independent test of the anomalies. That test, and the relation $`\xi_3=-\xi_2/3`$ of `eq:W2-xi3`, are in `scripts/thermo/ads7_typeb.py` (guide `../../04-holography/4.5-ads7/`).
- **No released program for the rows of $`\mathrm{AdS}_4`$ vacua, class $`\mathcal R`$ and BBBW.** None derives their $`\xi_4`$ ($`\tfrac1{9216}`$, $`1.00281\times10^{-5}`$, $`3.36290\times10^{-6}`$, $`4.36609\times10^{-6}`$), nor the general statement that $`\xi_4`$ comes from $`t_8t_8R^4`$ alone.
- **The reduction argument itself** (that the density is a polynomial of degree four in $`W`$ on these uplifts) is stated in Section 5.1 and Appendix F.1 and is not tested here.
- **No program for the boundary prescription.** None checks the prescription of Section 5.1 against the Gauss–Bonnet identity $`\int\sqrt g\,W^2=32\pi^2(\chi-\mathcal F)`$ or the four-derivative Kerr–$`\mathrm{AdS}_5`$ action.
- **`eq:W3-highT` is not checked here.** The coefficients $`(d-2)^2(d-3)=100`$ of $`\xi_2`$ and $`k_3^{(7)}=330`$ of $`\xi_3`$ are checked in `ads7_typeb.py`. No released program checks $`k_4^{(4)}=384`$, $`k_4^{(5)}=11520`$ or $`k_4^{(7)}=560640`$.
- **`eq:W3-THP4` has no program.** The $`\mathrm{AdS}_4`$ phase shifts are listed in `../5.2-ads4/`.
